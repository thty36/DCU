"""Transfer verified archives over the existing Jupyter kernel WebSocket.

Background Edge may defer HTTP fetches; kernel traffic does not require those
fetches. Every chunk is hashed, writes are offset-guarded, and final rename only
occurs after a complete SHA check. Silent requests avoid echoing binary data.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path,PurePosixPath
import time

from jupyter_page_kernel_client import call


def execute(session,tag,code):
    payload=json.dumps({'tag':tag,'code':code},separators=(',',':'))
    guard='if(!location.pathname.startsWith('+json.dumps(session['base_path'])+'))throw Error("Wrong account");'
    expression='''(()=>{__GUARD__const p=__PAYLOAD__;const v=window.__dcuValidation;if(v?.ws?.readyState!==1)throw Error("Existing kernel channel unavailable");if(v.requests[p.tag])return {id:v.requests[p.tag]};const id=crypto.randomUUID();v.requests[p.tag]=id;v.ws.send(JSON.stringify({header:{msg_id:id,username:"codex",session:v.session,date:new Date().toISOString(),msg_type:"execute_request",version:"5.3"},parent_header:{},metadata:{},channel:"shell",content:{code:p.code,silent:true,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true}}));return {id}})()'''.replace('__GUARD__',guard).replace('__PAYLOAD__',payload)
    message=call(session['target_id'],expression)['id']
    poll='''(()=>{const v=window.__dcuValidation;const a=v.messages.filter(m=>m.parent_header?.msg_id===__ID__);return {idle:a.some(m=>m.header.msg_type==="status"&&m.content.execution_state==="idle"),reply:a.filter(m=>m.header.msg_type==="execute_reply").map(m=>({status:m.content.status,ename:m.content.ename,evalue:m.content.evalue})),text:a.filter(m=>m.header.msg_type==="stream").map(m=>m.content.text).join("")}})()'''.replace('__ID__',json.dumps(message))
    for _ in range(150):
        result=call(session['target_id'],poll)
        if result['idle'] and result['reply']:
            if result['reply'][-1]['status']!='ok':raise RuntimeError(result['reply'])
            line=next((s for s in result['text'].splitlines() if s.startswith('DCU_UPLOAD_ACK:')),None)
            if line is None:raise RuntimeError('Kernel acknowledgement missing')
            return json.loads(line.split(':',1)[1])
        time.sleep(.2)
    raise TimeoutError('Kernel transfer acknowledgement pending; inspect before resuming')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-file',type=Path,required=True)
    parser.add_argument('--transfer-dir',type=Path,required=True)
    parser.add_argument('--remote-dir',required=True)
    parser.add_argument('--files',nargs='+',required=True)
    args=parser.parse_args()
    session=json.loads(args.session_file.read_text(encoding='utf-8-sig'))
    remote=PurePosixPath(args.remote_dir)
    assert remote.is_absolute() and '..' not in remote.parts and remote.is_relative_to(PurePosixPath(session['remote_home']))
    manifest=json.loads((args.transfer_dir/'transfer_manifest.json').read_text())
    prefix='from pathlib import Path\nimport base64,hashlib,json\n'
    for name in args.files:
        assert PurePosixPath(name).name==name and name in manifest['files']
        expected=manifest['files'][name]
        source=args.transfer_dir/name
        assert source.stat().st_size==expected['bytes']
        hasher=hashlib.sha256()
        with source.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):hasher.update(block)
        assert hasher.hexdigest()==expected['sha256']
        destination=str(remote/name)
        setup=prefix+f"p=Path({destination!r});part=p.with_name(p.name+'.part');meta=p.with_name(p.name+'.upload.json')\nexpected={expected!r}\n"
        setup+='''if p.exists():
 assert meta.exists() and json.loads(meta.read_text())['sha256']==expected['sha256']
 assert p.stat().st_size==expected['bytes']
 offset=expected['bytes']
else:
 if meta.exists():assert json.loads(meta.read_text())['sha256']==expected['sha256']
 else:
  assert not part.exists()
  meta.write_text(json.dumps(expected))
 offset=part.stat().st_size if part.exists() else 0
print('DCU_UPLOAD_ACK:'+json.dumps({'offset':offset,'complete':p.exists()}),flush=True)
'''
        # Re-read the server offset on every invocation; a cached initial reply
        # can predate a partially completed upload on this same browser page.
        started=execute(session,'kernel_upload_init_'+name.replace('.','_')+'_'+str(time.time_ns()),setup)
        offset=started['offset']
        state_file=args.session_file.parent/('kernel_upload_'+name+'.json')
        state={'name':name,'sha256':expected['sha256'],'total_bytes':expected['bytes'],
               'confirmed_bytes':offset,'complete':started['complete'],'remote_file':destination}
        def save():
            temp=state_file.with_suffix('.json.tmp')
            temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
            temp.replace(state_file)
        save()
        with source.open('rb') as stream:
            stream.seek(offset)
            while data:=stream.read(3*1024*1024):
                end=offset+len(data)
                encoded=base64.b64encode(data).decode()
                code=prefix+f"p=Path({destination!r});part=p.with_name(p.name+'.part')\ndata=base64.b64decode({encoded!r})\nassert hashlib.sha256(data).hexdigest()=={hashlib.sha256(data).hexdigest()!r}\n"
                code+=f'''size=part.stat().st_size if part.exists() else 0
if size=={end}:
 with part.open('rb') as r:r.seek({offset});assert r.read()==data
else:
 assert size=={offset}
 with part.open('ab') as w:w.write(data);w.flush()
assert part.stat().st_size=={end}
print('DCU_UPLOAD_ACK:'+json.dumps({{'offset':{end},'chunk_hash_ok':True}}),flush=True)
'''
                result=execute(session,f'kernel_upload_{name.replace(".","_")}_{offset}',code)
                assert result['offset']==end and result['chunk_hash_ok']
                offset=end
                state['confirmed_bytes']=offset
                save()
                if offset%(24*1024*1024)==0:print(json.dumps(state),flush=True)
        if not started['complete']:
            finish=prefix+f"p=Path({destination!r});part=p.with_name(p.name+'.part')\nassert not p.exists()\nh=hashlib.sha256()\nwith part.open('rb') as r:\n for b in iter(lambda:r.read(8*1024*1024),b''):h.update(b)\nassert part.stat().st_size=={expected['bytes']} and h.hexdigest()=={expected['sha256']!r}\npart.rename(p)\nprint('DCU_UPLOAD_ACK:'+json.dumps({{'complete':True,'sha256':h.hexdigest()}}),flush=True)\n"
            result=execute(session,'kernel_upload_finish_'+name.replace('.','_'),finish)
            assert result['complete'] and result['sha256']==expected['sha256']
        state['complete']=True
        save()
        print(json.dumps(state),flush=True)


if __name__=='__main__':main()
