"""Resume a hashed runtime archive download through our Jupyter connection."""
import base64
import hashlib
import json
from pathlib import Path
import time
from jupyter_page_kernel_client import call


def read_chunk(session, offset, count):
    # Use the shell execute_reply channel: large stdout is throttled by Jupyter's
    # IOPub data-rate limit and can be dropped even when execution succeeds.
    code=f'''from pathlib import Path
import hashlib,base64
p=Path({SOURCE!r})
assert p.is_file() and p.stat().st_size=={SIZE}
with p.open('rb') as f:f.seek({offset});data=f.read({count})
assert len(data)=={count}
class _DcuArchiveChunk:
 def __init__(self,data):self.data=data
 def _repr_json_(self):return self.data
 def __repr__(self):return 'DCU archive chunk'
_dcu_archive_chunk=_DcuArchiveChunk({{'offset':{offset},'sha256':hashlib.sha256(data).hexdigest(),'data':base64.b64encode(data).decode()}})
'''
    tag='download_image_'+str(offset)+'_'+str(time.time_ns())
    payload=json.dumps({'tag':tag,'code':code})
    expression='''(()=>{const v=window.__dcuValidation;const p=__PAYLOAD__;if(!location.pathname.startsWith(__BASE__))throw Error('Wrong account');if(v.ws.readyState!==1)throw Error('Own channel unavailable');const id=crypto.randomUUID();v.requests[p.tag]=id;v.ws.send(JSON.stringify({header:{msg_id:id,username:'codex',session:v.session,date:new Date().toISOString(),msg_type:'execute_request',version:'5.3'},parent_header:{},metadata:{},channel:'shell',content:{code:p.code,silent:true,store_history:false,user_expressions:{archive_chunk:'_dcu_archive_chunk'},allow_stdin:false,stop_on_error:true}}));return id})()'''.replace('__PAYLOAD__',payload).replace('__BASE__',json.dumps(session['base_path']))
    message=call(session['target_id'],expression)
    poll='''(()=>{const r=window.__dcuValidation.messages.find(m=>m.parent_header?.msg_id===__ID__&&m.header.msg_type==='execute_reply');if(!r)return null;if(r.content.status!=='ok')return {error:r.content.evalue};const e=r.content.user_expressions.archive_chunk;return e.status==='ok'?{value:e.data['application/json']}:{error:e.evalue}})()'''.replace('__ID__',json.dumps(message))
    for _ in range(100):
        result=call(session['target_id'],poll)
        if result is not None:
            assert 'value' in result and isinstance(result['value'],dict), str(result)[:200]
            return tag,result['value']
        time.sleep(.2)
    raise TimeoutError('Read-only archive chunk pending')

ROOT=Path(__file__).resolve().parents[1]
SESSION=ROOT/'outputs/dcu_wrist_train_20261024/session.json'
OUT=ROOT/'backups/local_image_20261024'
SOURCE='/public/home/xdzs2026_b0154/local_image_backup_20261024/runtime_snapshot.tar.gz'
SIZE=1444136729
SHA='a1e801328d5f6f71327e67dfd0e9c5c07ebd5d9ee05240819693e08c2dbee254'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    s=json.loads(SESSION.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    final=OUT/'runtime_snapshot.tar.gz'
    part=final.with_suffix('.gz.part')
    if final.exists():
        assert final.stat().st_size==SIZE and sha(final)==SHA
        print('Archive already complete');return
    offset=part.stat().st_size if part.exists() else 0
    assert 0<=offset<=SIZE
    state={'source':SOURCE,'bytes':SIZE,'sha256':SHA,'confirmed_bytes':offset,'completed':False}
    with part.open('ab') as f:
        while offset<SIZE:
            count=min(4*1024*1024,SIZE-offset)
            tag,r=read_chunk(s,offset,count)
            data=base64.b64decode(r['data'])
            assert r['offset']==offset and len(data)==count and hashlib.sha256(data).hexdigest()==r['sha256']
            assert f.tell()==offset
            f.write(data);f.flush()
            offset+=count
            state['confirmed_bytes']=offset
            (OUT/'download_progress.json').write_text(json.dumps(state,indent=2))
            # Binary stream replies are large; discard only this completed read.
            call(s['target_id'],"(()=>{const v=window.__dcuValidation;const tag="+json.dumps(tag)+";const id=v.requests[tag];v.messages=v.messages.filter(m=>m.parent_header?.msg_id!==id);delete v.requests[tag];return true})()")
            if offset%(32*1024*1024)==0:print(json.dumps(state),flush=True)
    assert sha(part)==SHA
    part.rename(final)
    state['completed']=True
    (OUT/'download_progress.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
