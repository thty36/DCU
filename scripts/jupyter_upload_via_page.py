"""Resumable chunk uploads through an account-scoped logged-in Jupyter page."""
import argparse
import base64
import hashlib
import json
from pathlib import Path,PurePosixPath
import time

from jupyter_page_kernel_client import call


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-file',required=True,type=Path)
    parser.add_argument('--local-file',required=True,type=Path)
    parser.add_argument('--remote-file',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    session=json.loads(args.session_file.read_text(encoding='utf-8-sig'))
    remote=PurePosixPath(args.remote_file)
    home=PurePosixPath(session['remote_home'].lstrip('/'))
    if remote.is_absolute() or '..' in remote.parts or not remote.is_relative_to(home):raise ValueError('Remote file outside the provided account home')
    target=session['target_id']
    endpoint=session['base_path']+'api/contents/'+remote.as_posix()
    guard='if(!location.pathname.startsWith('+json.dumps(session['base_path'])+'))throw Error("Wrong account context");'
    def network(method,payload=None):
        configuration=json.dumps({'url':endpoint,'method':method,'payload':payload},separators=(',',':'))
        expression='''(()=>{__GUARD__const p=__CONFIG__;if(window.__scopedTransfer?.state==="running")throw Error("Previous transfer is still pending");window.__scopedTransfer={state:"running"};(async()=>{try{const c=document.cookie.split("; ").find(x=>x.startsWith("_xsrf="));const r=await fetch(p.url+(p.method==="GET"?"?content=0":""),{method:p.method,headers:{"Content-Type":"application/json",...(c?{"X-XSRFToken":decodeURIComponent(c.slice(6))}:{})},...(p.payload?{body:JSON.stringify(p.payload)}:{}),signal:AbortSignal.timeout(22000)});const raw=await r.text();let d={};try{d=JSON.parse(raw)}catch{d={message:raw.slice(0,160)}}window.__scopedTransfer={state:"done",status:r.status,size:d.size,type:d.type,error:r.ok?null:d.message}}catch(e){window.__scopedTransfer={state:"error",error:String(e)}}})();return {started:true}})()'''.replace('__GUARD__',guard).replace('__CONFIG__',configuration)
        if not call(target,expression).get('started'):raise RuntimeError('Upload not acknowledged')
        started=time.monotonic()
        while time.monotonic()-started<30:
            value=call(target,'window.__scopedTransfer')
            if value.get('state')!='running':return value
            time.sleep(.2)
        raise TimeoutError('Browser network is pending; inspect page before resuming')
    path=args.local_file.resolve(strict=True)
    sha=digest(path)
    state_file=args.session_file.parent/('upload_'+remote.name+'.json')
    remote_info=network('GET')
    offset=0
    if state_file.exists():
        if not args.resume:raise FileExistsError('Saved upload state exists; use explicit --resume after inspection')
        state=json.loads(state_file.read_text())
        assert state['sha256']==sha and state['remote_file']==args.remote_file and not state['complete']
        offset=state['confirmed_bytes']
        assert remote_info.get('status')==200 and remote_info['size']==offset
    elif remote_info.get('status')!=404:
        raise FileExistsError('Destination must be absent for a new upload: '+str(remote_info))
    state={'local_file':str(path),'remote_file':args.remote_file,'sha256':sha,
        'total_bytes':path.stat().st_size,'confirmed_bytes':offset,'complete':False,
        'account_base':session['base_path']}
    def save():
        temp=state_file.with_suffix('.json.tmp')
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(state_file)
    save()
    with path.open('rb') as source:
        source.seek(offset)
        while part:=source.read(3*1024*1024):
            end=offset+len(part)
            final=end==state['total_bytes']
            payload={'type':'file','format':'base64','content':base64.b64encode(part).decode(),
                'chunk':-1 if final else (1 if offset==0 else offset//(3*1024*1024)+1)}
            confirmed=False
            for attempt in range(4):
                response=network('PUT',payload)
                if response.get('status') in (200,201) and response.get('size')==end:
                    confirmed=True
                    break
                # A timed-out PUT is never blindly appended again.
                size=network('GET')
                if size.get('status')==200 and size.get('size')==end:
                    confirmed=True
                    break
                previous_size=0 if size.get('status')==404 else size.get('size')
                if previous_size!=offset:raise RuntimeError('Uncertain partial write length: '+str(size))
                if attempt==3:raise RuntimeError('Repeated upload error: '+str(response))
            assert confirmed
            offset=end
            state.update(confirmed_bytes=offset,complete=final)
            save()
            if final or offset%(24*1024*1024)==0:
                print(json.dumps({'file':remote.name,'confirmed_bytes':offset,'total_bytes':state['total_bytes'],'complete':final}),flush=True)
    assert state['complete']


if __name__=='__main__':main()
