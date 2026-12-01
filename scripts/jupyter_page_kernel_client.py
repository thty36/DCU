"""Scoped Jupyter kernel operations through the already connected browser proxy."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen


def call(target,expression):
    request=Request('http://127.0.0.1:3456/eval?target='+target,data=expression.encode('utf-8'),
                    headers={'Content-Type':'text/plain;charset=utf-8'})
    with urlopen(request,timeout=25) as response:result=json.loads(response.read())
    if 'value' not in result:raise RuntimeError(result)
    return result['value']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-file',required=True,type=Path)
    parser.add_argument('action',choices=('create','submit','poll','eval'))
    parser.add_argument('--code-file',type=Path)
    parser.add_argument('--tag')
    args=parser.parse_args()
    session=json.loads(args.session_file.read_text(encoding='utf-8-sig'))
    target=session['target_id']
    guard='const expected='+json.dumps(session['base_path'])+';if(!location.pathname.startsWith(expected))throw Error("Wrong account context");'
    if args.action=='create':
        payload=json.dumps({'base':session['base_path'],'home':session['remote_home'].lstrip('/')})
        script='''(()=>{__GUARD__const p=__PAYLOAD__;if(window.__dcuValidation?.kernelId)return {existing:true,kernel_id:window.__dcuValidation.kernelId};if(window.__dcuBootstrap?.state==="running")return {pending:true};window.__dcuBootstrap={state:"running"};(async()=>{try{const token=document.cookie.split("; ").find(x=>x.startsWith("_xsrf="));const r=await fetch(p.base+"api/kernels",{method:"POST",headers:{"Content-Type":"application/json",...(token?{"X-XSRFToken":decodeURIComponent(token.slice(6))}:{})},body:JSON.stringify({name:"python3",path:p.home}),signal:AbortSignal.timeout(12000)});const d=await r.json();if(r.status!==201)throw Error(JSON.stringify({status:r.status,error:d.message}));window.__dcuValidation={base:p.base,kernelId:d.id,session:crypto.randomUUID(),messages:[],requests:{}};window.__dcuBootstrap={state:"done",kernel_id:d.id}}catch(e){window.__dcuBootstrap={state:"error",error:String(e)}}})();return {started:true}})()'''.replace('__GUARD__',guard).replace('__PAYLOAD__',payload)
        result=call(target,script)
        if not result.get('existing'):
            for _ in range(40):
                result=call(target,'window.__dcuBootstrap')
                if result.get('state')!='running':break
                time.sleep(.3)
        kernel=result.get('kernel_id')
        if kernel:
            session['own_kernel_id']=kernel
            args.session_file.write_text(json.dumps(session,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=True))
        if not kernel:raise SystemExit(1)
    elif args.action=='submit':
        if not args.code_file or not args.tag:parser.error('--code-file and --tag required')
        payload=json.dumps({'code':args.code_file.read_text(encoding='utf-8-sig'),'tag':args.tag})
        script='''(async()=>{__GUARD__const p=__PAYLOAD__;const v=window.__dcuValidation;if(!v)throw Error("Own kernel metadata missing");if(v.requests[p.tag])return {already_submitted:true,id:v.requests[p.tag]};if(v.ws?.readyState!==1){const u=new URL(v.base+"api/kernels/"+v.kernelId+"/channels",location.origin);u.protocol="wss:";u.searchParams.set("session_id",v.session);const w=v.ws=new WebSocket(u);w.onmessage=e=>{if(typeof e.data==="string")v.messages.push(JSON.parse(e.data))};await new Promise((res,rej)=>{w.onopen=res;w.onerror=rej;setTimeout(()=>rej(Error("Channel timeout")),10000)})}if(!v.keepalive)v.keepalive=setInterval(()=>{if(v.ws.readyState===1)v.ws.send(JSON.stringify({header:{msg_id:crypto.randomUUID(),username:"codex",session:v.session,date:new Date().toISOString(),msg_type:"kernel_info_request",version:"5.3"},parent_header:{},metadata:{},channel:"shell",content:{}}))},20000);const id=crypto.randomUUID();v.requests[p.tag]=id;v.ws.send(JSON.stringify({header:{msg_id:id,username:"codex",session:v.session,date:new Date().toISOString(),msg_type:"execute_request",version:"5.3"},parent_header:{},metadata:{},channel:"shell",content:{code:p.code,silent:false,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true}}));return {submitted:true,id,tag:p.tag}})()'''.replace('__GUARD__',guard).replace('__PAYLOAD__',payload)
        print(json.dumps(call(target,script),ensure_ascii=True))
    elif args.action=='poll':
        script='''(()=>{__GUARD__const v=window.__dcuValidation;const tag=__TAG__;const id=v?.requests[tag];if(!id)throw Error("Unknown own request tag");const rows=v.messages.filter(m=>m.parent_header?.msg_id===id);return {tag,id,idle:rows.some(m=>m.header.msg_type==="status"&&m.content.execution_state==="idle"),streams:rows.filter(m=>m.header.msg_type==="stream").map(m=>m.content.text),reply:rows.filter(m=>m.header.msg_type==="execute_reply").map(m=>({status:m.content.status,ename:m.content.ename,evalue:m.content.evalue})),errors:rows.filter(m=>m.header.msg_type==="error").map(m=>m.content)}})()'''.replace('__GUARD__',guard).replace('__TAG__',json.dumps(args.tag))
        result=call(target,script)
        directory=args.session_file.parent/'kernel_results'
        directory.mkdir(exist_ok=True)
        if not args.tag or not args.tag.replace('_','').replace('-','').isalnum():raise ValueError('Unsafe tag')
        (directory/(args.tag+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=True))
    else:
        if not args.code_file:parser.error('--code-file required')
        print(json.dumps(call(target,args.code_file.read_text(encoding='utf-8-sig')),ensure_ascii=True))


if __name__=='__main__':main()
