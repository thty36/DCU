"""Read selected generated artifacts from this run through our Jupyter channel."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import time

from jupyter_page_kernel_client import call

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/dcu_test_b0154_20261024'
REMOTE = '/public/home/xdzs2026_b0154/dcu_baseline_test_20261024'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--area', choices=('baseline', 'home', 'workspace'), default='baseline')
    parser.add_argument('files', nargs='+')
    args = parser.parse_args()
    for name in args.files:
        p = PurePosixPath(name)
        assert not p.is_absolute() and '..' not in p.parts
        if args.area == 'home':
            assert name in ('persistence_ready_20261024.json', 'persistence_source_manifest_20261024.json',
                            'persistence_transformers_manifest_20261024.json', 'activate_dcu.sh',
                            'post_migration_check_20261024.json', 'run_task2_eval.sh')
        else:
            assert p.parts[0] in ('results', 'adapter_audit_training_semantics_20261024')
    session = json.loads((OUT / 'session.json').read_text(encoding='utf-8-sig'))
    remote_root = {'baseline': REMOTE, 'home': '/public/home/xdzs2026_b0154',
                   'workspace': '/public/home/xdzs2026_b0154/dcu_workspace'}[args.area]
    code = f'''import base64,hashlib,json
from pathlib import Path
root=Path({remote_root!r}).resolve()
files={{}}
total=0
for name in {args.files!r}:
 p=(root/name).resolve();assert p.is_relative_to(root) and p.is_file()
 size=p.stat().st_size;total+=size
 assert size<=10*1024*1024 and total<=30*1024*1024
 data=p.read_bytes()
 files[name]={{'bytes':size,'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}}
print('DCU_ARTIFACTS:'+json.dumps(files),flush=True)
'''
    script = '''(()=>{const v=window.__dcuValidation;if(!location.pathname.startsWith(__BASE__))throw Error('Wrong account');if(v?.ws?.readyState!==1)throw Error('Own channel unavailable');const id=crypto.randomUUID();v.ws.send(JSON.stringify({header:{msg_id:id,username:'codex',session:v.session,date:new Date().toISOString(),msg_type:'execute_request',version:'5.3'},parent_header:{},metadata:{},channel:'shell',content:{code:__CODE__,silent:true,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true}}));return id})()'''.replace('__BASE__', json.dumps(session['base_path'])).replace('__CODE__', json.dumps(code))
    message = call(session['target_id'], script)
    poll = '''(()=>{const a=window.__dcuValidation.messages.filter(m=>m.parent_header?.msg_id===__ID__);return {idle:a.some(m=>m.header.msg_type==='status'&&m.content.execution_state==='idle'),reply:a.filter(m=>m.header.msg_type==='execute_reply').map(m=>({status:m.content.status,error:m.content.evalue})),text:a.filter(m=>m.header.msg_type==='stream').map(m=>m.content.text).join('')}})()'''.replace('__ID__', json.dumps(message))
    for _ in range(100):
        reply = call(session['target_id'], poll)
        if reply['idle'] and reply['reply']:
            assert reply['reply'][-1]['status'] == 'ok', reply['reply']
            line = next(line for line in reply['text'].splitlines() if line.startswith('DCU_ARTIFACTS:'))
            files = json.loads(line.split(':', 1)[1])
            result = {}
            for name, item in files.items():
                data = base64.b64decode(item['base64'])
                assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
                prefix = OUT / 'artifacts'
                if args.area != 'baseline':
                    prefix = prefix / ('persistent_' + args.area)
                destination = prefix / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    assert destination.read_bytes() == data, 'Preserve previous artifact'
                else:
                    destination.write_bytes(data)
                result[name] = {k: v for k, v in item.items() if k != 'base64'}
            print(json.dumps(result), flush=True)
            return
        time.sleep(.3)
    raise TimeoutError('Read-only artifact request pending')


if __name__ == '__main__':
    main()
