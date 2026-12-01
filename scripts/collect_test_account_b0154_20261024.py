"""Download a bounded snapshot through our existing browser/kernel connection."""
from datetime import datetime
import json
from pathlib import Path
import time

from jupyter_page_kernel_client import call

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/dcu_test_b0154_20261024'


def main():
    session = json.loads((OUT / 'session.json').read_text(encoding='utf-8-sig'))
    tag = 'snapshot_' + str(time.time_ns())
    payload = json.dumps({'tag': tag, 'code': (ROOT / 'tmp/collect_b0154_test_round_20261024.py').read_text()})
    script = '''(()=>{const p=__PAYLOAD__;const v=window.__dcuValidation;if(!location.pathname.startsWith(__BASE__))throw Error('Wrong account');if(v?.ws?.readyState!==1)throw Error('Own kernel channel unavailable');const id=crypto.randomUUID();v.requests[p.tag]=id;v.ws.send(JSON.stringify({header:{msg_id:id,username:'codex',session:v.session,date:new Date().toISOString(),msg_type:'execute_request',version:'5.3'},parent_header:{},metadata:{},channel:'shell',content:{code:p.code,silent:true,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true}}));return id})()'''.replace('__PAYLOAD__', payload).replace('__BASE__', json.dumps(session['base_path']))
    message = call(session['target_id'], script)
    poll = '''(()=>{const a=window.__dcuValidation.messages.filter(m=>m.parent_header?.msg_id===__ID__);return {idle:a.some(m=>m.header.msg_type==='status'&&m.content.execution_state==='idle'),reply:a.filter(m=>m.header.msg_type==='execute_reply').map(m=>({status:m.content.status,error:m.content.evalue})),text:a.filter(m=>m.header.msg_type==='stream').map(m=>m.content.text).join('')}})()'''.replace('__ID__', json.dumps(message))
    result = None
    for _ in range(80):
        reply = call(session['target_id'], poll)
        if reply['idle'] and reply['reply']:
            assert reply['reply'][-1]['status'] == 'ok', reply['reply']
            line = next(line for line in reply['text'].splitlines() if line.startswith('DCU_TEST_SNAPSHOT:'))
            result = json.loads(line.split(':', 1)[1])
            break
        time.sleep(.25)
    if result is None:
        raise TimeoutError('Snapshot pending; do not repeat mutations')
    now = datetime.now().astimezone()
    result['downloaded_at'] = now.isoformat()
    directory = OUT / ('progress_' + now.strftime('%H%M%S_%f'))
    directory.mkdir()
    for name, content in result['files'].items():
        path = directory / name
        assert path.resolve().is_relative_to(directory.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2) if not isinstance(content, str) else content, encoding='utf-8')
    (directory / 'snapshot.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    result['local_snapshot_directory'] = str(directory)
    temp = OUT / 'latest_snapshot.json.tmp'
    temp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temp.replace(OUT / 'latest_snapshot.json')
    state = result['files'].get('test_account_run.json', {})
    summary = {k: state.get(k) for k in ('status', 'phase', 'child_pid', 'progress', 'error', 'validation')}
    summary.update(snapshot=str(directory), downloaded_at=result['downloaded_at'])
    if state.get('status') == 'failed':
        summary['log_tails'] = {k: v for k, v in result['files'].items() if k.endswith('.log')}
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
