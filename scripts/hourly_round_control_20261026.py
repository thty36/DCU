"""Controls only this round's dedicated Jupyter page and kernel."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from jupyter_page_kernel_client import call

ROOT = Path('D:/project/DCU/outputs/hourly_dual_20261026/round_0001')
SESSION = ROOT / 'session_20261026_022528.json'
BASE = '/jupyter-forward/9ec52a137cf54d6db7ef7ac61da2bcfd/'
HOME = '/public/home/xdzs2026_b0154'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['create', 'exec', 'poll'])
    p.add_argument('--code', type=Path)
    p.add_argument('--tag', default='probe')
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.action == 'create':
        assert not SESSION.exists(), 'Do not recreate an existing session blindly'
        url = 'https://zzhpc.scnet.cn:65051' + BASE + 'lab/workspaces/hourly-round0001-20261026/tree/public/home/xdzs2026_b0154/smolvla_start'
        with urlopen(Request('http://127.0.0.1:3456/new', data=url.encode()), timeout=30) as r:
            target = json.loads(r.read())['targetId']
        SESSION.write_text(json.dumps({'target_id': target, 'base_path': BASE, 'remote_home': HOME}, indent=2), encoding='utf-8')
        for _ in range(60):
            ready = call(target, '({ready:!!document.querySelector(".jp-LabShell"),title:document.title})')
            if ready['ready']:
                print(json.dumps(ready)); return
            time.sleep(.5)
        raise RuntimeError('Own Jupyter page did not become ready')
    s = json.loads(SESSION.read_text())
    if a.action == 'exec':
        import subprocess, sys
        subprocess.run([sys.executable, str(Path(__file__).with_name('jupyter_page_kernel_client.py')), '--session-file', str(SESSION), 'submit', '--code-file', str(a.code), '--tag', a.tag], check=True)
    else:
        tag = json.dumps(a.tag)
        result = call(s['target_id'], '''(()=>{const v=window.__dcuValidation;const id=v.requests[__TAG__];const rows=v.messages.filter(m=>m.parent_header?.msg_id===id);return {tag:__TAG__,idle:rows.some(m=>m.header.msg_type==='status'&&m.content.execution_state==='idle'),streams:rows.filter(m=>m.header.msg_type==='stream').map(m=>m.content.text),errors:rows.filter(m=>m.header.msg_type==='error').map(m=>m.content),reply:rows.filter(m=>m.header.msg_type==='execute_reply').map(m=>({status:m.content.status,ename:m.content.ename,evalue:m.content.evalue})),ws:{state:v.ws?.readyState,buffered:v.ws?.bufferedAmount,messages:v.messages.length,lastMessage:v.messages.at(-1)?.header?.date}}})()'''.replace('__TAG__', tag))
        (ROOT / ('kernel_' + a.tag + '.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result))

if __name__ == '__main__':
    main()
