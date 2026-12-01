"""Read our detached continuation's state and a short log tail."""
from datetime import datetime
import json
from pathlib import Path
import time
from jupyter_upload_via_kernel import execute

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/dcu_wrist_train_20261024'
session=json.loads((OUT/'session.json').read_text())
code='''import json
from pathlib import Path
w=Path('/public/home/xdzs2026_b0154/dcu_workspace')
result={}
for key,name in [('state','fault_continuation_20261024_state.json'),('launch','fault_continuation_20261024_launch.json')]:
 p=w/name
 result[key]=json.loads(p.read_text()) if p.exists() else None
p=w/'runs/fault_continuation_20261024_launcher.log'
result['log_tail']='\\n'.join(p.read_text(errors='replace').splitlines()[-35:]) if p.exists() else None
e=w/'runs/fault_continuation_20261024/results/final_full60.json'
if e.exists():
 r=json.loads(e.read_text());result['evaluation_progress']={k:{'episodes':len(v),'successes':sum(v)} for k,v in r.get('per_episode',{}).items()}
result['pid_exists']=bool(result['launch'] and Path('/proc/'+str(result['launch'].get('pid',0))).exists())
print('DCU_UPLOAD_ACK:'+json.dumps(result),flush=True)
'''
result=execute(session,'collect_continuation_'+str(time.time_ns()),code)
result['downloaded_at']=datetime.now().astimezone().isoformat()
path=OUT/('snapshot_'+datetime.now().strftime('%H%M%S_%f')+'.json')
path.write_text(json.dumps(result,indent=2),encoding='utf-8')
(OUT/'latest_snapshot.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True))
