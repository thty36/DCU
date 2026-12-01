"""Claim the handoff execution role atomically; never overwrite another claim."""
from pathlib import Path
from datetime import datetime
import argparse,json
p=argparse.ArgumentParser()
p.add_argument('--agent',required=True)
a=p.parse_args()
claim=Path(__file__).resolve().parent/'执行认领.json'
record={'agent':a.agent,'claimed_at':datetime.now().astimezone().isoformat(),'topic':'T011','scope':'User-authorized DCU continuation; preserve active remote full60 job'}
try:
    with claim.open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
except FileExistsError:
    raise SystemExit('Already claimed: '+claim.read_text(encoding='utf-8'))
print(json.dumps(record,ensure_ascii=False,indent=2))
