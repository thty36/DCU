"""Post-hoc trace review. Simulator goal fields are never policy inputs."""
import argparse
import json
from pathlib import Path


def analyze(path):
    rows=json.loads(path.read_text(encoding='utf-8'))
    if not rows or 'task_goals_after_action' not in rows[0]:return None
    goal_names=list(rows[0]['task_goals_after_action'])
    goals={name:{'first_true':next((r['step'] for r in rows if r['task_goals_after_action'][name]),None),
                 'last_true':next((r['step'] for r in reversed(rows) if r['task_goals_after_action'][name]),None),
                 'true_steps':sum(r['task_goals_after_action'][name] for r in rows),
                 'final':rows[-1]['task_goals_after_action'][name]} for name in goal_names}
    retries=[]
    previous=0
    for row in rows:
        count=row.get('grasp_recovery',{}).get('retries',0)
        if count>previous:
            retries.append({'step':row['step'],'state':row['state'],'retries':count})
        previous=count
    switches=[{'step':r['step'],**r['adapter_selection']} for i,r in enumerate(rows)
              if 'adapter_selection' in r and (i==0 or
                  r['adapter_selection']['active_adapter']!=rows[i-1]['adapter_selection']['active_adapter'])]
    return {'trace':str(path.resolve()),'control_steps':len(rows),
            'success_at_end':all(v['final'] for v in goals.values()),'goals':goals,
            'recovery_retries':retries,'adapter_switches':switches,
            'last_state':rows[-1]['state'],'last_action':rows[-1]['action']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    reports=[report for path in sorted(args.trace_dir.glob('*.json')) if (report:=analyze(path)) is not None]
    value={'scope':'post-hoc diagnosis only, available traces may be an incomplete evaluation',
           'episodes':len(reports),'reports':reports}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as output:json.dump(value,output,indent=2)
    print(json.dumps({'episodes':len(reports),'failed':[
        {'trace':Path(r['trace']).stem,'goals':r['goals'],'retries':len(r['recovery_retries'])}
        for r in reports if not r['success_at_end']]},indent=2))


if __name__=='__main__':main()
