"""Check migrated models and physics using only home project paths."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import traceback

HOME_ROOT=Path('/public/home/xdzs2026_b0154')
WORKSPACE=HOME_ROOT/'dcu_workspace'
STATE=HOME_ROOT/'post_migration_check_20261024.json'


def main():
    assert not STATE.exists()
    assert json.loads((HOME_ROOT/'persistence_ready_20261024.json').read_text())['status']=='completed'
    baseline=HOME_ROOT/'dcu_baseline_test_20261024'
    assert json.loads((HOME_ROOT/'dcu_transfer_test_20261024/test_account_run.json').read_text())['status']=='completed'
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:parts=(entry/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        names=[Path(part.decode(errors='replace')).name for part in parts if part.endswith(b'.py')]
        assert not any('eval_libero' in n or 'audit_adapters' in n for n in names), f'Model is already running: {entry.name}'
    state={'status':'running','phase':'home_model_audit','started_at':datetime.now(timezone.utc).isoformat(),
           'workspace':str(WORKSPACE),'python':str(HOME_ROOT/'smolvla/venv/bin/python'),
           'original_baseline_preserved':True}
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=STATE.with_suffix('.json.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(STATE)
    def run(name,arguments,environment=None):
        command=['bash','-c','source "$1"; shift; exec "$@"','bash',str(HOME_ROOT/'activate_dcu.sh'),*arguments]
        with (HOME_ROOT/(name+'.log')).open('x') as stream:
            process=subprocess.Popen(command,cwd=WORKSPACE,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            state['child_pid']=process.pid;save()
            code=process.wait(timeout=1200)
        assert code==0,f'{name} exited {code}'
    save()
    try:
        python=str(HOME_ROOT/'smolvla/venv/bin/python')
        run('home_model_audit_20261024',[python,'-u',str(WORKSPACE/'scripts/audit_adapters_training_semantics_20261024.py'),
                                        '--workspace',str(WORKSPACE)])
        audit=json.loads((WORKSPACE/'adapter_audit_training_semantics_20261024/report.json').read_text())
        assert audit['status']=='load_forward_backward_optimizer_passed'
        assert [a['name'] for a in audit['adapters']]==['clean','fault']
        state['model_audit']={a['name']:{'status':a['status'],'load_error':a['adapter_load_max_error'],
                              'tensor_count':a['adapter_tensor_count'],'training_smoke':a['training_smoke']} for a in audit['adapters']}
        state['phase']='home_cpu_replay';save()
        run('home_wrist_freeze_replay_20261024',[python,'-u',str(HOME_ROOT/'dcu_transfer_test_20261024/diagnose_recorded_failures_20261024.py'),
              '--workspace',str(baseline),'--scenario','image2','--init-ids','10',
              '--output-name','replay_wrist_freeze_10_home'],
              {**os.environ,'HIP_VISIBLE_DEVICES':'','CUDA_VISIBLE_DEVICES':''})
        replay=json.loads((baseline/'results/replay_wrist_freeze_10_home/report.json').read_text())
        assert replay['status']=='completed'
        assert replay['episodes'][0]['failure_reproduced_with_bit_exact_recorded_states'] is True
        state.update(status='completed',phase='completed',cpu_replay=replay['episodes'][0],
                     home_models_and_training_compute_verified=True,home_simulation_verified=True)
    except BaseException as error:
        state.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:save()
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
