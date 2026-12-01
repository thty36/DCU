"""Validate the untouched Linux report using explicit local export mappings."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'outputs/dcu_remote_validation_20261024'
FILES=DIRECTORY/'remote_files'
REMOTE='/public/home/thty36/dcu_validation_20261023'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    path=FILES/'full60_positions_zero_ns1__result.json'
    original_hash=sha(path)
    data=json.loads(path.read_text(encoding='utf-8'))
    meta=data['metadata']
    queue=json.loads((FILES/'full60_positions_queue.json').read_text())
    live=json.loads((FILES/'resume_probe_20261024.json').read_text())
    assert data['complete'] is True and queue['status']=='completed' and queue['returncode']==0
    expected={'episodes_per_scenario':20,'max_steps':500,'policy_seed':42,'suite':'libero_10',
              'task_id':9,'control_mode':'relative','init_state_ids':list(range(20)),'full_protocol':True,
              'num_inference_steps':10,'n_action_steps':10,'chunk_size':10,
              'scenario_order':['image','image2','clean']}
    for key,value in expected.items():assert meta[key]==value,key
    scenarios={'clean','image','image2'}
    assert set(data['per_episode'])==set(data['episode_details'])==scenarios
    counts={}
    for name in scenarios:
        outcomes=data['per_episode'][name]
        rows=data['episode_details'][name]
        assert len(outcomes)==len(rows)==20 and all(type(v) is bool for v in outcomes)
        assert [r['success'] for r in rows]==outcomes
        assert [r['init_state_id'] for r in rows]==list(range(20))
        modes=['normal']*20 if name=='clean' else ['zero']*10+['freeze']*10
        assert [r['fault_mode'] for r in rows]==modes
        assert all(type(r['steps']) is int and 1<=r['steps']<=500 for r in rows)
        calculated={mode:{'successes':sum(r['success'] for r in rows if r['fault_mode']==mode),
                           'episodes':modes.count(mode)} for mode in set(modes)}
        assert data['by_fault_mode'][name]==calculated
        counts[name]=sum(outcomes)
        assert math.isclose(data['summary'][name],counts[name]/20,abs_tol=1e-9)
    score=2*counts['clean']+1.5*(counts['image']+counts['image2'])
    assert data['score']==queue['score']==score and queue['counts']==counts
    selection=meta['adapter_selection']
    assert selection['clean_inference_steps']==10 and selection['fault_inference_steps']==1
    assert selection['clean_action_steps']==selection['fault_action_steps']==10
    assert selection['fault_input_mode']=='zero' and selection['startup']=='clean'
    assert selection['type']=='camera_health_adapter_selection'
    mappings={REMOTE+'/payload/clean':ROOT/'exports/clean80_20261022',
              REMOTE+'/payload/fault':ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'}
    assert meta['policy_path']==REMOTE+'/payload/clean'
    load=selection['load_audit']
    assert load['clean_path']==meta['policy_path'] and load['fault_path']==REMOTE+'/payload/fault'
    for remote,local in mappings.items():
        digest=sha(local/'adapter_model.safetensors')
        assert live['files'][remote+'/adapter_model.safetensors']['sha256']==digest
        assert load['clean_sha256' if remote.endswith('clean') else 'fault_sha256']==digest
        if remote.endswith('clean'):assert meta['adapter_sha256']==digest
        else:assert selection['fault_adapter_sha256']==digest
    for name,count in (('clean_before_load',74),('clean_after_load',74),('fault_after_load',234)):
        assert load[name]['max_error']==0 and load[name]['tensors_verified']==count
    for name,digest in load['processor_state_sha256'].items():
        assert all(sha(local/name)==digest for local in mappings.values())
    base='/root/smolvla/models/smolvla_base/model.safetensors'
    assert live['files'][base]['sha256']==sha(ROOT/'models/smolvla_base/model.safetensors')
    verified_sources={}
    for remote,digest in queue['source_sha256'].items():
        name=Path(remote).name
        candidates=[ROOT/'scripts'/name,ROOT/'handoff/remote'/name]
        matches=[p for p in candidates if p.exists() and sha(p)==digest]
        assert matches,remote
        verified_sources[remote]={'local_copy':str(matches[0]),'sha256':digest}
    assert meta['evaluation_script_sha256']==queue['source_sha256']['scripts/eval_libero_image_positions.py']
    assert meta['flow_matching_source_sha256']==sha(ROOT/'tmp/remote_smolvla_044/modeling_smolvla.py')
    assert live['old_pid_cmdline'] is None and not live['workspace_process_rows']
    assert sha(path)==original_hash
    result={'status':'complete_protocol_weights_and_sources_verified','counts':counts,'score':score,
        'by_fault_mode':data['by_fault_mode'],'raw_report':str(path),'raw_report_sha256':original_hash,
        'linux_report_preserved':True,'explicit_checkpoint_path_mapping':{k:str(v) for k,v in mappings.items()},
        'verified_source_files':verified_sources,'live_probe_time':live['time'],
        'old_model_process_exited_at_live_probe':True,
        'environment_lifecycle':'legacy_shared_native_hard_reset_with_image044_terminal_autoreset',
        'comparison_limit':'This is a completed realDCU result, not a matched repeatability comparison against the new native-per-episode local protocol.'}
    with (DIRECTORY/'validated_full60.json').open('x',encoding='utf-8') as out:json.dump(result,out,indent=2)
    print(json.dumps({'status':result['status'],'counts':counts,'score':score,'verified_source_files':len(verified_sources)},indent=2))


if __name__=='__main__':main()
