"""Validate a completed raw Linux report with explicit checkpoint/source mappings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/dcu_remote_validation_20261024'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(snapshot):
    path=snapshot/'fresh60_zero_ns1_20261024__result.json'
    original=sha(path)
    data=json.loads(path.read_text())
    queue=json.loads((snapshot/'fresh60_queue_20261024.json').read_text())
    meta=data['metadata']
    assert queue['status'] in ('completed','failed') and queue['returncode']==0 and data['complete'] is True
    expected={'episodes_per_scenario':20,'max_steps':500,'policy_seed':42,'suite':'libero_10',
        'task_id':9,'control_mode':'relative','init_state_ids':list(range(20)),'full_protocol':True,
        'num_inference_steps':10,'n_action_steps':10,'chunk_size':10,
        'scenario_order':['clean','image','image2'],'environment_lifecycle':'fresh_native_per_episode',
        'gpu':'BW','hip':'6.3.26093'}
    for key,value in expected.items():assert meta[key]==value,key
    scenarios={'clean','image','image2'}
    assert set(data['per_episode'])==set(data['episode_details'])==scenarios
    counts={}
    fixture=set()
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
        for row in rows:
            audit=row['native_environment_audit']
            assert audit['property_sampler_count']==3
            assert set(audit['camera_sha256'])=={'image','image2'}
            fixture.add(audit['model_body_pos_sha256'])
        counts[name]=sum(outcomes)
        assert math.isclose(data['summary'][name],counts[name]/20,abs_tol=1e-9)
    assert len(fixture)==1
    if queue['status']=='completed':assert queue['fixture_model_hashes']==list(fixture)
    local=json.loads((ROOT/'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json').read_text())
    local_fixture={r['native_environment_audit']['model_body_pos_sha256']
                   for rows in local['episode_details'].values() for r in rows}
    assert fixture==local_fixture
    score=2*counts['clean']+1.5*(counts['image']+counts['image2'])
    assert math.isclose(data['score'],score,rel_tol=0,abs_tol=1e-9)
    if queue['status']=='completed':
        assert math.isclose(queue['score'],score,rel_tol=0,abs_tol=1e-9) and queue['counts']==counts
    selection=meta['adapter_selection']
    assert selection['type']=='camera_health_adapter_selection'
    for key,value in {'clean_inference_steps':10,'fault_inference_steps':1,
        'clean_action_steps':10,'fault_action_steps':10,'fault_input_mode':'zero','startup':'clean'}.items():
        assert selection[key]==value,key
    paths={'clean':ROOT/'exports/clean80_20261022',
           'fault':ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'}
    load=selection['load_audit']
    for name,path_local in paths.items():
        expected_path='/public/home/thty36/dcu_validation_20261023/payload/'+name
        assert load[name+'_path']==expected_path
        digest=sha(path_local/'adapter_model.safetensors')
        assert load[name+'_sha256']==digest
        assert (meta['adapter_sha256'] if name=='clean' else selection['fault_adapter_sha256'])==digest
    assert meta['policy_path']==load['clean_path']
    for key,count in (('clean_before_load',74),('clean_after_load',74),('fault_after_load',234)):
        assert load[key]['max_error']==0 and load[key]['tensors_verified']==count
    for name,digest in load['processor_state_sha256'].items():
        assert all(sha(path/name)==digest for path in paths.values())
    sources={}
    for name,digest in queue['source_sha256'].items():
        candidates=[ROOT/'scripts'/Path(name).name,ROOT/'handoff/remote'/Path(name).name,
                    ROOT/'tmp'/Path(name).name]
        match=next((p for p in candidates if p.exists() and sha(p)==digest),None)
        assert match is not None,name
        sources[name]={'local_copy':str(match),'sha256':digest}
    assert meta['evaluation_script_sha256']==queue['source_sha256']['scripts/eval_libero_image_fresh_20261024.py']
    assert meta['flow_matching_source_sha256']==sha(ROOT/'tmp/remote_smolvla_044/modeling_smolvla.py')
    assert meta['render_context_bridge']['physics_modified'] is False
    assert meta['vision_compatibility']['weights_modified'] is False
    assert sha(path)==original
    result={'status':'complete_fresh_native_protocol_weights_sources_and_fixtures_verified',
        'counts':counts,'score':score,'by_fault_mode':data['by_fault_mode'],
        'environment_lifecycle':'fresh_native_per_episode','raw_report':str(path),'raw_report_sha256':original,
        'linux_report_preserved':True,'verified_source_files':sources,'fixture_model_hashes':list(fixture),
        'controller_status':queue['status'],'controller_error_preserved':queue.get('error'),
        'validation_authority':'Independent checks of complete child report, exit0, protocols, weights, source digests and fixtures; controller failures are preserved rather than rewritten.',
        'local_baseline_counts':{k:sum(v) for k,v in local['per_episode'].items()},
        'comparison_limit':'Same task, weights and fixed model positions; software stacks, rendering and accelerator arithmetic differ. Internal weighted result, not a leaderboard submission.',
        'normal20_target_met':counts['clean']==20}
    with (OUT/'validated_fresh_full60.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    args=parser.parse_args()
    r=validate(args.snapshot)
    print(json.dumps({k:r[k] for k in ('status','counts','score','normal20_target_met')},indent=2))
