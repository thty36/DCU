"""Compare completed controlled runs, including exact normal action traces."""
import hashlib
import json
from pathlib import Path

import numpy as np

from fault_results import read_full_result,is_fault_improvement

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/reset_controlled_eval_20261024'
CAND=ROOT/'outputs/wrist_prefix_optimization_20261024'


def main():
    state=json.loads((CAND/'experiment.json').read_text())
    assert state['status']=='completed','Wait until the child process exits and the queue validates its result'
    baseline=read_full_result(BASE/'zero_ns1_full60.json')
    candidate=read_full_result(CAND/'trained_camera_specific_full60.json')
    data=json.loads((CAND/'trained_camera_specific_full60.json').read_text())
    old=json.loads((BASE/'zero_ns1_full60.json').read_text())
    assert candidate['environment_lifecycle']==baseline['environment_lifecycle']=='fresh_native_per_episode'
    selection=candidate['adapter_selection']
    assert selection['fault_inference_steps_by_observed_camera']=={
        'observation.images.camera1':1,'observation.images.camera2':10}
    assert selection['implementation_sha256']==hashlib.sha256((ROOT/'scripts/camera_specific_adapter_policy.py').read_bytes()).hexdigest()
    for source,digest in state['source_sha256'].items():
        assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest
    fixture=set()
    for report in (data,old):
        for rows in report['episode_details'].values():
            for row in rows:
                assert row['native_environment_audit']['property_sampler_count']==3
                fixture.add(row['native_environment_audit']['model_body_pos_sha256'])
    assert len(fixture)==1
    gains={name:{'gained_initial_states':[i for i,(a,b) in enumerate(zip(old['per_episode'][name],values)) if b and not a],
                 'lost_initial_states':[i for i,(a,b) in enumerate(zip(old['per_episode'][name],values)) if a and not b]}
           for name,values in data['per_episode'].items()}
    normal=[]
    for i in range(20):
        left=json.loads((BASE/f'videos/clean_{i:02d}.json').read_text())
        right=json.loads((CAND/f'trained_camera_specific_full60_videos/clean_{i:02d}.json').read_text())
        same=len(left)==len(right) and all(
            np.array_equal(a[key],b[key]) for a,b in zip(left,right) for key in ('state','action'))
        normal.append({'initial_state':i,'all_state_and_action_arrays_bit_exact':bool(same)})
    wrist_screen=json.loads((CAND/'trained_wrist_ns10.json').read_text())
    same_wrist=wrist_screen['per_episode']['image2']==data['per_episode']['image2']
    assert same_wrist,'Fresh-environment wrist outcomes changed with preceding scenarios; investigate before using score'
    result={'status':'independent_full60_validated_and_compared',
        'baseline':{'counts':baseline['counts'],'score':baseline['score']},
        'candidate':{'counts':candidate['counts'],'score':candidate['score']},
        'per_initial_state_changes':gains,'normal_action_trace_checks':normal,
        'all_normal_action_and_state_traces_bit_exact':all(r['all_state_and_action_arrays_bit_exact'] for r in normal),
        'wrist_outcomes_match_independent20':same_wrist,'fixture_model_hashes':list(fixture),
        'normal20_target_met':candidate['counts']['clean']==20,
        'eligible_for_promotion':is_fault_improvement(candidate,baseline),
        'promotion':'none unless actual normal20 and full40fault improvement requirements pass',
        'comparison_scope':'Same original clean head; old shared-fault head NS1 versus new visual-prefix head with observed mainNS1/wristNS10.'}
    with (CAND/'full60_comparison.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='normal_action_trace_checks'},indent=2))


if __name__=='__main__':main()
