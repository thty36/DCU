"""Audit complete historical episode evidence without allocating a DCU."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CASE = HERE.parent
CONDITIONS = ('clean', 'main_fault', 'wrist_fault')
IDS = [f'{i:02d}' for i in range(1,61)]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def goal(summary, predicate):
    return next((step for key, step in summary['first_goal_true'].items() if key.startswith(predicate+' ')), None)


def loads(rounds):
    assert len(rounds) == 3
    finished = []
    for index, item in enumerate(rounds, 1):
        source = Path(item['report'])
        assert item['cases'] == 60 and sha(source) == item['report_sha256']
        report = read(source)
        rows = report['results']
        assert report['status'] == 'complete' and [row['case']['case_id'] for row in rows] == IDS
        runs = []
        for row in rows:
            path = Path(row['artifact'])
            assert sha(path) == row['sha256'], path
            episode = read(path)
            assert row['case'] == episode['case'] and row['success'] == episode['success']
            assert row['steps'] == episode['control_steps'] and row['config']['K'] == 10
            d = episode['diagnostic']
            start = next((call['at_control_step'] for call in episode['inference_calls'] if call['adapter'] != 'default'), None)
            contact, lift, close = (d[key] for key in ('first_mug_contact','first_mug_lift_2cm','first_close'))
            runs.append({'id':row['case']['case_id'], 'condition':row['case']['condition'],
                         'fault_type':row['case']['fault_type'], 'env_seed':row['case']['env_seed'],
                         'policy_seed':row['case']['policy_seed'], 'round':index, 'success':row['success'], 'steps':row['steps'],
                         'artifact':str(path), 't_route':start, 't_first_contact':contact, 't_first_close':close,
                         't_post_close_lift_proxy':lift if None not in (contact, close, lift) and max(close, contact) <= lift else None,
                         't_cup_in_oven':goal(d,'in'), 't_door_closed':goal(d,'close')})
        counts = [sum(row['success'] for row in runs if row['condition'] == group) for group in CONDITIONS]
        assert counts == [item[key] for key in ('C','M','W')]
        finished.append(runs)
    return finished


def flip(a, b):
    groups = {}
    for condition in CONDITIONS:
        matrix, paired, outcomes = Counter(), Counter(), []
        for left, right in zip(zip(*a), zip(*b), strict=True):
            if left[0]['condition'] != condition:
                continue
            keys = ('id','condition','fault_type','env_seed','policy_seed')
            assert all(tuple(r[k] for k in keys) == tuple(left[0][k] for k in keys) for r in (*left,*right))
            xs, ys = map(lambda items: [int(row['success']) for row in items], (left,right))
            x, y = sum(xs), sum(ys)
            matrix[x,y] += 1
            paired.update(zip(xs,ys))
            outcomes.append({'case_id':left[0]['id'],'new':xs,'reference':ys,'net_successes':x-y})
        extract = lambda pairs: [item['case_id'] for item in outcomes if (sum(item['new']),sum(item['reference'])) in pairs]
        groups[condition] = {'matrix':[[matrix[x,y] for y in range(4)] for x in range(4)],
                             'by_round_paired':{f'{x}/{y}':paired[x,y] for x in range(2) for y in range(2)},
                             'strict_reliable_wins':extract({(3,0)}), 'strict_reliable_losses':extract({(0,3)}),
                             'same_stable_both':extract({(0,0),(3,3)}),
                             'with_within_config_variation':extract({(x,y) for x in range(4) for y in range(4) if x in (1,2) or y in (1,2)}),
                             'cases':outcomes}
    return groups


def funnel(rounds):
    result = {}
    for kind in ('all','freeze','zero'):
        cases = [row for runs in rounds for row in runs if row['condition'] == 'wrist_fault'
                 and (kind == 'all' or row['fault_type'] == kind)]
        previous = cases
        stage_rows = []
        for key in ('t_first_contact','t_post_close_lift_proxy','t_cup_in_oven','t_door_closed'):
            subset = [row for row in previous if row[key] is not None]
            if stage_rows:
                preceding = stage_rows[-1]['key']
                subset = [row for row in subset if row[key] >= row[preceding]]
            stage_rows.append({'key':key,'cases':len(subset),'all_cases':len(cases),'prior_cases':len(previous),
                               'all_pass_rate':len(subset)/len(cases),
                               'conditional_pass_rate':len(subset)/len(previous) if previous else None})
            previous = subset
        result[kind] = {'stages':stage_rows,'successful_episodes':sum(row['success'] for row in cases),
                        'final_pass_with_observed_stage_order':sum(row['success'] for row in previous)}
    return result


def main():
    dual = read(CASE/'protocol_c01_overnight_phase2_20261119/comparison.json')['trials']['main_70_30']
    main80 = read(CASE/'protocol_c01_main_fault_experiments_retry_20261118/comparison.json')
    original = read(CASE/'protocol_c01_ensemble_three_20261118/comparison.json')
    wrist = read(CASE/'protocol_c01_wrist_soup_three_resume_20261118/comparison.json')
    new_rounds = [dual[f'round_{i}'] for i in (1,2,3)]
    selected_main80 = main80['branches'][main80['finalist']]
    main80_rounds = [selected_main80[f'round_{i}'] for i in (1,2,3)]
    a, b, c, w = map(loads, (new_rounds,main80_rounds,original['rounds'],wrist['rounds']))
    findings = {'status':'complete', 'matrix_rows':'main70 wrist70 wins from 0 to 3',
                'matrix_columns':'main80 wrist70 wins from 0 to 3',
                'lift_proxy':'finger contact and close command by first lift of 20 mm; sustained grasp was not logged',
                'same_main_c01_wrist_only':{'unmerged':funnel(c),'wrist70':funnel(w)},
                'context_dual_merged':funnel(a), 'context_main80_wrist70':funnel(b),
                'flips':flip(a,b), 'k10_per_case':a,
                'old_telemetry_missing':['t_transport_enter','gripper_flips', 'transport_drop_count',
                                         'second_difference_motion_l2','per_decision_inference_latency']}
    path = HERE/'offline_causal_audit.json'
    path.with_suffix('.tmp').write_text(json.dumps(findings, indent=2)+'\n')
    path.with_suffix('.tmp').replace(path)
    print(path, flush=True)


if __name__ == '__main__':
    main()
