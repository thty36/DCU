"""Export recorded failures and rerun their cases with full offline telemetry."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent / 'protocol_c01_ns1_three_20261116'
sys.path.insert(0, str(FORMAL))
import diagnose_protocol as engine

import numpy as np


def failure_group(item):
    if item['success']:
        return None
    case = item['case']
    d = item['diagnostic']
    if case['condition'] not in ('clean', 'wrist_fault'):
        return None
    if d['first_mug_contact'] is None:
        return None
    if d['first_mug_lift_2cm'] is not None and not any(goal.startswith('in ') for goal in d['first_goal_true']):
        return 'lifted_no_insertion'
    if case['condition'] == 'wrist_fault' and d['first_mug_lift_2cm'] is None:
        return 'wrist_contact_no_lift'
    return None


def originals():
    summary = json.loads((FORMAL / 'comparison.json').read_text())
    assert summary['status'] == 'complete'
    manifest_path = FORMAL / 'package_manifest.json'
    assert engine.sha(manifest_path) == summary['package_sha256']
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest['files_sha256'].items():
        assert engine.sha(FORMAL / name) == digest
    engine.run_comparison.PACKAGE = engine.PACKAGE
    assert engine.verify_package() == summary['base_package_sha256']
    plan = []
    exported = []
    for round_info in summary['rounds']:
        path = FORMAL / f"round_{round_info['round']}" / 'diagnosis.json'
        assert engine.sha(path) == round_info['report_sha256']
        report = json.loads(path.read_text())
        assert len(report['results']) == 60 and not report['diagnostic_only']
        for item in report['results']:
            group = failure_group(item)
            if group is None:
                continue
            source = Path(item['artifact'])
            assert source.is_relative_to(path.parent) and engine.sha(source) == item['sha256']
            replay_id = f"r{round_info['round']}_case{item['case']['case_id']}"
            original = json.loads(source.read_text())
            early = original['diagnostic']['first_50_actions']
            assert len(early) == 50 and len(original['inference_calls']) == 50
            plan.append({'id': replay_id, 'round': round_info['round'], 'group': group, 'case': item['case'],
                         'config': item['config'], 'source': str(source), 'sha256': item['sha256']})
            exported.append({'id': replay_id, 'group': group, 'case': item['case'], 'source': str(source),
                             'sha256': item['sha256'], 'first_50_actions': early,
                             'first_action_chunks': original['first_action_chunks'],
                             'original_last_50_actions': None,
                             'diagnostic_summary': {k: v for k, v in original['diagnostic'].items() if k != 'first_50_actions'}})
    counts = Counter((row['case']['condition'], row['group']) for row in plan)
    assert counts == {
        ('clean', 'lifted_no_insertion'): 19, ('wrist_fault', 'lifted_no_insertion'): 19,
        ('wrist_fault', 'wrist_contact_no_lift'): 13}, counts
    engine.write_json(ROOT / 'original_slices.json', {'package_sha256': summary['package_sha256'], 'originals': exported})
    return plan, summary['package_sha256']


class FullTrace(engine.EpisodeTrace):
    def __init__(self, raw, obs):
        super().__init__(raw, obs)
        model = self.sim.model
        self.body_names = [str(model.body_id2name(i)).lower() for i in range(model.nbody)]
        parent_ids = model.body_parentid

        def belongs(body, test):
            while body > 0:
                if test(body):
                    return True
                body = int(parent_ids[body])
            return False

        self.mug_geoms = {i for i, b in enumerate(model.geom_bodyid) if belongs(int(b), lambda j: j == self.mug_id)}
        self.oven_geoms = {i for i, b in enumerate(model.geom_bodyid) if belongs(int(b), lambda j: 'microwave' in self.body_names[j])}
        self.door_geoms = {i for i, b in enumerate(model.geom_bodyid) if belongs(int(b), lambda j: 'microdoor' in self.body_names[j])}
        self.finger_geoms = {i for i, b in enumerate(model.geom_bodyid)
                             if 'finger' in self.geoms[i] or 'finger' in self.body_names[int(b)]}
        if not all((self.mug_geoms, self.oven_geoms, self.door_geoms, self.finger_geoms)):
            raise RuntimeError('Missing diagnostic mug, oven, door or finger colliders')
        self.site = next(goal[2] for goal in self.goals if goal[0] == 'in')
        self.site_size = np.asarray(self.inner.object_sites_dict[self.site].size)
        self.hinge = self.inner.fixtures_dict['microwave_1'].joints[0]
        self.summary['full_telemetry'] = []
        self.summary['initial_mug_m'] = self.sim.data.body_xpos[self.mug_id].tolist()
        self.summary['initial_eef_m'] = obs['robot_state']['eef']['pos'].tolist()
        self.summary['initial_hinge_rad'] = float(self.sim.data.get_joint_qpos(self.hinge))

    def record(self, step, obs, action):
        super().record(step, obs, action)
        sim_data = self.sim.data
        model = self.sim.model
        cup = sim_data.body_xpos[self.mug_id]
        eef = obs['robot_state']['eef']['pos']
        grip = obs['robot_state']['gripper']['qpos']
        site = sim_data.get_site_xpos(self.site)
        mat = sim_data.get_site_xmat(self.site).reshape(3, 3)
        span = np.abs(mat @ self.site_size)
        lower = site - span
        lower[2] -= 0.01
        upper = site + span
        outside = np.maximum(np.maximum(lower - cup, cup - upper), 0)
        contacts = {'finger_cup': [], 'cup_oven': [], 'finger_oven': []}
        for c in sim_data.contact[:sim_data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = (g1, g2)
            labels = [model.geom_id2name(i) or f'geom_{i}' for i in pair]
            cup1, cup2 = g1 in self.mug_geoms, g2 in self.mug_geoms
            finger1, finger2 = g1 in self.finger_geoms, g2 in self.finger_geoms
            oven1, oven2 = g1 in self.oven_geoms, g2 in self.oven_geoms
            if (cup1 and finger2) or (cup2 and finger1):
                contacts['finger_cup'].append(labels)
            if (cup1 and oven2) or (cup2 and oven1):
                contacts['cup_oven'].append({'pair': labels, 'door': any(i in self.door_geoms for i in pair)})
            if (finger1 and oven2) or (finger2 and oven1):
                contacts['finger_oven'].append({'pair': labels, 'door': any(i in self.door_geoms for i in pair)})
        state = self.summary['final_goal']
        self.summary['full_telemetry'].append({'step': step, 'action': action.tolist(), 'eef_m': eef.tolist(),
            'eef_quat': obs['robot_state']['eef']['quat'].tolist(), 'fingers_m': grip.tolist(),
            'finger_gap_mm': 1000 * abs(float(grip[0] - grip[1])), 'cup_m': cup.tolist(),
            'cup_quat': sim_data.body_xquat[self.mug_id].tolist(), 'cup_lift_m': float(cup[2] - self.z_start),
            'eef_cup_m': float(np.linalg.norm(eef - cup)), 'cup_to_region_m': float(np.linalg.norm(outside)),
            'in_region': next(value for name, value in state.items() if name.startswith('in ')),
            'door_closed': next(value for name, value in state.items() if name.startswith('close ')),
            'hinge_rad': float(sim_data.get_joint_qpos(self.hinge)), 'contacts': contacts})


def evidence(trace, lift_step, contact_step):
    """Report operational indicators and their measured onset, with explicit uncertainty."""
    after = [r for r in trace if lift_step is not None and r['step'] >= lift_step]
    first_closes = [r['step'] for r in trace if r['action'][6] > 0]
    first_close = first_closes[0] if first_closes else None
    after_contact_close = next((step for step in first_closes if contact_step is not None and step >= contact_step), None)
    approach = min(after, key=lambda row: row['cup_to_region_m'], default=None)
    preinsert_collision = [r for r in after if not r['in_region'] and r['cup_to_region_m'] <= .08
                           and (r['contacts']['cup_oven'] or r['contacts']['finger_oven'])]
    stalled_contact = next((r for r in preinsert_collision if
        sum(r['step'] <= other['step'] < r['step'] + 15 for other in preinsert_collision) >= 3 and
        r['cup_to_region_m'] - min(x['cup_to_region_m'] for x in after if r['step'] <= x['step'] < r['step']+15) < .008), None)
    separated = None
    peak = 0.0
    last_finger_contact = None
    for r in after:
        peak = max(peak, r['cup_lift_m'])
        if r['contacts']['finger_cup']:
            last_finger_contact = r['step']
        elif (last_finger_contact is not None and r['step']-last_finger_contact >= 5 and not r['in_region']
              and peak - r['cup_lift_m'] >= .02 and r['eef_cup_m'] >= .075):
            separated = r
            break
    inside = [r for r in after if r['in_region']]
    no_release = len(inside) >= 10 and all(r['action'][6] > 0 for r in inside[-10:]) and bool(inside[-1]['contacts']['finger_cup'])
    recovered_lift = separated and any(r['step'] > separated['step']+8 and r['contacts']['finger_cup'] and r['cup_lift_m'] >= .02 for r in after)
    if stalled_contact and (not separated or stalled_contact['step'] <= separated['step']):
        label = 'collision_stall_observed'
    elif separated and not recovered_lift:
        label = 'drop_with_separation'
    elif no_release:
        label = 'in_region_still_held'
    elif after and approach['cup_to_region_m'] <= .03 and approach['action'][6] > 0:
        label = 'near_region_uninserted'
    elif after:
        label = 'other_transport_failure'
    elif contact_step is not None:
        label = ('no_close_command' if first_close is None else 'close_before_contact' if first_close < contact_step-5
                 else 'close_after_contact' if first_close > contact_step+5 else 'close_near_contact')
    else:
        label = 'no_contact'
    return {'label': label, 'first_close': first_close, 'first_close_after_contact': after_contact_close,
            'first_contact': contact_step, 'first_lift': lift_step,
            'collision_stall_step': stalled_contact['step'] if stalled_contact else None,
            'collision_steps_near_outside_region': len(preinsert_collision),
            'separation_step': separated['step'] if separated else None,
            'separation_recent_open': (any(r['action'][6] < 0 for r in after if separated['step']-12 <= r['step'] <= separated['step'])
                                       if separated else None),
            'regrasp_after_separation': bool(recovered_lift), 'inside_steps': len(inside),
            'inside_still_held': bool(no_release), 'closest_region_m': approach['cup_to_region_m'] if approach else None}


def main():
    index = ROOT / 'slices.json'
    if index.exists():
        raise RuntimeError('Preserve this diagnostic run and its logs')
    report = {'status': 'preparing', 'source_sha256': engine.sha(Path(__file__)), 'results': []}
    engine.write_json(index, report)
    try:
        plan, manifest_hash = originals()
        report.update(status='running', plan=plan, reference_manifest_sha256=manifest_hash)
        engine.write_json(index, report)
        engine.install_software_egl_context()
        engine.install_training_vision_positions()
        specs = json.loads((engine.PACKAGE / 'candidates.json').read_text())
        roles = {role: engine.PACKAGE / 'heads' / head for role, head in specs['candidates']['c01_triple'].items()}
        clean = roles['default']
        cfg = engine.load_image_compatible_config(clean)
        cfg.pretrained_path = str(clean)
        policy = engine.load_image_compatible_policy(cfg, clean)
        for role, path in roles.items():
            if role != 'default':
                engine.validate_adapter_pair(clean, path)
                policy.load_adapter(str(path), adapter_name=role, is_trainable=False)
        report['loaded'] = {role: engine.verify_loaded_adapter(policy, path, role) for role, path in roles.items()}
        policy.eval()
        engine.EpisodeTrace = FullTrace
        suite = engine.benchmark.get_benchmark_dict()['libero_10']()
        (ROOT / 'episodes').mkdir()
        for item in plan:
            report['active'] = item['id']
            engine.write_json(index, report)
            restored = engine.run_episode(suite, item['case'], item['config'], policy, roles, clean)
            d = restored['diagnostic']
            trace = d.pop('full_telemetry')
            assert len(trace) == restored['control_steps']
            replay_group = failure_group({'case': item['case'], 'success': restored['success'], 'diagnostic': d})
            original = json.loads(Path(item['source']).read_text())
            first_same = original['inference_calls'][0]['input_sha256'] == restored['inference_calls'][0]['input_sha256']
            early_same = original['first_action_chunks'] == restored['first_action_chunks']
            labels = evidence(trace, d['first_mug_lift_2cm'], d['first_mug_contact'])
            output = ROOT / 'episodes' / (item['id'] + '.json')
            engine.write_json(output, {**item, 'replay': restored, 'full_telemetry': trace, 'last_50': trace[-50:],
                                       'observations_match': first_same, 'first_action_chunks_match': early_same,
                                       'replay_group': replay_group, 'evidence': labels})
            report['results'].append({'id': item['id'], 'original_group': item['group'], 'scenario': item['case']['condition'],
              'fault': item['case']['fault_type'], 'case_id': item['case']['case_id'], 'success': restored['success'],
              'replay_group': replay_group, 'same_failure_group': item['group'] == replay_group,
              'same_first_images': first_same, 'same_early_action_chunks': early_same,
              'artifact': str(output), 'sha256': engine.sha(output), **labels})
            engine.write_json(index, report)
            print(item['id'], replay_group, labels['label'], flush=True)
        rows = report['results']
        with (ROOT / 'failure_clusters.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report.update(status='complete', active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        engine.write_json(index, report)


if __name__ == '__main__':
    main()
