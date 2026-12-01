"""Run the unchanged three-case low-approach candidate on the official 60-case manifest."""
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PROBE = ROOT.parent / 'protocol_low_approach_probe_20261117'
sys.path.insert(0, str(PROBE))
import probe_low_approach as candidate


PRIOR = candidate.prior
ENGINE = PRIOR.ENGINE
BASE = PRIOR.BASE
NAME = 'phase_ns5_low_approach'
GROUPS = ('clean', 'main_fault', 'wrist_fault')
TARGETS = {'clean': 15, 'wrist_fault': 10, 'score': 62}
SOURCES = tuple(Path(module.__file__).resolve() for module in (candidate, PRIOR, PRIOR.video, PRIOR.SOURCE, BASE, ENGINE))


def load_reference(path, arm):
    reference = json.loads(path.read_text())
    rows = [row for row in reference['results'] if row['arm'] == arm]
    if reference['status'] != 'complete' or len(rows) != 60 or len({r['case']['case_id'] for r in rows}) != 60:
        raise RuntimeError(f'Missing official cases in reference {path}')
    return {r['case']['case_id']: r for r in rows}, reference['scores'][arm]


def confirmed_regrasp(diagnostic):
    ends = [event['end'] for event in diagnostic['empty_grasp_recovery'] if 'end' in event]
    if not ends:
        return False
    consecutive = 0
    for frame in diagnostic['grasp_probe_frames']:
        if frame['step'] > ends[-1]:
            valid = frame['both_fingers'] and frame['cup_rise_mm'] >= 20
            consecutive = consecutive + 1 if valid else 0
            if consecutive >= 3:
                return True
    return False


def summarize(rows, refs, status):
    groups = {group: {'done': 0, 'success': 0, 'total': 20} for group in GROUPS}
    recovery = dict.fromkeys(('triggers', 'open_and_lift_completed', 'cases', 'success_after_trigger', 'failed_after_trigger',
                              'success_with_confirmed_regrasp'), 0)
    reasons = {}
    comparisons = {name: {**dict.fromkeys(('gained', 'lost', 'gain_after_trigger', 'gain_with_confirmed_regrasp',
                                          'reference_failed_among_triggered'), 0),
                          'by_scenario': {g: {'gained': 0, 'lost': 0} for g in GROUPS}}
                   for name in refs}
    for row in rows:
        case = row['case']
        group = case['condition']
        success = row['success']
        groups[group]['done'] += 1
        groups[group]['success'] += success
        events = row['diagnostic']['empty_grasp_recovery']
        regrasp = bool(success and events and confirmed_regrasp(row['diagnostic']))
        if events:
            recovery['cases'] += 1
            recovery['triggers'] += len(events)
            recovery['open_and_lift_completed'] += sum(event.get('outcome') == 'lift_reached' for event in events)
            recovery['success_after_trigger'] += success
            recovery['failed_after_trigger'] += not success
            recovery['success_with_confirmed_regrasp'] += regrasp
            for event in events:
                reason = event['reason']
                reasons[reason] = reasons.get(reason, 0) + 1
        for name, ref in refs.items():
            prior_row = ref[case['case_id']]
            if prior_row['case'] != case:
                raise RuntimeError('Paired reference manifest differs')
            tally = comparisons[name]
            tally['reference_failed_among_triggered'] += bool(events and not prior_row['success'])
            if success != prior_row['success']:
                key = 'gained' if success else 'lost'
                tally[key] += 1
                tally['by_scenario'][group][key] += 1
                tally['gain_after_trigger'] += bool(success and events)
                tally['gain_with_confirmed_regrasp'] += regrasp
    for tally in comparisons.values():
        tally['net_success_change'] = tally['gained'] - tally['lost']
        failures = tally['reference_failed_among_triggered']
        tally['confirmed_rescue_rate_among_triggered_reference_failures'] = (
            tally['gain_with_confirmed_regrasp'] / failures if failures else None)
    recovery.update(by_reason=reasons, success_rate_among_triggered=(recovery['success_after_trigger'] / recovery['cases']
                                                                     if recovery['cases'] else None))
    score = None
    thresholds = None
    if status == 'complete':
        c, m, w = (groups[group]['success'] for group in GROUPS)
        score = 2*c + 1.5*(m+w)
        thresholds = {'clean_at_least_15': c >= TARGETS['clean'], 'wrist_at_least_10': w >= TARGETS['wrist_fault'],
                      'score_at_least_62': score >= TARGETS['score']}
    return {'status': status, 'done': len(rows), 'total': 60, 'scenes': groups, 'recovery': recovery,
            'paired_comparisons': comparisons, 'score': score, 'thresholds': thresholds,
            'last_case': rows[-1]['case']['case_id'] if rows else None}


def main():
    settings = {**PRIOR.SETTINGS, **candidate.UPDATES}
    probe_path = PROBE / 'probe_report.json'
    probe = json.loads(probe_path.read_text())
    if probe['status'] != 'complete' or probe['settings'] != settings:
        raise RuntimeError('Three-case policy settings changed')
    if ENGINE.sha(Path(candidate.__file__)) != json.loads((PROBE / 'launch.json').read_text())['source_sha256']:
        raise RuntimeError('Three-case policy source changed')
    ref_paths = {'phase_ns5_64': (BASE.ROOT / 'diagnosis.json', 'phase_ns5'),
                 'empty_grasp_reset_55_5': (PRIOR.video.SOURCE / 'diagnosis.json', 'phase_ns5_empty_grasp_reset')}
    refs, prior_scores = {}, {}
    for name, (path, arm) in ref_paths.items():
        refs[name], prior_scores[name] = load_reference(path, arm)
    frozen = {'settings': settings, 'source_sha256': {str(p): ENGINE.sha(p) for p in (*SOURCES, Path(__file__))},
              'probe_sha256': ENGINE.sha(probe_path), 'base_package_sha256': ENGINE.sha(ENGINE.PACKAGE / 'manifest.json'),
              'reference_sha256': {name: ENGINE.sha(path) for name, (path, _) in ref_paths.items()},
              'reference_scores': prior_scores, 'targets': TARGETS}
    ENGINE.write_json(ROOT / 'manifest.json', frozen)
    with (ROOT / 'confirmation.json').open('x') as stream:
        json.dump({NAME: {'phase_ns': 5}}, stream)
    completed = []

    def publish(status):
        progress = summarize(completed, refs, status)
        ENGINE.write_json(ROOT / 'progress.json', progress)
        print('SUMMARY', json.dumps(progress, separators=(',', ':')), flush=True)

    def run_episode(suite, case, config, model, roles, clean):
        result = BASE.run_episode(suite, case, config, model, roles, clean)
        completed.append({'case': case, **result})
        publish('running')
        return result

    publish('running')
    try:
        with patch.object(PRIOR, 'SETTINGS', settings), patch.multiple(
                ENGINE, ROOT=ROOT, full60_plan=BASE.plan, DiagnosticPolicy=candidate.LowApproach,
                record_rollout=candidate.record, run_episode=run_episode, initialize=BASE.initialize,
                make_pre_post_processors=BASE.processors):
            ENGINE.main()
        report = json.loads((ROOT / 'diagnosis.json').read_text())
        if (report['status'] != 'complete' or len(completed) != 60 or len(report['results']) != 60
                or report['package_sha256'] != frozen['base_package_sha256']):
            raise RuntimeError('Official result did not complete')
        final = summarize(completed, refs, 'complete')
        if final['score'] != report['scores'][NAME]['score']:
            raise RuntimeError('Progress summary differs from official scoring')
        if any(ENGINE.sha(Path(name)) != digest for name, digest in frozen['source_sha256'].items()):
            raise RuntimeError('A frozen source changed during the evaluation')
        publish('complete')
    except BaseException:
        publish('failed')
        raise


if __name__ == '__main__':
    main()
