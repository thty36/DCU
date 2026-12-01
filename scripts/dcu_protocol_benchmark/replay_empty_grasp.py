"""Read-only audit of the first sustained closing attempt in each diagnostic replay."""
import argparse
import hashlib
import json
from pathlib import Path

from replay_grasp_monitor import two_fingers


TARGETS = frozenset(('r1_case05', 'r1_case13', 'r1_case45', 'r1_case53', 'r2_case05',
                     'r2_case13', 'r2_case45', 'r3_case44', 'r3_case45', 'r3_case53'))


def first_run(frames, width, predicate):
    run = 0
    for i, frame in enumerate(frames):
        run = run + 1 if predicate(frame) else 0
        if run == width:
            return i + 1 - width
    return None


def observe_attempt(data):
    frames = data['full_telemetry']
    left, right = data['replay']['settling']['fingers_after_m']
    result = {'id': data['id'], 'condition': data['case']['condition'], 'target': data['id'] in TARGETS,
              'success': data['replay']['success'], 'first_contact': data['evidence']['first_contact'],
              'settled_gap_mm': 1000 * abs(left - right)}
    start = first_run(frames, 5, lambda r: r['action'][6] > 0)
    if start is None:
        return result
    # Ignore isolated zero/open commands when delimiting an attempt. Require three opens to end it.
    next_open = first_run(frames[start + 5:], 3, lambda r: r['action'][6] < 0)
    end = len(frames) if next_open is None else start + 5 + next_open
    attempt = frames[start:end]
    held = first_run(attempt, 3, lambda r: r['cup_lift_m'] >= .02 and two_fingers(r))
    touch = result['first_contact']
    full_open = next((f['step'] for f in frames[:start] if f['finger_gap_mm'] >= 78), None)
    pre = frames[max(0, start - 1)]
    contact_frames = [r for r in attempt if r['contacts']['finger_cup']]
    result.update(close_start=attempt[0]['step'], gap_before_close_mm=pre['finger_gap_mm'],
                  gap_after_3_mm=attempt[2]['finger_gap_mm'], gap_after_5_mm=attempt[4]['finger_gap_mm'],
                  gap_after_8_mm=attempt[7]['finger_gap_mm'] if len(attempt) >= 8 else None,
                  held_step=attempt[held]['step'] if held is not None else None,
                  opened_to_78_before_close=full_open, opened_to_78_before_touch=(full_open is not None and
                                                                                touch is not None and full_open < touch),
                  eef_minus_cup_before_close_mm=[1000 * (a-b) for a,b in zip(pre['eef_m'], pre['cup_m'], strict=True)],
                  observed_contact_frames=len(contact_frames),
                  closed_attempt=[(r['step'], r['action'][6], r['finger_gap_mm']) for r in attempt])
    return result


def replay_trigger(attempt, threshold_mm):
    close_run = below = 0
    for step, command, gap in attempt:
        close_run = close_run + 1 if command > 0 else 0
        below = below + 1 if command > 0 and gap < threshold_mm else 0
        if close_run >= 5 and below >= 3:
            return step
    return None


def audit(root):
    index = json.loads((root / 'slices.json').read_bytes())
    assert index['status'] == 'complete' and len(index['results']) == 51
    result = []
    for row in index['results']:
        raw = (root / 'episodes' / (row['id'] + '.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['sha256']
        result.append(observe_attempt(json.loads(raw)))
    samples = [r for r in result if 'close_start' in r]
    targets = [r for r in samples if r['target'] and r['held_step'] is None]
    held = [r for r in samples if r['held_step'] is not None]
    thresholds = sorted(set([5, 8, 10, 12, 15, 18] + [i / 4 for i in range(1, 81)]))
    scores = []
    for threshold in thresholds:
        outcomes = {r['id']: replay_trigger(r['closed_attempt'], threshold) for r in samples}
        false = {r['id']: outcomes[r['id']] for r in held
                 if outcomes[r['id']] is not None and outcomes[r['id']] <= r['held_step']}
        hits = {r['id']: outcomes[r['id']] for r in targets if outcomes[r['id']] is not None}
        scores.append({'threshold_mm': threshold, 'target_hits': hits, 'false_on_held': false})
    for row in samples:
        del row['closed_attempt']
    return {'samples': result, 'threshold_audit': scores}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    print(json.dumps(audit(cli.parse_args().root), allow_nan=False), flush=True)
