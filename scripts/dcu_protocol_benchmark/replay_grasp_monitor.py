"""Score a read-only gripper monitor against complete diagnostic replay traces."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


TARGETS = ('r1_case13', 'r1_case45', 'r1_case53', 'r2_case05', 'r2_case13', 'r2_case45',
           'r3_case44', 'r3_case45', 'r3_case53')


class GraspMonitor:
    def __init__(self, lower_mm, upper_mm):
        self.lower_mm = lower_mm
        self.upper_mm = upper_mm
        self.streak = 0
        self.is_holding_cup = False

    def observe(self, command, gap_mm):
        closing = command > 0
        in_range = self.lower_mm <= gap_mm <= self.upper_mm
        is_dropped = self.is_holding_cup and closing and gap_mm < self.lower_mm
        self.streak = self.streak + 1 if closing and in_range else 0
        self.is_holding_cup = self.streak >= 3
        return self.is_holding_cup, is_dropped


def two_fingers(frame):
    geoms = {geom for pair in frame['contacts']['finger_cup'] for geom in pair}
    return all(any(geom.startswith(prefix) for geom in geoms)
               for prefix in ('gripper0_finger1_', 'gripper0_finger2_'))


def held_before_insertion(frames):
    inserted = False
    labels = []
    for frame in frames:
        inserted |= frame['in_region']
        labels.append(not inserted and frame['cup_lift_m'] >= .02 and two_fingers(frame))
    return labels


def confirmed_losses(frames, held):
    streak = peak = 0
    armed = False
    for i, frame in enumerate(frames):
        if frame['in_region']:
            break
        streak = streak + 1 if held[i] else 0
        if streak >= 3:
            armed = True
        if not armed:
            continue
        peak = max(peak, frame['cup_lift_m'])
        if i == 0 or not frames[i-1]['contacts']['finger_cup'] or len(frames) - i < 5:
            continue
        window = frames[i:i + 20]
        if any(r['in_region'] or r['contacts']['finger_cup'] for r in window[:5]):
            continue
        for candidate in window:
            if candidate['in_region'] or candidate['contacts']['finger_cup']:
                break
            if (candidate['step'] - frame['step'] >= 4 and peak - candidate['cup_lift_m'] >= .02
                    and candidate['eef_cup_m'] >= .075):
                yield frame['step'], candidate['step']
                armed = False
                peak = 0
                break


def percentile(values, p):
    values = sorted(values)
    index = p * (len(values) - 1)
    low = int(index)
    return values[low] + (index - low) * (values[math.ceil(index)] - values[low])


def distribution(values):
    return {key: round(percentile(values, p), 4) for key, p in
            (('min', 0), ('p01', .01), ('p05', .05), ('median', .5), ('p95', .95), ('p99', .99), ('max', 1))} | {
                'frames': len(values)}


def gripper_window(frames, onset):
    before = frames[max(0, onset-11):onset-1]
    return [{'step': frame['step'], 'command': round(frame['action'][6], 6),
             'gap_mm': round(frame['finger_gap_mm'], 4)} for frame in before]


def audit(root):
    index = json.loads((root / 'slices.json').read_bytes())
    assert index['status'] == 'complete' and len(index['results']) == 51
    rows = []
    for entry in index['results']:
        payload = (root / 'episodes' / (entry['id'] + '.json')).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == entry['sha256']
        row = json.loads(payload)
        frames = row['full_telemetry']
        assert [r['step'] for r in frames] == list(range(1, row['replay']['control_steps'] + 1))
        rows.append((row, held_before_insertion(frames)))

    calibration = []
    all_success = []
    empty_closed = []
    for row, held in rows:
        close_run = 0
        success = row['replay']['success']
        for frame, grab in zip(row['full_telemetry'], held, strict=True):
            close_run = close_run + 1 if frame['action'][6] > 0 else 0
            gap = frame['finger_gap_mm']
            if success and grab:
                all_success.append(gap)
                if row['id'].startswith('r1_'):
                    calibration.append(gap)
            if close_run >= 8 and not frame['contacts']['finger_cup'] and not frame['contacts']['finger_oven']:
                empty_closed.append(gap)

    scale = distribution(calibration)
    report = {'calibration_r1': scale, 'successful_held_gap_mm': distribution(all_success),
              'empty_closed_gap_mm': distribution(empty_closed), 'targets': [], 'confirmed_events': [],
              'holdout_scenario_counts': dict(Counter(row['case']['condition'] for row, _ in rows
                                                      if not row['id'].startswith('r1_')))}
    counts = Counter()
    for row, held in rows:
        frames = row['full_telemetry']
        holdout = not row['id'].startswith('r1_')
        monitor = GraspMonitor(scale['p01'], scale['p99'])
        predicted = []
        false_positive = False
        for frame, grab in zip(frames, held, strict=True):
            command = frame['action'][6]
            state, drop = monitor.observe(command, frame['finger_gap_mm'])
            if drop:
                predicted.append(frame['step'])
            if holdout and grab:
                counts['positive_frames'] += 1
                counts['true_positive_frames'] += state
            elif holdout and not frame['contacts']['finger_cup']:
                counts['negative_frames'] += 1
                counts['false_positive_frames'] += state
                if command > 0:
                    counts['closed_negative_frames'] += 1
                    counts['closed_false_positive_frames'] += state
                false_positive |= state
        losses = list(confirmed_losses(frames, held))
        if holdout:
            counts['episodes'] += 1
            counts['episodes_with_false_holding'] += false_positive
            real = {onset for onset, _ in losses}
            counts['reference_losses'] += len(real)
            counts['predicted_losses'] += len(predicted)
            counts['exact_losses'] += len(real.intersection(predicted))
        if losses:
            report['confirmed_events'].append({'id': row['id'], 'predicted': predicted, 'reference': [
                {'onset': onset, 'confirmed': confirmed, 'before': gripper_window(frames, onset),
                 'onset_command': frames[onset-1]['action'][6], 'onset_gap_mm': frames[onset-1]['finger_gap_mm']}
                for onset, confirmed in losses]})

        if row['id'] not in TARGETS:
            continue
        lift = row['evidence']['first_lift']
        elevated = [f for f in frames[:-5] if f['step'] >= lift - 10 and f['cup_lift_m'] >= .01
                    and f['contacts']['finger_cup']
                    and all(not g['contacts']['finger_cup'] for g in frames[f['step']:f['step']+5])]
        last_touch = elevated[-1] if elevated else None
        entry = {'id': row['id'], 'first_lift_20mm': lift, 'bilateral_while_lifted_frames': sum(held),
                 'prelift_bilateral_frames': sum(two_fingers(f) for f in frames[:lift-1]),
                 'confirmed_drop': losses, 'detector_drop': predicted}
        if last_touch:
            first_no_touch = last_touch['step'] + 1
            before = frames[max(0, first_no_touch-11):first_no_touch-1]
            entry.update(first_no_touch_after_elevated_contact=first_no_touch,
                         before=gripper_window(frames, first_no_touch),
                         before_open_steps=[f['step'] for f in before if f['action'][6] < 0],
                         before_command_range=[round(fn(f['action'][6] for f in before), 6) for fn in (min, max)],
                         before_gap_range_mm=[round(fn(f['finger_gap_mm'] for f in before), 4) for fn in (min, max)],
                         gap_last_touch_mm=round(last_touch['finger_gap_mm'], 4),
                         gap_first_no_touch_mm=round(frames[first_no_touch-1]['finger_gap_mm'], 4))
        report['targets'].append(entry)
    report['holdout'] = dict(counts)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory holding slices.json and the episode files')
    args = parser.parse_args()
    print(json.dumps(audit(args.root), ensure_ascii=False, allow_nan=False), flush=True)
