"""Render selected LIBERO episodes by replaying their saved controls."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'protocol_failure_slices_20261117_02'
sys.path.insert(0, str(ROOT.parent / 'protocol_c01_ns1_three_20261116'))
import diagnose_protocol as engine


CASE_IDS = (
    'r1_case05', 'r1_case13', 'r1_case45', 'r1_case50', 'r1_case53',
    'r2_case05', 'r2_case13', 'r2_case45', 'r3_case44', 'r3_case45', 'r3_case53',
)
SUCCESS_IDS = ('r1_case06', 'r2_case14', 'r3_case12')
SIZE = 384
FONT_PATH = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
FONT = ImageFont.truetype(str(FONT_PATH), 16) if FONT_PATH.is_file() else ImageFont.load_default()


def frame(obs, title, step, total_steps, row):
    picture = Image.new('RGB', (2 * SIZE, SIZE + 80), '#16212e')
    for column, camera in enumerate(('image', 'image2')):
        pixels = obs['pixels'][camera]
        camera_image = Image.fromarray(pixels[::-1, ::-1]).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        picture.paste(camera_image, (column * SIZE, 34))
    draw = ImageDraw.Draw(picture)
    draw.text((12, 8), 'Main camera / live', fill='white', font=FONT)
    draw.text((SIZE + 12, 8), 'Wrist camera / live', fill='white', font=FONT)
    distance = '' if row is None else f"   Mug to target: {100 * row['cup_to_region_m']:.1f} cm"
    draw.text((12, SIZE + 42), f'{title}   |   Step {step:03d}/{total_steps}{distance}', fill='white', font=FONT)
    return np.asarray(picture)


def render(suite, summary, directory):
    key = summary['id']
    source_path = SOURCE / 'episodes' / f'{key}.json'
    if engine.sha(source_path) != summary['sha256']:
        raise RuntimeError(f'{key}: source checksum differs')
    record = json.loads(source_path.read_text())
    trace = record['full_telemetry']
    case = record['case']
    total_steps = record['replay']['control_steps']
    succeeded = record['replay']['success']
    if (succeeded != summary['success'] or not 0 < total_steps <= int(case['max_control_steps'])
            or [row['step'] for row in trace] != list(range(1, total_steps + 1))):
        raise RuntimeError(f'{key}: invalid recorded controls or outcome')

    raw, obs, settling = engine.initialize(suite, case, record['config'])
    try:
        if settling != record['replay']['settling']:
            raise RuntimeError(f'{key}: stabilization state differs')
        sim = engine.EpisodeTrace(raw, obs)
        outcome = 'success' if succeeded else 'failure'
        title = f"{key} ({case['condition']}, {case['fault_type']}, {outcome})"
        # The diagnostic cameras show the simulated scene even when the policy input was faulty.
        errors = np.zeros(3)
        with TemporaryDirectory(dir=directory) as staging:
            temporary = Path(staging) / f'{key}.mp4'
            with imageio.get_writer(temporary, fps=settling['control_hz'], codec='libx264',
                                    macro_block_size=8, output_params=['-threads', '2', '-movflags', '+faststart']) as writer:
                writer.append_data(frame(obs, title, 0, total_steps, None))
                for row in trace:
                    obs, done, success = engine.protocol.native_step(raw, np.asarray(row['action'], dtype=np.float32))
                    last_step = row['step'] == total_steps
                    if success != (succeeded and last_step) or (done and not last_step):
                        raise RuntimeError(f"{key}: termination differs at step {row['step']}")
                    state = obs['robot_state']
                    actual = (state['eef']['pos'], sim.sim.data.body_xpos[sim.mug_id], state['gripper']['qpos'])
                    expected = (row['eef_m'], row['cup_m'], row['fingers_m'])
                    errors = np.maximum(errors, [np.max(np.abs(a - b)) for a, b in zip(actual, expected, strict=True)])
                    writer.append_data(frame(obs, title, row['step'], total_steps, row))
            if not np.all(errors <= 1e-5):
                raise RuntimeError(f'{key}: replay drift in EEF, mug or fingers (m): {errors}')
            with imageio.get_reader(temporary) as reader:
                if reader.count_frames() != total_steps + 1:
                    raise RuntimeError(f'{key}: expected {total_steps + 1} video frames')
                reader.get_data(total_steps)
            video = directory / temporary.name
            temporary.rename(video)
        return {'id': key, 'condition': case['condition'], 'fault': case['fault_type'], 'frames': total_steps + 1,
                'success': succeeded,
                'fps': settling['control_hz'], 'max_errors_m': dict(zip(('eef', 'cup', 'fingers'), errors.tolist())),
                'bytes': video.stat().st_size, 'sha256': engine.sha(video), 'video': video.name}
    finally:
        raw.close()


def main():
    render_successes = sys.argv[1:] == ['--success']
    if sys.argv[1:] and not render_successes:
        raise SystemExit('Usage: render_transport_replays.py [--success]')
    case_ids = SUCCESS_IDS if render_successes else CASE_IDS
    report = {'status': 'running', 'results': []}
    report_path = ROOT / 'replay_report.json'
    if report_path.exists():
        raise RuntimeError('Replay output directory already used')
    engine.write_json(report_path, report)
    try:
        source = json.loads((SOURCE / 'slices.json').read_text())
        selected = {row['id']: row for row in source['results'] if row['id'] in case_ids}
        if source['status'] != 'complete' or set(selected) != set(case_ids):
            raise RuntimeError('Missing completed source replays')
        if render_successes:
            if any(not row['success'] or row['scenario'] != 'clean' or row['fault'] != 'none'
                   for row in selected.values()):
                raise RuntimeError('Expected successful replays with both cameras active')
        elif any(row['success'] or row['label'] != 'other_transport_failure' or row['closest_region_m'] <= .08
                 for row in selected.values()):
            raise RuntimeError('Source group differs from the eleven failures')
        engine.install_software_egl_context()
        suite = engine.benchmark.get_benchmark_dict()['libero_10']()
        for key in case_ids:
            report['active'] = key
            engine.write_json(report_path, report)
            print('START', key, flush=True)
            report['results'].append(render(suite, selected[key], ROOT))
            engine.write_json(report_path, report)
            print('DONE', key, flush=True)
        report.update(status='complete', active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        engine.write_json(report_path, report)


if __name__ == '__main__':
    main()
