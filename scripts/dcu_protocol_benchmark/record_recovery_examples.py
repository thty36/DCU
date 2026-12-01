"""Record and verify examples for each outcome after the screening run completes."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'protocol_empty_grasp_recovery_20261117'
sys.path.insert(0, str(SOURCE))
import run_empty_grasp_recovery as candidate


BASE = candidate.base
ENGINE = BASE.engine
MINIMUM = 2
LABELS = {'normal_success': '双相机正常成功，无恢复', 'recovery_success': '触发恢复后成功',
          'recovery_failure': '触发恢复后失败', 'failure_without_recovery': '失败，无恢复'}
REPORT = ROOT / 'video_report.json'
FONT_PATH = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
FONT = ImageFont.truetype(str(FONT_PATH), 16) if FONT_PATH.is_file() else ImageFont.load_default()


def category(case, success, events):
    if events:
        return 'recovery_success' if success else 'recovery_failure'
    if not success:
        return 'failure_without_recovery'
    return 'normal_success' if case['condition'] == 'clean' else None


def picture(obs, case, steps, action=None, recovering=False):
    size = 320
    frame = Image.new('RGB', (size * 2, size + 80), '#16212e')
    for column, camera in enumerate(('image', 'image2')):
        image = Image.fromarray(obs['pixels'][camera][::-1, ::-1])
        frame.paste(image.resize((size, size), Image.Resampling.BILINEAR), (column*size, 32))
    draw = ImageDraw.Draw(frame)
    draw.text((12, 7), 'Main camera / live simulator view', font=FONT, fill='white')
    draw.text((size+12, 7), 'Wrist camera / live simulator view', font=FONT, fill='white')
    left, right = obs['robot_state']['gripper']['qpos']
    command = '' if action is None else f'   Gripper command {action[-1]:+.2f}'
    draw.text((12, size+40), f"Case {case['case_id']} | {case['condition']} / {case['fault_type']} | Step {steps:03d}",
              font=FONT, fill='white')
    flag = '   RECOVERY' if recovering else ''
    draw.text((12, size+59), f'Finger gap {1000*abs(left-right):.1f} mm{command}{flag}',
              font=FONT, fill='#ffb365' if recovering else 'white')
    return np.asarray(frame)


def record(case_row, suite, model, roles, path):
    case = case_row['case']

    def initialize(*args, **kwargs):
        raw, obs, settling = BASE.initialize(*args, **kwargs)
        try:
            if settling['control_hz'] != 20:
                raise RuntimeError('Unexpected simulator control frequency')
            writer.append_data(picture(obs, case, 0))
        except BaseException:
            raw.close()
            raise
        return raw, obs, settling

    @contextmanager
    def recorded_rollout(raw, trace, policy):
        native = ENGINE.protocol.native_step

        def capture(env, action):
            obs, done, success = native(env, action)
            writer.append_data(picture(obs, case, policy.control_step+1, action, policy.recovery is not None))
            return obs, done, success

        with patch.object(ENGINE.protocol, 'native_step', capture), candidate.record_rollout(raw, trace, policy):
            yield

    with imageio.get_writer(path, fps=20, codec='libx264', macro_block_size=8,
                            output_params=['-threads', '2', '-movflags', '+faststart']) as writer:
        with patch.multiple(ENGINE, DiagnosticPolicy=candidate.EmptyRecoveryPolicy, record_rollout=recorded_rollout,
                            initialize=initialize, make_pre_post_processors=BASE.processors):
            result = BASE.run_episode(suite, case, case_row['config'], model, roles, roles['default'])
    steps = result['control_steps']
    if [r['at_control_step'] for r in result['inference_calls']] != list(range(0, steps, 10)):
        raise RuntimeError('Unexpected decision cadence')
    with imageio.get_reader(path) as reader:
        if reader.count_frames() != steps+1:
            raise RuntimeError('Video frame count differed from executed steps')
        reader.get_data(steps)
    return result


def load_frozen(formal):
    package = ENGINE.PACKAGE
    ENGINE.run_comparison.PACKAGE = package
    if ENGINE.verify_package() != formal['package_sha256']:
        raise RuntimeError('Frozen evaluation package changed')
    manifest = json.loads((SOURCE / 'empty_grasp_manifest.json').read_text())
    if (ENGINE.sha(SOURCE / 'run_empty_grasp_recovery.py') != manifest['source_sha256']
            or ENGINE.sha(SOURCE / 'confirmation.json') != formal['confirmation_sha256']
            or ENGINE.sha(Path(ENGINE.__file__)) != formal['source_sha256']
            or ENGINE.sha(Path(BASE.__file__)) != manifest['baseline_sha256']
            or manifest['settings'] != candidate.SETTINGS):
        raise RuntimeError('Screened recovery implementation changed')
    suite = ENGINE.benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(9)
    bundle = json.loads((package / 'candidates.json').read_text())
    assets = {'task': Path(ENGINE.get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file,
              'initial_states': Path(ENGINE.get_libero_path('init_states')) / task.problem_folder / task.init_states_file}
    if {key: ENGINE.sha(path) for key, path in assets.items()} != bundle['asset_sha256']:
        raise RuntimeError('Simulator assets changed')
    ENGINE.install_software_egl_context()
    ENGINE.install_training_vision_positions()
    roles = {role: package / 'heads' / name for role, name in bundle['candidates']['c01_triple'].items()}
    clean = roles['default']
    config = ENGINE.load_image_compatible_config(clean)
    config.pretrained_path = str(clean)
    model = ENGINE.load_image_compatible_policy(config, clean)
    for role, path in roles.items():
        if role != 'default':
            ENGINE.validate_adapter_pair(clean, path)
            model.load_adapter(str(path), adapter_name=role, is_trainable=False)
    if {role: ENGINE.verify_loaded_adapter(model, path, role) for role, path in roles.items()} != formal['loaded']:
        raise RuntimeError('Adapter load differs from screening')
    model.eval()
    return suite, model, roles


def publish(report):
    ENGINE.write_json(REPORT, report)
    lines = ['# 空夹复位人工复核视频', '', '录像为相同配置的闭环复跑。画面显示仿真中的两个实时视角，字幕注明模型输入的故障设置。', '']
    for key, label in LABELS.items():
        lines.extend((f'## {label}', ''))
        videos = report['videos'][key]
        lines.extend(f"- [{item['case']} · {item['scene']} · {item['steps']} 步]({item['file']})" for item in videos)
        if not videos:
            lines.append('待录制。')
        lines.append('')
    temp = ROOT / 'videos.md.tmp'
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(ROOT / 'videos.md')


def main():
    formal = json.loads((SOURCE / 'diagnosis.json').read_text())
    source_rows = formal['results']
    if formal['status'] != 'complete' or len({row['case']['case_id'] for row in source_rows}) != 60:
        raise RuntimeError('Recording requires a completed 60-case screen')
    expected = {row['case']['case_id']: category(row['case'], row['success'], row['diagnostic']['empty_grasp_recovery'])
                for row in source_rows}
    report = {'status': 'running', 'scores': formal['scores'], 'screen_report_sha256': ENGINE.sha(SOURCE / 'diagnosis.json'),
              'minimum_per_type': MINIMUM, 'videos': {key: [] for key in LABELS}, 'attempts': []}
    for name in LABELS:
        (ROOT / name).mkdir()
    publish(report)
    try:
        suite, model, roles = load_frozen(formal)
        remaining = list(source_rows)
        while remaining:
            unmet = {key for key, files in report['videos'].items() if len(files) < MINIMUM}
            if not unmet:
                break
            # Take the rarest missing outcome first, while allowing for replay drift.
            priority = sorted(unmet, key=lambda key: (list(expected.values()).count(key), key))
            selected = next((row for key in priority for row in remaining if expected[row['case']['case_id']] == key),
                            remaining[0])
            remaining.remove(selected)
            case = selected['case']
            case_id = case['case_id']
            report['active'] = case_id
            publish(report)
            temporary = ROOT / 'recording.partial.mp4'
            result = record(selected, suite, model, roles, temporary)
            events = result['diagnostic']['empty_grasp_recovery']
            actual = category(case, result['success'], events)
            row = {'case': case_id, 'scene': case['condition'], 'fault': case['fault_type'],
                   'screen_category': expected[case_id], 'replay_category': actual,
                   'success': result['success'], 'steps': result['control_steps'], 'recovery_events': events}
            report['attempts'].append(row)
            if actual in unmet:
                destination = ROOT / actual / f"case_{case_id}_{case['condition']}.mp4"
                temporary.replace(destination)
                report['videos'][actual].append({**row, 'file': destination.relative_to(ROOT).as_posix(),
                                                 'frames': row['steps'] + 1, 'sha256': ENGINE.sha(destination)})
            else:
                temporary.unlink()
            publish(report)
        missing = {key: MINIMUM - len(files) for key, files in report['videos'].items() if len(files) < MINIMUM}
        report.update(status='insufficient' if missing else 'complete', missing=missing, active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        publish(report)


if __name__ == '__main__':
    main()
