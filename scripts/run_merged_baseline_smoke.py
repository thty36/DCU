"""Reuse the verified dual-adapter baseline for one recorded clean episode.

Linux/DCU only. Activate the existing account environment first. No training,
package installation or changes to the course checkpoint pointers are made.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import traceback


EXPECTED_ADAPTERS = {
    'clean': 'e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227',
    'fault': 'ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e',
}
EXPECTED_EVALUATOR = '744adf9313151cdd7be8ae24dce0002adf3dce64eec4ad5b58fd962805274624'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', required=True, type=Path)
    parser.add_argument('--run-name', default=None)
    args = parser.parse_args()
    home = args.home.resolve()
    if os.name != 'posix' or not home.is_relative_to(Path('/public/home')):
        raise ValueError('Use the actual Linux /public/home account directory')
    workspace = home / 'dcu_workspace'
    if not workspace.resolve().is_relative_to(home) or not workspace.is_dir():
        raise ValueError('Existing persistent workspace is required')
    if not Path(sys.prefix).resolve().is_relative_to(home):
        raise ValueError('Activate this account environment before running')
    name = args.run_name or ('merged_baseline_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    if not name.startswith('merged_baseline_') or not name.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Run name must be a simple merged_baseline_ name')
    run = workspace / 'runs' / name
    import fcntl
    with (workspace / '.dcu_model_task.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for p in Path('/proc').iterdir():
            if not p.name.isdigit() or int(p.name) == os.getpid():
                continue
            try:
                parts = (p / 'cmdline').read_bytes().split(b'\0')
            except OSError:
                continue
            names = [Path(x.decode(errors='replace')).name for x in parts]
            matches = [n for n in names if len(n) < 160 and not any(c.isspace() for c in n)
                       and any(t in n for t in ('eval_libero', 'audit_adapters', 'train_dcu',
                                               'train_fault', 'lerobot-train', 'lerobot-eval',
                                               'lerobot_train', 'lerobot_eval'))]
            if matches:
                raise RuntimeError(f'Another model task is present: PID {p.name}, {matches}')
        run.mkdir(parents=True, exist_ok=False)
        state = {'status': 'running', 'phase': 'checking_runtime', 'pid': os.getpid(),
                 'run': str(run), 'started_at': datetime.now(timezone.utc).isoformat(),
                 'scope': 'one_clean_episode_reusing_previous_baseline_not_full60',
                 'course_outputs_modified': False, 'training_performed': False,
                 'driver_sha256': sha(Path(__file__))}

        def save():
            state['updated_at'] = datetime.now(timezone.utc).isoformat()
            temporary = run / 'state.json.tmp'
            temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
            temporary.replace(run / 'state.json')

        save()
        try:
            evaluator = workspace / 'scripts/eval_libero_image_fresh_20261024.py'
            if sha(evaluator) != EXPECTED_EVALUATOR:
                raise RuntimeError('Evaluator changed; review it before using the previous protocol')
            for label, expected in EXPECTED_ADAPTERS.items():
                directory = workspace / 'payload' / label
                if sha(directory / 'adapter_model.safetensors') != expected:
                    raise RuntimeError('Original adapter changed: ' + label)
                for filename in ('config.json', 'adapter_config.json',
                                 'policy_preprocessor.json', 'policy_postprocessor.json'):
                    if not (directory / filename).is_file():
                        raise RuntimeError('Missing checkpoint contract: ' + filename)
            import torch
            if not torch.cuda.is_available() or not torch.version.hip:
                raise RuntimeError('An allocated DCU is required')
            free, total = torch.cuda.mem_get_info()
            if free < 8 * 1024 ** 3:
                raise RuntimeError('Insufficient free device memory; preserve other work')
            state['device'] = {'name': torch.cuda.get_device_name(0), 'hip': torch.version.hip,
                               'torch': torch.__version__, 'free_bytes': free, 'total_bytes': total}
            state['phase'] = 'evaluating_clean_0'
            command = [sys.executable, '-u', str(evaluator),
                       '--policy.path', str(workspace / 'payload/clean'),
                       '--fault-adapter-path', str(workspace / 'payload/fault'),
                       '--num-inference-steps', '10', '--n-action-steps', '10',
                       '--fault-num-inference-steps', '1', '--fault-n-action-steps', '10',
                       '--fault-input-mode', 'zero', '--empty-grasp-recovery',
                       '--scenario', 'clean', '--episodes', '1', '--max-steps', '500', '--seed', '42',
                       '--out', str(run / 'result.json'), '--record-dir', str(run / 'videos')]
            state['command'] = command
            save()
            with (run / 'evaluation.log').open('x') as log:
                child = subprocess.Popen(command, cwd=workspace, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=(lock.fileno(),),
                                         env={**os.environ, 'HF_HUB_OFFLINE': '1',
                                              'TRANSFORMERS_OFFLINE': '1',
                                              'DCU_DATASET_ROOT': str(workspace / 'data/libero')})
                state['evaluation_pid'] = child.pid
                save()
                returncode = child.wait()
            if returncode:
                raise RuntimeError(f'Evaluation exited {returncode}; inspect evaluation.log')
            result = json.loads((run / 'result.json').read_text())
            if result.get('complete') is not True or len(result['per_episode'].get('clean', [])) != 1:
                raise RuntimeError('Expected exactly one completed clean episode')
            load = result['metadata']['adapter_selection']['load_audit']
            for label, expected in EXPECTED_ADAPTERS.items():
                if load[label + '_sha256'] != expected:
                    raise RuntimeError('Loaded weight provenance mismatch: ' + label)
                if sha(workspace / 'payload' / label / 'adapter_model.safetensors') != expected:
                    raise RuntimeError('Source weight changed: ' + label)
            video = run / 'videos/clean_00.mp4'
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=codec_name,width,height,nb_frames,duration',
                                    '-of', 'json', str(video)], check=True, capture_output=True, text=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'null', '-'],
                           check=True, capture_output=True)
            success = result['per_episode']['clean'][0]
            encoded = base64.b64encode(video.read_bytes()).decode('ascii')
            html = '<video controls width="640"><source type="video/mp4" src="data:video/mp4;base64,' + encoded + '"></video>'
            notebook = {
                'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'}},
                'cells': [
                    {'id': 'scope', 'cell_type': 'markdown', 'metadata': {}, 'source': [
                        '# 复用之前模型：本次实测录像\n',
                        '复用已有正常/故障双适配器及其兼容和预处理代码；没有重新训练。\n',
                        f'正常视觉初始状态0，seed42，上限500步；本次成功：**{success}**。\n',
                        '这是一次接续验证，不是20局成功率或完整60局分数。课程100步模型和录像保留。\n',
                        f'原始结果：`{run / "result.json"}`\n']},
                    {'id': 'playback', 'cell_type': 'code', 'metadata': {}, 'execution_count': 1,
                     'source': ['from IPython.display import Video, display\n',
                                f'display(Video({str(video)!r}, embed=True, width=640))\n'],
                     'outputs': [{'output_type': 'display_data', 'metadata': {},
                                  'data': {'text/html': html, 'text/plain': 'Recorded baseline rollout'}}]},
                ],
            }
            with (run / 'results_view.ipynb').open('x', encoding='utf-8') as stream:
                json.dump(notebook, stream, ensure_ascii=False, indent=2)
            state.update(status='completed', phase='completed', clean_success=success,
                         completed_episodes=1, full60_score=None,
                         report_sha256=sha(run / 'result.json'), video_bytes=video.stat().st_size,
                         video_sha256=sha(video), video_probe=json.loads(probe.stdout),
                         video_decode_passed=True, notebook=str(run / 'results_view.ipynb'))
        except BaseException as error:
            state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            save()
        print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
