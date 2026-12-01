"""Hourly, single-instance launcher for the user-authorized DCU training task.

Windows Task Scheduler supplies the clock. Codex runs with workspace-write and
automatic approval review; this launcher never disables the sandbox or approval
review. Training state and discussion persist as files rather than chat history.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

TASK_ROOT = Path(__file__).resolve().parent
CHINA = timezone(timedelta(hours=8))

class AlreadyRunning(Exception):
    pass

def now():
    return datetime.now(timezone.utc).astimezone(CHINA).isoformat(timespec='seconds')

def write_json(path: Path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)

@contextmanager
def exclusive_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise AlreadyRunning('Another hourly launcher owns the lock') from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

def resolve_codex(config):
    candidates = [config.get('codex_executable'), shutil.which('codex')]
    bindir = Path(os.environ.get('LOCALAPPDATA', '')) / 'OpenAI/Codex/bin'
    if bindir.exists():
        candidates += [str(p) for p in sorted(bindir.glob('*/codex.exe'), key=lambda p:p.stat().st_mtime, reverse=True)]
    for name in candidates:
        if name and Path(name).is_file() and Path(name).suffix.lower() == '.exe':
            return str(Path(name).resolve())
    raise FileNotFoundError('Codex CLI not found; reinstall/update the Codex app before retrying')

def build_command(config, run_dir):
    # --approve-for-me already selects workspace-write; this CLI rejects adding
    # the mutually exclusive --sandbox flag alongside it.
    return [resolve_codex(config), 'exec', '--approve-for-me',
        '--config', 'sandbox_workspace_write.network_access=true',
        '--cd', config['report_root'], '--add-dir', config['project_root'],
        '--skip-git-repo-check', '--ephemeral', '--json', '--color', 'never',
        '--output-last-message', str(run_dir / '执行总结.md'), '-']

def completed_turn(log):
    """Only the terminal JSON event can justify cleaning up an idle CLI."""
    if not log.exists():
        return None
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-131072))
        data=stream.read().decode('utf-8',errors='replace')
    events=[]
    for line in data.splitlines():
        try:events.append(json.loads(line))
        except ValueError:continue
    if not events or events[-1].get('type')!='turn.completed':
        return None
    final=next((e.get('item',{}).get('text')for e in reversed(events)
        if e.get('item',{}).get('type')=='agent_message'),None)
    return {'event':'turn.completed','final_message':final}

def wait_for_agent(child,prompt,log,summary,grace_seconds=30,poll_seconds=2):
    # Files, rather than PIPEs, receive output. Close stdin explicitly, then
    # distinguish unfinished work from a completed turn whose CLI will not exit.
    try:
        child.stdin.write(prompt);child.stdin.close()
    except BrokenPipeError:
        pass
    observed=None
    while True:
        try:
            child.wait(timeout=poll_seconds)
            return {'turn_completed':bool(completed_turn(log)),'cli_shutdown_cleanup':False}
        except subprocess.TimeoutExpired:
            terminal=completed_turn(log)
            if terminal is None:
                observed=None;continue
            if observed is None:
                observed=time.monotonic()
            if time.monotonic()-observed<grace_seconds:
                continue
            if not summary.exists():
                if not terminal['final_message']:
                    continue
                summary.write_text(terminal['final_message'],encoding='utf-8')
            # This is our own Popen handle, after its terminal event and grace
            # period. Never terminate a live turn or another model process.
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill();child.wait(timeout=10)
            return {'turn_completed':True,'cli_shutdown_cleanup':True,
                'shutdown_reason':'CLI remained alive after terminal turn.completed and saved summary',
                'grace_seconds':grace_seconds}

def run(config):
    report = Path(config['report_root']).resolve()
    project = Path(config['project_root']).resolve()
    if not report.is_dir() or not project.is_dir():
        raise FileNotFoundError('Both the user discussion directory and project must exist')
    control_file = report / '控制.json'
    control = json.loads(control_file.read_text(encoding='utf-8-sig'))
    if not control.get('enabled', True) or (report / '暂停自动训练.txt').exists():
        result = {'status':'paused_by_user', 'at':now(), 'training_started':False}
        write_json(report / '调度状态.json', result)
        return result
    if shutil.disk_usage(report).free < config['minimum_free_disk_gib'] * 1024**3:
        result = {'status':'needs_attention', 'at':now(), 'reason':'free_disk_below_limit', 'training_started':False}
        write_json(report / '调度状态.json', result)
        return result
    runtime = report / '调度记录'
    runtime.mkdir(exist_ok=True)
    run_id = datetime.now(CHINA).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    run_dir = runtime / run_id
    run_dir.mkdir()
    command = build_command(config, run_dir)
    source = Path(config['task_prompt']).read_text(encoding='utf-8')
    prompt = (f'本次定时执行ID：{run_id}。北京时间：{now()}。\n'
        f'本次调度日志目录：{run_dir}。本次cwd：{report}。\n'
        '执行下面用户已经授权的训练任务。不得再次创建定时任务、调用本启动器或启动其他Codex进程。\n\n' + source)
    (run_dir / '本次任务.md').write_text(prompt, encoding='utf-8')
    meta = {'status':'agent_running', 'started_at':now(), 'run_id':run_id, 'runner_pid':os.getpid(),
        'run_dir':str(run_dir), 'command':command, 'training_status':'not_yet_observed'}
    write_json(run_dir / 'run.json', meta)
    write_json(report / '调度状态.json', meta)
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    try:
        with (run_dir / '执行日志.jsonl').open('wb') as stdout, (run_dir / '执行错误.log').open('wb') as stderr:
            child = subprocess.Popen(command, cwd=report, env=env, stdin=subprocess.PIPE,
                stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            meta['agent_pid'] = child.pid
            write_json(run_dir / 'run.json', meta)
            write_json(report / '调度状态.json', meta)
            terminal=wait_for_agent(child,prompt.encode('utf-8'),run_dir/'执行日志.jsonl',run_dir/'执行总结.md')
        success=child.returncode==0 or(terminal['turn_completed']and terminal['cli_shutdown_cleanup'])
        meta.update(terminal)
        meta.update(status='agent_completed' if success else 'agent_failed',
            finished_at=now(), returncode=child.returncode,
            summary_exists=(run_dir / '执行总结.md').is_file())
        # Agent completion alone never means that training/evaluation succeeded.
        if meta['status'] == 'agent_failed' and not meta['summary_exists']:
            (run_dir / '执行总结.md').write_text(
                '定时执行器失败，不能据此认定已训练或已验证。\n'
                f'退出码：{child.returncode}。请检查本目录执行错误.log和执行日志.jsonl。\n', encoding='utf-8')
    except Exception as error:
        meta.update(status='launcher_failed', finished_at=now(), error=repr(error))
        raise
    finally:
        write_json(run_dir / 'run.json', meta)
        write_json(report / '调度状态.json', meta)
    return meta

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=TASK_ROOT / 'config.json')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if args.preflight:
        dummy = Path(config['report_root']) / '调度记录/PREFLIGHT'
        result = {'status':'preflight_passed', 'at':now(), 'command':build_command(config, dummy),
            'project_exists':Path(config['project_root']).is_dir(), 'report_exists':Path(config['report_root']).is_dir(),
            'prompt_exists':Path(config['task_prompt']).is_file(), 'training_started':False}
        assert all(result[k] for k in ['project_exists','report_exists','prompt_exists'])
        print(json.dumps(result, ensure_ascii=True)); return
    try:
        with exclusive_lock(TASK_ROOT / 'runtime/hourly.lock'):
            result = run(config)
    except AlreadyRunning:
        result = {'status':'skipped_existing_runner', 'at':now(), 'training_started':False}
    except Exception as error:
        result = {'status':'launcher_failed', 'at':now(), 'error':repr(error), 'training_started':False}
        report = Path(config['report_root'])
        if report.is_dir():
            write_json(report / '调度失败.json', result)
        print(json.dumps(result, ensure_ascii=True))
        raise
    print(json.dumps(result, ensure_ascii=True))
    if result.get('status') in ('agent_failed','launcher_failed','needs_attention'):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
