"""A repeated trigger must neither duplicate training nor hide a launch failure."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'automation/dcu_hourly/hourly_runner.py'
spec=importlib.util.spec_from_file_location('dcu_hourly',SOURCE)
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

@pytest.fixture
def config(tmp_path):
    report=tmp_path/'report';project=tmp_path/'project'
    report.mkdir();project.mkdir()
    (report/'控制.json').write_text('{"enabled":true}','utf-8')
    prompt=tmp_path/'task.md';prompt.write_text('Only the authorized training task','utf-8')
    return {'report_root':str(report),'project_root':str(project),'task_prompt':str(prompt),
        'minimum_free_disk_gib':0,'codex_executable':sys.executable}

def test_command_retains_review_and_restricts_writable_roots(config,tmp_path):
    command=runner.build_command(config,tmp_path)
    assert '--approve-for-me'in command and '--sandbox'not in command
    assert '--dangerously-bypass-approvals-and-sandbox'not in command
    assert 'danger-full-access'not in command
    assert command[command.index('--cd')+1]==config['report_root']
    assert command[command.index('--add-dir')+1]==config['project_root']

def test_second_process_cannot_acquire_launcher_lock(tmp_path):
    path=tmp_path/'lock'
    program='''import importlib.util,sys
s=importlib.util.spec_from_file_location('runner',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
try:
 with m.exclusive_lock(m.Path(sys.argv[2])):sys.exit(3)
except m.AlreadyRunning:sys.exit(0)
'''
    with runner.exclusive_lock(path):
        result=subprocess.run([sys.executable,'-c',program,str(SOURCE),str(path)],capture_output=True,timeout=20)
    assert result.returncode==0,result.stderr
    with runner.exclusive_lock(path):pass

def test_user_pause_never_invokes_codex(config,monkeypatch):
    report=Path(config['report_root']);(report/'暂停自动训练.txt').touch()
    def forbidden(*args):raise AssertionError('Codex must not start while paused')
    monkeypatch.setattr(runner,'build_command',forbidden)
    assert runner.run(config)['status']=='paused_by_user'
    assert json.loads((report/'调度状态.json').read_text('utf-8'))['training_started']is False

def test_low_disk_reports_attention_without_spawning(config,monkeypatch):
    config['minimum_free_disk_gib']=20
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    result=runner.run(config)
    assert result['status']=='needs_attention'and result['training_started']is False

def test_nonzero_agent_exit_is_never_training_success(config,monkeypatch):
    class Child:
        pid=12345;returncode=7
        def __init__(self,*args,**kwargs):pass
        def communicate(self,prompt):assert b'Only the authorized training task'in prompt
    monkeypatch.setattr(runner.subprocess,'Popen',Child)
    monkeypatch.setattr(runner,'wait_for_agent',lambda *args:{'turn_completed':False,'cli_shutdown_cleanup':False})
    result=runner.run(config)
    assert result['status']=='agent_failed'and result['returncode']==7
    assert (Path(result['run_dir'])/'执行总结.md').is_file()

def test_permission_failure_is_not_misreported_as_a_busy_lock(config,monkeypatch):
    def failure(*args,**kwargs):raise PermissionError('explicit launch failure')
    monkeypatch.setattr(runner.subprocess,'Popen',failure)
    with pytest.raises(PermissionError):runner.run(config)
    result=json.loads((Path(config['report_root'])/'调度状态.json').read_text('utf-8'))
    assert result['status']=='launcher_failed'

def test_terminal_event_is_required_before_cleanup(tmp_path):
    log=tmp_path/'events.jsonl'
    log.write_text('{"type":"turn.started"}\n','utf-8')
    assert runner.completed_turn(log)is None
    log.write_text('{"type":"turn.completed"}\n{"type":"turn.started"}\n','utf-8')
    assert runner.completed_turn(log)is None
    log.write_text('{"type":"turn.failed"}\n','utf-8')
    assert runner.completed_turn(log)is None

def test_completed_but_lingering_owned_cli_is_reaped(tmp_path):
    log=tmp_path/'events.jsonl';summary=tmp_path/'summary.md'
    program="import json,time;print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':'Saved completed report'}}),flush=True);print(json.dumps({'type':'turn.completed'}),flush=True);time.sleep(60)"
    with log.open('wb')as out:
        child=subprocess.Popen([sys.executable,'-u','-c',program],stdin=subprocess.PIPE,stdout=out,stderr=subprocess.DEVNULL)
        result=runner.wait_for_agent(child,b'prompt',log,summary,grace_seconds=.05,poll_seconds=.05)
    assert result['turn_completed']and result['cli_shutdown_cleanup']
    assert child.poll()is not None and summary.read_text('utf-8')=='Saved completed report'

def test_active_turn_is_allowed_to_finish_without_termination(tmp_path):
    log=tmp_path/'events.jsonl';summary=tmp_path/'summary.md'
    program="import time;print('{\"type\":\"turn.started\"}',flush=True);time.sleep(.3)"
    with log.open('wb')as out:
        child=subprocess.Popen([sys.executable,'-u','-c',program],stdin=subprocess.PIPE,stdout=out,stderr=subprocess.DEVNULL)
        result=runner.wait_for_agent(child,b'prompt',log,summary,grace_seconds=.01,poll_seconds=.02)
    assert child.returncode==0 and not result['cli_shutdown_cleanup']
