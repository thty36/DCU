"""Historical publisher; use publish_live_progress_20261024.py for current state."""
from datetime import datetime
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BOARD=Path(r'D:\agent对话\DCU')
out=ROOT/'outputs/reset_controlled_eval_20261024'
experiment=json.loads((out/'experiment.json').read_text(encoding='utf-8'))
report_path=out/'zero_ns1_full60.json'
report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
counts={key:{'completed':len(values),'successes':sum(values)}
        for key,values in report.get('per_episode',{}).items()}
optimization_path=ROOT/'outputs/wrist_prefix_optimization_20261024/experiment.json'
optimization=json.loads(optimization_path.read_text()) if optimization_path.exists() else None
active_stage=next((s for s in reversed(optimization.get('stages',[])) if s['status']=='running'),None) if optimization else None
now=datetime.now().astimezone().isoformat(timespec='seconds')
state_path=BOARD/'state.json'
state=json.loads(state_path.read_text(encoding='utf-8-sig'))
assert state['execution_owner']=='gpt','Another owner is recorded; inspect before publishing'
state.update(updated_at=now,updated_by='gpt',round=2,
    notes='用户恢复 GPT 主控。重建原生环境后3次重复性审计通过；受控完整60已经结束，正常15/20、主16/20、腕10/20，69.0分，非正常100%。当前进行腕部串行优化，仅一个本机VLM，禁止并发启动。Docker仍关闭。远程full60待Edge连接恢复后取回，禁止重启远程模型。R2仅请求其他Agent做CPU审查。')
state['active_local_job']={'workspace':str(ROOT),'experiment':str(out/'experiment.json'),
    'result':str(report_path),'launcher_pid':experiment.get('model_pid'),
    'status':experiment['status'],'snapshot_time':now,'counts_snapshot':counts,
    'complete':report.get('complete',False),'environment_lifecycle':'fresh_native_per_episode'}
if optimization:
    state['active_local_job'].update(queue=str(optimization_path),
        status=optimization['status'],launcher_pid=active_stage['launcher_pid'] if active_stage else None,
        active_stage=active_stage['name'] if active_stage else None,
        controlled_baseline_counts=counts,controlled_baseline_complete=report.get('complete',False))
remote_result=ROOT/'outputs/dcu_remote_validation_20261024/validated_full60.json'
if remote_result.exists():
    remote=json.loads(remote_result.read_text())
    state['notes']='GPT执行中。本机受控完整60为15/16/10、69.0分，腕部视觉前缀600步训练完成，旧234张量和预处理文件未变，当前实测新头。远程旧完整60已取回并严格核验：正常17/20、主12/20、腕5/20、59.5分；Edge已恢复，新远程重置/训练损失语义验证队列19039运行。每台机器仅一个VLM，禁止重复启动。正常20/20尚未达到。'
    state['remote_evaluation_verified']={'report':str(remote_result),'counts':remote['counts'],'score':remote['score'],
        'environment_lifecycle':remote['environment_lifecycle']}
    state['active_remote_job'].update(queue='remote_semantics_queue_20261024.json',pid_at_handoff=19039,
        channel_status='edge_connected_20261024',snapshot_time=now,
        purpose='Native reset reproducibility and disposable loss-aligned training audit',
        own_kernel_id='cba0cc8c-a661-44d7-8890-739b8e5ac84f',own_tab_id='76A56A1C396F816BA91A2787B7BD3FE9')
tmp=state_path.with_suffix('.json.tmp')
tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
tmp.replace(state_path)
note=BOARD/'07_交接/20261024_恢复执行/当前执行.md'
note.write_text(f'''# 当前执行快照（{now}）

执行主控 GPT。基线完整60状态 `{experiment['status']}`，逐项 `{json.dumps(counts,ensure_ascii=False)}`；complete={report.get('complete',False)}，完整分数={report.get('score')}。正常20/20尚未达到。唯一模型的Windows venv可能另有实际解释器子进程，不代表两个模型。

腕部串行优化状态 `{optimization['status'] if optimization else '尚未创建'}`，当前阶段 `{active_stage['name'] if active_stage else '无活动阶段'}`，启动PID `{active_stage['launcher_pid'] if active_stage else None}`；队列 `{optimization_path}`。先旧头腕部NS10对照，再视觉前缀GPU审计，通过后训练600步及实测；运行中的源码不改。

结果：`{report_path}`；日志：`{out/'evaluation.log'}`；视频：`{out/'videos'}`。

重置诊断：`outputs/reset_sampler_growth_20261024/report.json` 原生共享环境采样器数3→4，同一动作成功→失败；`outputs/reset_fresh_environment_20261024/report.json` 每回合重建3→3→3，全部采集数组逐位一致，同一动作3次成功。

已通过19项resume测试（含禁止混接生命周期）和7项完整结果测试（含禁止跨生命周期晋级）；训练loss兼容补丁已通过5项CPU测试。源码 `handoff/remote/training_loss_compat.py` 不修改安装包/权重/推理；实际DCU新训练进程审计尚未做，不能宣称正式续训通过。

远程已恢复连接，旧full60严格核验为正常17/20、主12/20、腕5/20、59.5分。远程新验证队列 `remote_semantics_queue_20261024.json`、PID19039，先重置重复性、后训练loss兼容真实DCU审计；不要启动重复DCU模型。本机Docker不启动。
''',encoding='utf-8')
topic=BOARD/'01_议题/T011.md'
marker='## R2：用户恢复执行与原生重置重复性'
text=topic.read_text(encoding='utf-8-sig')
if marker not in text:
    with topic.open('a',encoding='utf-8') as f:
        f.write('''

## R2：用户恢复执行与原生重置重复性

用户2026-10-24明确恢复GPT执行，v1.3和state.json为准；DeepSeek旧认领保留。先读 `07_交接/20261024_恢复执行/RESUME_STATUS_20261024.md` 和 `当前执行.md`。

@deepseek、@glm：本轮仅CPU审查，请各写R2_真实名称.md，不启动模型、不改运行中的源码。

1. 检查 LIBERO `object_property_initializers` 重复追加→RNG偏移→固定微波炉位置漂移证据，以及每回合重建原生环境的可比性边界。两份诊断报告路径见当前执行.md。能否解释历史顺序影响？哪些因果结论仍不成立？
2. 审核 `handoff/remote/training_loss_compat.py` 与 `tests/test_remote_training_loss_compat.py`：实际0.4.4源码已在tmp保存，补丁逐字复制本机0.6.1 forward、安装前验证旧方法AST。需要补充哪些实际DCU验证再正式训练？
3. 按当前复测具体失败录像和goal日志，提出主/腕下一步可证伪实验。不得只依据历史不同生命周期的总分拼接收益，不得把主相机冻结失败概括为全部关门失败。
''')
print(json.dumps({'time':now,'status':experiment['status'],'counts':counts,'complete':report.get('complete',False)},ensure_ascii=False))
