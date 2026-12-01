"""Publish observed local/remote snapshots to the user-authorized Agent board."""
from datetime import datetime
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BOARD=Path(r'D:\agent对话\DCU')
REMOTE=ROOT/'outputs/dcu_remote_validation_20261024'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def observed(path):
    if not path.exists():return None
    data=read(path)
    return {'report':str(path),'complete':data['complete'],
        'counts_observed':{k:{'successes':sum(v),'completed':len(v)} for k,v in data['per_episode'].items()},
        'score':data['score'] if data['complete'] else None}


def main():
    now=datetime.now().astimezone().isoformat(timespec='seconds')
    state_path=BOARD/'state.json'
    state=read(state_path)
    assert state['execution_owner']=='gpt','Inspect a changed owner before publishing'
    old=read(REMOTE/'validated_full60.json')
    verified_audit=read(REMOTE/'validated_training_and_initial_arrays.json')
    browser=read(REMOTE/'browser_session.json')
    queues=[ROOT/'outputs/wrist_prefix_optimization_20261024/experiment.json',
            ROOT/'outputs/normal_and_wrist_controls_20261024/experiment.json',
            ROOT/'outputs/camera_feedback_controls_20261024/experiment.json']
    local=[]
    for path in queues:
        if not path.exists():continue
        data=read(path)
        active=next((s for s in reversed(data['stages']) if s['status']=='running'),None)
        local.append({'queue':str(path),'status':data['status'],
            'active_stage':active['name'] if active else None,
            'launcher_pid':active.get('launcher_pid') if active else None})
    snapshots=list(REMOTE.glob('progress_*/fresh60_queue_20261024.json'))
    snapshot=max(snapshots,key=lambda p:p.stat().st_mtime)
    queue=read(snapshot)
    remote_result=observed(snapshot.parent/'fresh60_zero_ns1_20261024__result.json')
    new_full60=observed(ROOT/'outputs/wrist_prefix_optimization_20261024/trained_camera_specific_full60.json')
    baseline=observed(ROOT/'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json')
    state.update(updated_at=now,updated_by='gpt',
        notes='GPT执行中。受控本机完整60为15/16/10、69.0分；腕部视觉前缀600步完成且旧234张量未变。真实DCU训练损失对齐后的加载/前向/BF16反向/临时更新全部通过，未正式续训。远程每回合新建环境的完整60正在执行；历史旧共享环境完整60为17/12/5、59.5分。正常20/20未达到，每台机器只运行一个VLM，禁止重复启动；Docker保持关闭。',
        active_local_job={'snapshot_time':now,'workspace':str(ROOT),'queues':local,
            'controlled_baseline':baseline,'trained_candidate_full60':new_full60,
            'environment_lifecycle':'fresh_native_per_episode'},
        active_remote_job={'workspace':'/public/home/thty36/dcu_validation_20261023',
            'queue':'fresh60_queue_20261024.json','queue_pid':21203,'model_pid':queue.get('pid'),
            'status_snapshot':queue['status'],'result':'fresh60_zero_ns1_20261024/result.json',
            'snapshot_time':now,'downloaded_queue':str(snapshot),'observed_result':remote_result,
            'is_live_monitor':False,'channel_status':'CDP navigation to Contents API works',
            'own_kernel_id':'cba0cc8c-a661-44d7-8890-739b8e5ac84f',
            'own_tab_id':browser['target_id'],
            'environment_lifecycle':'fresh_native_per_episode'},
        remote_training_audit={'status':verified_audit['status'],'formal_training_performed':False,
            'report':str(REMOTE/'validated_training_and_initial_arrays.json')},
        remote_evaluation_verified={'counts':old['counts'],'score':old['score'],
            'report':str(REMOTE/'validated_full60.json'),'environment_lifecycle':old['environment_lifecycle']})
    if queue['status']=='completed':
        state['notes']='GPT的已排队验证作业进度见下方快照。DCU新完整60已退出，取回原始报告后严格核验；是否已通过核验以validated_fresh_full60.json为准。正常20/20是否达到只看实际结果。Docker保持关闭。'
    fresh_validated=REMOTE/'validated_fresh_full60.json'
    if fresh_validated.exists():
        validated=read(fresh_validated)
        state['remote_fresh_evaluation_verified']={'counts':validated['counts'],'score':validated['score'],
            'report':str(fresh_validated),'environment_lifecycle':validated['environment_lifecycle']}
    state['current_remote_account_role']='validation_account_not_competition_account'
    state['current_user_priority']='先整理工作；后续把可运行基线迁移到真正比赛账号，并分析为什么正常100%和故障优化尚未达标'
    state['competition_transfer']={'status':'prepared_and_verified_not_uploaded',
        'competition_account_entry':None,'directory':str(ROOT/'handoff/COMPETITION_TRANSFER_20261024'),
        'manifest':str(ROOT/'handoff/COMPETITION_TRANSFER_20261024/transfer_manifest.json'),
        'normal100_qualified':False,'current_validation_account_is_not_competition':True}
    state['notes']='最新用户要求先整理，后续迁移真正比赛账号。当前DCU只属非比赛账号验证；基线迁移集已准备校验，尚未上传比赛账号。受控基线15/16/10、69.0分；新600步15/13/9、63.0分不晋级，腕NS1另测9/20。正常100%未达。既有队列和结果收集仍继续，每台机器一个VLM，Docker关闭。以各队列实际状态为准。'
    temp=state_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(state_path)
    note=BOARD/'07_交接/20261024_恢复执行/当前执行.md'
    note.write_text(f'''# 当前执行快照（{now}）

GPT执行主控，T011的现有轮次和其他Agent发言保留。本机Docker保持关闭，每台机器仅一个VLM，等待中的队列不加载模型。不要改运行中SHA锁定源码。

用户最新要求先整理工作，后续迁移真正比赛账号；当前DCU是非比赛账号验证环境。迁移集 `D:\\project\\DCU\\handoff\\COMPETITION_TRANSFER_20261024` 约627MB已校验，尚未上传比赛账号，未达正常100%。先读 `WORK_SUMMARY_AND_NEXT_20261024.md` 和 `TRANSFER_TO_COMPETITION_20261024.md`。

本机受控基线：正常15/20、主16/20、腕10/20，完整69.0分。新腕部600步视觉前缀完成，原234张量及预处理文件未变。腕部NS10同设置旧7/20、新9/20，仍低于旧NS1的10/20，因此不晋级。

本机队列：
```json
{json.dumps(local,ensure_ascii=False,indent=2)}
```

新头完整60当前快照：`{json.dumps(new_full60,ensure_ascii=False)}`。正常20/20未达到。后续队列测新头腕NS1完整20，再测正常更短执行间隔/更多积分步/四次平均；正常前缀出现首次失败即可否定20/20，不能以此报告成功率。

DCU历史旧共享环境完整60严格验证：正常17/20、主12/20、腕5/20，59.5分，与新的环境生命周期不可直接晋级比较。证据 `outputs/dcu_remote_validation_20261024/validated_full60.json`。

真实DCU训练语义审计已通过：clean74/fault234严格加载误差0，14次前向有限，全部张量BF16梯度有限，临时AdamW更新成功；原权重未变，未正式长程续训。验证 `outputs/dcu_remote_validation_20261024/validated_training_and_initial_arrays.json`。

远程新完整60：队列PID21203，模型PID{queue.get('pid')}，状态 `{queue['status']}`，原clean80+fault1500、cleanNS10/faultNS1、NAS10、zero、L0、每回合新建原生环境。快照 `{json.dumps(remote_result,ensure_ascii=False)}`，未完成无总分。报告相对远程根目录 `fresh60_zero_ns1_20261024/result.json`，队列 `fresh60_queue_20261024.json`。所有作业独立于临时kernel会话运行，禁止重复启动。

浏览器后台fetch积压时，用 `tmp/fetch_dcu_navigation_20261024.ps1` 在自有页签直接导航Contents API读取；不操作用户原始页签。真实DCU共享采样器3→5→7，fresh3→3→3全部采集数组逐位一致。跨平台固定模型位置完全相同，图像仍有小幅差异，不能承诺推理/成功率逐位一致。

详细持续记录：`D:\\project\\DCU\\handoff\\DCU_PROGRESS_20261024.md`。其他Agent仍可CPU审查T011 R2；未看到新R2回覆，继续独立执行。
''',encoding='utf-8')
    (ROOT/'handoff/LIVE_PROGRESS_20261024.md').write_text(note.read_text(encoding='utf-8'),encoding='utf-8')
    print(json.dumps({'published_at':now,'local_queues':local,'remote_status':queue['status']},ensure_ascii=False))


if __name__=='__main__':main()
