"""Report one existing-checkpoint comparison; never alter trained/best model pointers."""
from pathlib import Path
from datetime import datetime
import json, shutil, sys

R=Path(__file__).resolve().parent
D=Path('D:/agent对话/DCU')
REPORT=D/'轮次'/R.name
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(p)

def main(final=False):
    cfg=read(R/'validation_handoff.json');job=read(R/'job.json')
    REPORT.mkdir(parents=True,exist_ok=True)
    snapshots=sorted(R.glob('progress*_data.json'),key=lambda p:p.stat().st_mtime)
    data=read(snapshots[-1]) if snapshots else {}
    state=data.get('compare_state.json',{})
    status=state.get('status','prepared')
    now=datetime.now().astimezone().isoformat()
    metrics=None
    lines=['# 3100与3200中间检查点服务器对照\n',f'更新时间：{now}\n',
        '本轮验证已存在的3200检查点，新增优化器更新数为0。3200来自上一轮本机CUDA训练：3100之后第100次更新，学习率5e-7、microbatch1、累积8、完整34条轨迹9990帧。最新训练检查点仍是3300；本轮不覆盖原模型、不自动晋级。\n',
        '选择依据：上一轮同条件3100得75.0、3300得58.0；同一3100此前为59.5，且固定正常头出现18/20与14/20差异。存在推理波动，不能把总分差全部归因于训练。本次检查3200，辅助决定后续训练来源与策略。\n',
        '评测位置：服务器旧环境LeRobot0.4.4、vendor PEFT0.21.2；固定正常头。每组完整60局，clean/image/image2各20个相同初态0～19，seed42、最多500步。正常推理10步、故障推理1步、每次执行10步，故障相机置零，保留空抓恢复。模型作业持既有全局锁，候选后评来源。\n',
        f"来源3100：`{cfg['server_source']}`，SHA256 `{cfg['source_sha256']}`。\n",
        f"候选3200：`{cfg['candidate']}`，SHA256 `{cfg['candidate_sha256']}`。\n",
        f"当前状态：**{status}**；当前组：{state.get('active_model','尚未启动')}。\n"]
    if final:
        assert read(R/'download_verified.json')['status']=='completed'
        videos=read(R/'video_verification.json')
        assert videos['status']=='completed' and videos['full_decoded_videos']==120
        summary=read(R/'downloads/artifacts/comparison_summary.json')
        assert summary['status']=='completed' and summary['all_initial_audits_equal']
        metrics={k:summary[k] for k in ('counts','scores','score_delta','fault_only_weighted_delta','all_initial_audits_equal')}
        lines += ['\n| 检查点 | 正常 | 主相机缺失 | 腕相机缺失 | 加权分 |\n|---|---:|---:|---:|---:|']
        for k,title in [('baseline','3100'),('candidate3200','3200')]:
            c=summary['counts'][k]
            lines.append(f"| {title} | {c['clean']}/20 | {c['image']}/20 | {c['image2']}/20 | {summary['scores'][k]:.1f} |")
        lines += [f"\n本次观察总分差：{summary['score_delta']:+.1f}；仅故障分项对总分的差：{summary['fault_only_weighted_delta']:+.1f}。所有60组初始物理状态与相机审计一致。\n",
            '证据边界：每个模型每场景只有一轮20局，初态已用于既有诊断；这是一次配对观察，不是全新留出集或正式比赛成绩。固定正常头的分数变化不能归因于故障头训练，HIP推理波动仍需考虑。\n',
            '下一步：把3200的故障分项与3100/3300及逐初态得失一并复核。若回退一致，优先从保留的3100做单变量小步调整；若波动主导，先固定推理条件并重复关键初态。不得仅凭一次总分自动选择训练来源或覆盖稳定模型。\n',
            f"原始结果、120段完整解码录像及SHA清单：[本地证据]({(R/'downloads').as_posix()})。\n"]
        for src,name in [(R/'downloads/evaluations/baseline/result.json','来源3100原始结果.json'),
                         (R/'downloads/evaluations/candidate3200/result.json','候选3200原始结果.json'),
                         (R/'downloads/artifacts/comparison_summary.json','配对比较原始JSON.json'),
                         (R/'download_verified.json','下载核验.json'),(R/'video_verification.json','录像核验.json')]:
            shutil.copy2(src,REPORT/name)
        status='completed_validated'
        write(REPORT/'指标.json',metrics)
    else:
        for label,title in [('baseline','来源3100'),('candidate3200','候选3200')]:
            lines.append(f"{title}已完成回合：{json.dumps(data.get(label),ensure_ascii=False) if data.get(label) else '尚无结果'}。\n")
        lines.append('结果未齐前不写成功率改善；监控仅跟踪本轮、下载校验并生成报告，不自动启动下一模型。\n')
        if state.get('error'): lines.append('失败原因：'+str(state['error'])+'\n')
    (REPORT/'本轮报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(REPORT/'运行配置.json',cfg)
    write(REPORT/'服务器原始状态.json',data)
    job.update(status=status,last_checked_at=now,validation_state=state,
        report=str(REPORT/'本轮报告.md'),weight_updates_this_job=0)
    if final:job['metrics']=metrics
    write(R/'job.json',job)
    write(D/'老模型验证任务.json',job)
    full=read(D/'训练状态.json')
    full['status']='old_midpoint_validation_completed' if final else 'old_midpoint_validation'
    full['last_checked_at']=now
    full['old']['active_validation_job']=None if final else str(R/'job.json')
    full['old']['last_midpoint_validation']={'round':R.name,'status':status,'report':job['report'],'metrics':metrics}
    full['next_action']='复核3200故障分项与推理波动后决定训练策略；保留3100与3300。' if final else '接管正在运行的3100/3200验证，完成归档前不重复启动。'
    write(D/'训练状态.json',full)
    write(D/'最新轮次.json',{'round':R.name,'status':status,'completed':final,'report':job['report'],'updated_at':now,'new_optimizer_updates':0})
    if final:
        result={'status':'completed',**metrics,'report':job['report']}
        write(R/'final_summary.json',result)
        old_job_path=D/'老模型续训任务.json'
        old_job=read(old_job_path)
        if old_job.get('followup_validation_job')==str(R/'job.json'):
            old_job['followup_validation_status']='completed_validated'
            old_job['next_action']='3300训练与验证已归档，3200中间检查点对照也已完成；先读followup_validation_report决定下一训练来源与策略，保留原模型。'
            write(old_job_path,old_job)
        if not (R/'overview_written.json').exists():
            with (D/'训练总览.md').open('a',encoding='utf-8') as f:
                f.write(f"\n- {now} 中间检查点3100/3200服务器各60局验证完成，新增训练0；本次分数 {metrics['scores']['baseline']:.1f} → {metrics['scores']['candidate3200']:.1f}，不自动晋级。[本轮报告]({Path(job['report']).as_posix()})\n")
            write(R/'overview_written.json',{'at':now})
    print(json.dumps({'status':status,'report':job['report'],'metrics':metrics}))

if __name__=='__main__':main(Path(__file__).name=='finalize_report.py')
