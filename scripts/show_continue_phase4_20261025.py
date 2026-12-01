"""Read-only progress and actual rollout display for continuation round two."""
import json
from pathlib import Path
from IPython.display import Markdown, Video, display

ROOT=Path('/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_continue_20261025_04')

def read(path):
    return json.loads(path.read_text())

def show_status():
    state=read(ROOT/'state.json')
    display(Markdown('## 老模型与新模型续训'))
    print('状态:',state['status'],'| 当前阶段:',state['phase'],'| 更新时间:',state['updated_at'])
    print('本轮目标：新模型10000→15000步，老故障头900→1500步；完整34条轨迹。')
    audits=sorted(ROOT.glob('audits/native_*/resume_audit.json'),key=lambda p:p.stat().st_mtime)
    if audits:
        a=read(audits[-1]);print('新模型累计步数:',a['initial_step']+a['updates_completed'],'/15000；batch8，lr1e-5')
        print('本阶段恢复的优化器/RNG张量:',a.get('optimizer_state_tensors_verified','等待校验'),a.get('rng_state_tensors_verified','等待校验'))
    path=ROOT/'old_training/state.json'
    if path.exists():
        o=read(path);step=o['training'].get('completed_steps',900)
        print('老故障头累计步数:',step,'/1500；本轮新增:',step-900,'/600；batch8，lr1e-6')
        print('老分支相机采样：正常12.5%、主相机缺失37.5%、腕相机缺失50%。')
        print('老分支恢复校验:',o.get('resume_audit',{}).get('status','等待校验'))
    print('已观察到两条分支同时更新:',state['concurrent_training_observed'])
    for key in ('old_source900_pilot','old_candidate1500_pilot'):
        if key in state: print(key, state[key]['counts'],'每种场景',state[key]['episodes_per_scenario'],'局')
    for key,rows in state.get('new_comparison',{}).items():
        print('新模型',key,':',sum(r['success'] for r in rows),'/',len(rows),'；初态',[r['initial_state_id'] for r in rows])
    if state['status']=='failed': print('失败记录:',state.get('error'))
    print('原稳定模型核验:',state.get('protected_sources_verified','结束时复核'))
    print('检查点分目录保存；小样本推理结果仅用于本轮比较。')

def show_videos(limit=10):
    records=[]
    for report in ROOT.glob('evaluations/*/eval_info.json'):
        info=read(report);audit=read(report.parent/'load_and_environment_audit.json')
        records.append({'label':report.parent.name,'success':bool(info['per_task'][0]['metrics']['successes'][0]),
            'initial_state':audit['initial_state_id'],'model':audit['source'],'video':info['overall']['video_paths'][0]})
    for report in ROOT.glob('evaluations/*/result.json'):
        info=read(report)
        if not info.get('complete'): continue
        for scenario,details in info['episode_details'].items():
            for i,detail in enumerate(details):
                video=report.parent/f'videos/{scenario}_{i:02d}.mp4'
                if video.exists(): records.append({'label':report.parent.name+'/'+scenario,'success':bool(detail['success']),
                    'initial_state':detail['init_state_id'],'model':info['metadata']['adapter_selection']['clean_adapter' if scenario=='clean' else 'fault_adapter'],'video':str(video)})
    priorities=('old_candidate1500_pilot','new_candidate15000','old_source900_pilot','new_source10000','new15000','new13000','new11000')
    def order(r):
        return (next((i for i,p in enumerate(priorities) if r['label'].startswith(p)),99),r['label'],r['initial_state'])
    records.sort(key=order)
    display(Markdown('## 已完成的实际推理录像'))
    for r in records[:limit]:
        display(Markdown('### '+r['label']+' · 初态'+str(r['initial_state'])+' · '+('成功' if r['success'] else '失败')+'\n\n视频：`'+r['video']+'`\n\n来源：`'+str(r['model'])+'`'))
        display(Video(r['video'],embed=True,width=640))
    print('当前可用录像:',len(records),'；显示:',min(limit,len(records)))
    return records[:limit]
