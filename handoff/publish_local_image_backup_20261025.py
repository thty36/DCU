"""Update the explicitly authorized local agent coordination files."""
from datetime import datetime
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
AGENTS=Path(r'D:\agent对话\DCU')
DEST=AGENTS/'07_交接/20261025_本地镜像备份'


def main():
    p=AGENTS/'state.json';state=json.loads(p.read_text(encoding='utf-8-sig'))
    assert state.get('execution_owner')=='gpt','Preserve another execution owner'
    latest=json.loads((ROOT/'outputs/dcu_wrist_train_20261024/latest_snapshot.json').read_text())
    image=json.loads((ROOT/'backups/local_image_20261024/image_backup_state.json').read_text())
    job=latest['state']
    DEST.mkdir(parents=True,exist_ok=True)
    for source in (ROOT/'handoff/LOCAL_IMAGE_BACKUP_20261025.md',ROOT/'handoff/COURSE_CONFIG_REVIEW_20261024.md',
                   ROOT/'backups/local_image_20261024/image_backup_state.json',
                   ROOT/'outputs/dcu_wrist_train_20261024/latest_snapshot.json'):
        shutil.copy2(source,DEST/source.name)
    for name in ('backup_summary.json','SHA256SUMS.txt','README.md'):
        source=ROOT/'backups/local_image_20261024'/name
        if source.exists():shutil.copy2(source,DEST/name)
    previous=state.get('active_remote_job')
    if previous and previous.get('workspace')!=job['run']:
        history=state.setdefault('previous_remote_jobs',[])
        if not any(r.get('workspace')==previous.get('workspace') for r in history):history.append(previous)
    state.update(updated_at=datetime.now().astimezone().isoformat(),updated_by='gpt',
                 current_user_priority='先把服务器项目和300步检查点保存到本机新Docker镜像及可搬运归档',
                 latest_work_organization=str(DEST/'LOCAL_IMAGE_BACKUP_20261025.md'))
    state['active_remote_job']={'status':job['status'],'phase':job['phase'],'workspace':job['run'],
       'controller_pid':job['pid'],'training_steps_completed':job['training']['completed_steps'],
       'checkpoints':job['checkpoints'],'evaluation_progress':latest.get('evaluation_progress'),
       'snapshot_time':latest['downloaded_at'],'is_live_monitor':False,
       'state_file':'/public/home/xdzs2026_b0154/dcu_workspace/fault_continuation_20261024_state.json'}
    state['local_image_backup']=image
    state['notes']='300步DCU续训已完成，最终候选60局评测仍进行；新候选未晋级。用户最新优先本地镜像备份，进度见local_image_backup。禁止重复启动远程VLM；Docker本机仅用于镜像构建/验证。原镜像保留，D盘原数据盘仍在。'
    tmp=p.with_suffix('.json.image-backup.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
    print(json.dumps({'published':str(DEST),'image_status':image['status'],'image_phase':image['phase']}))


if __name__=='__main__':main()
