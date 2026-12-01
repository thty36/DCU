"""Publish a separately authorized local old-model job without changing diagnostics.

The hourly agent adopts this sidecar to upload/evaluate, even when the global
round is a server diagnosis. This watcher does not start another training job.
"""
from datetime import datetime,timezone,timedelta
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(r'D:\project\DCU')
DISCUSSION=Path(r'D:\agent对话\DCU')

def now():return datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    tmp=p.with_name(p.name+'.independent_old.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),'utf-8');tmp.replace(p)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    job_dir=args.job.resolve();assert job_dir.is_relative_to((ROOT/'outputs/hourly_dual_20261026').resolve())
    job=json.loads((job_dir/'request_snapshot.json').read_text('utf-8'))
    sidecar=DISCUSSION/'老模型续训任务.json';state_file=Path(job['training_state']);report=Path(job['report_dir'])
    last=None;deadline=time.monotonic()+7200
    try:
        while time.monotonic()<deadline:
            current=json.loads(sidecar.read_text('utf-8'))
            if current['job_id']!=job['job_id']:return
            state=json.loads(state_file.read_text('utf-8'))if state_file.exists()else{}
            phase=state.get('phase','starting');updates=state.get('updates_completed',0)
            current.update(local_training_status=state.get('status','starting'),local_training_phase=phase,
                updates_completed=updates,completed_step=state.get('completed_step',1900),
                training_pid=state.get('pid',current.get('training_pid')),last_checked_at=now(),
                latest_training_metrics=state.get('latest'),resume_audit=state.get('resume_audit'))
            if state.get('status')=='running':current['status']='local_training_running'
            elif state.get('status')=='failed':
                current.update(status='local_training_failed',error=state.get('error'),next_action='Inspect preserved local failure before attempting a new output directory.')
            elif state.get('status')=='completed':
                assert updates==200 and state['completed_step']==2100
                checkpoint=Path(state['candidate']).parent;assert checkpoint.is_relative_to(job_dir)
                manifest=json.loads((checkpoint/'manifest.json').read_text('utf-8'))
                for name,info in manifest.items():
                    p=(checkpoint/name).resolve();assert p.is_relative_to(checkpoint.resolve())
                    assert p.stat().st_size==info['bytes']and sha(p)==info['sha256'],name
                source=Path(job['source_checkpoint'])/'pretrained_model'
                assert sha(source/'adapter_model.safetensors')==job['source_adapter_sha256']
                assert sha(ROOT/'automation/dcu_hourly/sources/old_clean/adapter_model.safetensors')=='e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227'
                model=checkpoint/'pretrained_model/adapter_model.safetensors';model_sha=sha(model)
                assert model_sha!=job['source_adapter_sha256']
                archive=Path(state['bundle']['path']);assert sha(archive)==state['bundle']['sha256']
                with zipfile.ZipFile(archive)as z:assert z.testzip()is None
                completion={'status':'local_training_completed','finished_at':state['finished_at'],
                    'source_step':1900,'candidate_step':2100,'updates':200,'training_location':state['training_location'],
                    'source_checkpoint':str(source.parent),'candidate':str(model.parent),
                    'source_adapter_sha256':job['source_adapter_sha256'],'candidate_adapter_sha256':model_sha,
                    'resume_audit':state['resume_audit'],'latest':state['latest'],'bundle':state['bundle'],
                    'checkpoint_files_verified':len(manifest),'bundle_crc_verified':True,
                    'source_and_normal_head_unchanged':True,'server_validation_status':current.get('validation_status','not_started')}
                write(job_dir/'local_completion.json',completion);write(report/'本机训练完成.json',completion)
                (report/'本机训练完成.md').write_text(
                    f'本机老模型已从1900训练至2100步，新增200个优化器更新。\n\n'
                    f'设备：{state["device"]}。完整优化器、CPU/PCG64/CUDA随机状态恢复已核验。\n\n'
                    f'完整检查点：{model.parent}\n\n权重SHA256：{model_sha}\n\n'
                    '来源与稳定正常头未改。逐文件SHA与归档CRC均通过。\n\n'
                    '服务器配对验证为独立阶段；本机训练完成不能当作任务成功率已改善。后续定时任务将接管上传和source1900/candidate2100验证。\n',encoding='utf-8')
                current.update(candidate_step=2100,candidate=str(model.parent),candidate_adapter_sha256=model_sha,
                    bundle=state['bundle'],local_completion=str(job_dir/'local_completion.json'),
                    local_training_completed_at=state['finished_at'],training_pid=None,
                    next_action='Upload verified2100 bundle; compare source1900/candidate2100 on server using the same scenarios and initial states, then archive.')
                if current.get('validation_status')not in ('running','completed'):
                    current['status']='awaiting_server_upload'
            if (phase,updates,state.get('status'))!=last:
                write(sidecar,current);write(report/'进度.json',current)
                print(json.dumps({'at':now(),'phase':phase,'updates':updates,'status':current['status']}),flush=True)
                last=(phase,updates,state.get('status'))
            if state.get('status')in ('completed','failed'):return
            time.sleep(5)
        raise TimeoutError('Independent local job exceeded two-hour observation window; no process terminated')
    except Exception as error:
        write(job_dir/'monitor_error.json',{'at':now(),'error':repr(error),'model_process_terminated':False})
        raise

if __name__=='__main__':main()
