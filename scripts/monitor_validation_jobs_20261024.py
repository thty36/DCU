"""Bounded CPU-only report collection for already authorized, detached jobs.

Uses the connected browser proxy only. Starts no models, changes no remote
files, exports no cookies, and closes only its own report tab after completion.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/dcu_remote_validation_20261024'
MONITOR=OUT/'monitor_v2'
SESSION=OUT/'browser_session.json'
API='http://127.0.0.1:3456'
BASE='https://zzhpc.scnet.cn:65051/jupyter-forward/0413bd6a3b7044e9bbee41c00871eac1/'
LOCAL_QUEUES=[ROOT/'outputs'/name/'experiment.json' for name in (
    'wrist_prefix_optimization_20261024','normal_and_wrist_controls_20261024','camera_feedback_controls_20261024')]


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def call(route,body=None):
    request=Request(API+route,data=None if body is None else body.encode('utf-8'),
                    headers={'Content-Type':'text/plain;charset=utf-8'})
    with urlopen(request,timeout=25) as response:
        raw=response.read()
    if not raw:raise RuntimeError('Empty proxy response, possibly a closed tab')
    return json.loads(raw)


def contents_url(name):return BASE+'api/contents/public/home/thty36/dcu_validation_20261023/'+name+'?content=1'


def own_target():
    session=read(SESSION)
    target=session['target_id']
    if target in {t['targetId'] for t in call('/targets')}:return target
    target=call('/new',contents_url('fresh60_queue_20261024.json'))['targetId']
    session.update(target_id=target,created_at=datetime.now(timezone.utc).isoformat(),
                   recovered_after_previous_own_target_absent=True)
    SESSION.write_text(json.dumps(session,indent=2),encoding='utf-8')
    return target


def download(target,name,directory):
    destination=directory/name.replace('/','__')
    if destination.exists():raise FileExistsError(destination)
    url=contents_url(name)
    call('/navigate?target='+target,url)
    expression='(()=>{try{return {url:location.href,data:JSON.parse(document.body.innerText)}}catch(e){return {error:String(e)}}})()'
    for _ in range(12):
        value=call('/eval?target='+target,expression).get('value',{})
        data=value.get('data',{})
        if value.get('url')==url and data.get('name')==name.split('/')[-1]:break
        time.sleep(.3)
    else:raise RuntimeError('Contents did not load: '+name)
    if data['format']!='text':raise RuntimeError('Expected a text report')
    destination.write_text(data['content'],encoding='utf-8')
    return destination


def run_script(path,*args):
    result=subprocess.run([sys.executable,str(ROOT/path),*map(str,args)],cwd=ROOT,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    with (MONITOR/'checks.log').open('a',encoding='utf-8') as f:f.write(result.stdout+'\n')
    if result.returncode:raise RuntimeError(f'{path} returned {result.returncode}; see checks.log')


def main():
    MONITOR.mkdir(exist_ok=False)
    state={'status':'monitoring','pid':__import__('os').getpid(),
           'started_at':datetime.now(timezone.utc).isoformat(),'model_jobs_started':0,
           'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'remote_snapshots':[],'errors':[],'maximum_duration_seconds':7200}
    start=time.monotonic()
    next_remote=0.
    remote_done=False
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=MONITOR/'state.json.tmp'
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(MONITOR/'state.json')
    save()
    while time.monotonic()-start<7200:
        if (MONITOR/'STOP').exists():
            state['status']='monitor_stopped_only_compute_jobs_unchanged'
            save()
            return
        try:
            local=[read(p) for p in LOCAL_QUEUES]
            state['local_statuses']=[d['status'] for d in local]
            if any(d['status']=='failed' for d in local):
                state['status']='local_queue_failed_remote_compute_unchanged'
                save()
                return
            if local[0]['status']=='completed' and not (ROOT/'outputs/wrist_prefix_optimization_20261024/full60_comparison.json').exists():
                run_script('scripts/compare_controlled_wrist_full60_20261024.py')
            if time.monotonic()>=next_remote and not remote_done:
                next_remote=time.monotonic()+120
                target=own_target()
                directory=OUT/('progress_'+datetime.now().strftime('%H%M%S'))
                directory.mkdir(exist_ok=False)
                queue=read(download(target,'fresh60_queue_20261024.json',directory))
                result=read(download(target,'fresh60_zero_ns1_20261024/result.json',directory))
                state['remote_snapshots'].append({'directory':str(directory),'queue_status':queue['status'],
                    'complete':result['complete'],'counts':{k:[sum(v),len(v)] for k,v in result['per_episode'].items()}})
                eligible=queue['status'] in ('completed','failed') and queue.get('returncode')==0 and result['complete'] is True
                if queue['status']=='failed' and not eligible:raise RuntimeError('Remote queue reports failure; inspect preserved snapshot')
                if eligible:
                    download(target,'fresh60_zero_ns1_20261024.log',directory)
                    if not (OUT/'validated_fresh_full60.json').exists():
                        run_script('scripts/validate_dcu_fresh_full60_20261024.py','--snapshot',directory)
                    remote_done=True
                    state['remote_controller_status']=queue['status']
                    state['remote_report_independently_verified']=True
                run_script('handoff/publish_live_progress_20261024.py')
                run_script('handoff/publish_evidence_20261024.py')
            if remote_done and all(d['status']=='completed' for d in local):
                run_script('handoff/publish_live_progress_20261024.py')
                run_script('handoff/publish_evidence_20261024.py')
                target=read(SESSION)['target_id']
                if target in {t['targetId'] for t in call('/targets')}:
                    call('/close?target='+target)
                state.update(status='all_queued_jobs_completed_and_reports_collected',own_report_tab_closed=True)
                save()
                print(json.dumps({'status':state['status']}),flush=True)
                return
        except Exception as error:
            state['errors'].append({'time':datetime.now(timezone.utc).isoformat(),'error':repr(error)})
            # A transient browser read failure never restarts compute jobs.
            if len(state['errors'])>=12:
                state['status']='monitor_error_limit_compute_jobs_unchanged'
                save()
                return
        save()
        time.sleep(20)
    state['status']='monitor_duration_limit_compute_jobs_unchanged'
    save()


if __name__=='__main__':main()
