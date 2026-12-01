"""Prepare the user-authorized continuation with exact source and optimizer guards."""
from pathlib import Path
import ast,hashlib,io,json,shutil,tokenize
ROOT=Path('D:/project/DCU')
PRIOR=ROOT/'outputs/hourly_dual_20261026/dual_resume_20261027_1300/followup_20261028_1341_old_2900_3100'
SOURCE=PRIOR/'old_training/checkpoints/003100'
R=ROOT/'outputs/old_continue_3100_3300_20261029_1935';R.mkdir(exist_ok=False)
expected='d9466b4ef916d71d22114b14bdc4a7e89c28ebbc77b2daaed2e9f517920bb219'
assert hashlib.sha256((SOURCE/'pretrained_model/adapter_model.safetensors').read_bytes()).hexdigest()==expected
assert shutil.disk_usage(ROOT).free>=20*1024**3
t=(PRIOR/'local_old_train.py').read_text(encoding='utf-8')
oldpath='outputs/hourly_dual_20261026/dual_resume_20261027_1300/followup_20261027_2326_old_2700_2900/old_training/checkpoints/002900'
newpath=SOURCE.relative_to(ROOT).as_posix()
assert oldpath in t;t=t.replace(oldpath,newpath)
t=t.replace('2911418a0ccab16701ad4b3febf536bc7be4e60ec80a9c227d3a8eb27eb97fe5',expected)
t=t.replace('candidate3100.zip','candidate3300.zip').replace('source2900;','source3100;')
oldlr="""        # LR is a hyperparameter override, not restored state: source ran at 1e-6, this round runs at 5e-7.
        assert all(math.isclose(g['lr'],1e-6) for g in optimizer.param_groups)
        for g in optimizer.param_groups: g['lr']=5e-7
        assert all(math.isclose(g['lr'],5e-7) for g in optimizer.param_groups)"""
assert oldlr in t
t=t.replace(oldlr,"        # Preserve the actual source3100 optimizer LR; no LR override this round.\n        assert all(math.isclose(g['lr'],5e-7) for g in optimizer.param_groups)")
mapping={'2900':'3100','2901':'3101','3100':'3300','3101':'3301'}
tokens=[x._replace(string=mapping[x.string]) if x.type==tokenize.NUMBER and x.string in mapping else x for x in tokenize.generate_tokens(io.StringIO(t).readline)]
t=tokenize.untokenize(tokens);ast.parse(t)
(R/'local_old_train.py').write_text(t,encoding='utf-8')
shutil.copy2(PRIOR/'server_contracts.json',R/'server_contracts.json')
job={'job_id':R.name,'source_checkpoint':str(SOURCE),'source_sha256':expected,'initial_step':3100,'target_step':3300,
     'incremental_updates':200,'lr':5e-7,'microbatch':1,'accumulation':8,'local_run':str(R),
     'training_location':'local Windows CUDA','validation_location':'server legacy LeRobot0.4.4/vendor PEFT0.21.2',
     'server_root':'/public/home/xdzs2026_b0154/smolvla_start/document_runs/'+R.name,
     'server_source':'/public/home/xdzs2026_b0154/smolvla_start/migration/ckpt3100',
     'source_server_reference':{'clean':14,'image':15,'image2':6,'score':59.5},
     'source_local_reference':{'clean':17,'image':17,'image2':11,'score':76.0},
     'script_sha256':hashlib.sha256((R/'local_old_train.py').read_bytes()).hexdigest(),
     'automatic_promotion':False,'status':'prepared'}
(R/'job.json').write_text(json.dumps(job,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'prepared':str(R),'source_step':3100,'target_step':3300,'lr':5e-7,'source_verified':True}))
