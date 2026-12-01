"""Prepare isolated continuations from the latest verified checkpoints."""
from pathlib import Path
import ast, hashlib, io, json, shutil, tokenize

ROOT = Path('D:/project/DCU')
RUN = ROOT/'outputs/hourly_dual_20261026/dual_resume_20261027_1300'
RUN.mkdir(exist_ok=False)
prior = ROOT/'outputs/hourly_dual_20261026/round_0009'
text = (prior/'local_old_train.py').read_text(encoding='utf-8')
text = text.replace('outputs/hourly_dual_20261026/old_resume_1900_2100_20261026_131426/old_training/checkpoints/002100',
                    'outputs/hourly_dual_20261026/round_0009/old_training/checkpoints/002300')
text = text.replace('7b3f9eaf135dd21f22d887bd25bedb7940ca57299826889a8527857aea50c9bd',
                    '1d25e5495d7710a39e06cfc06c8940b981a04e8d409e9d6439e03a1a1ed3f7ba')
text = text.replace('candidate2300.zip', 'candidate2500.zip').replace('source2100;', 'source2300;')
mapping = {'2100':'2300', '2101':'2301', '2300':'2500', '2301':'2501'}
tokens = [t._replace(string=mapping[t.string]) if t.type == tokenize.NUMBER and t.string in mapping else t
          for t in tokenize.generate_tokens(io.StringIO(text).readline)]
text = tokenize.untokenize(tokens)
ast.parse(text)
(RUN/'local_old_train.py').write_text(text, encoding='utf-8')
shutil.copy2(prior/'server_contracts.json', RUN/'server_contracts.json')
oldsource = prior/'old_training/checkpoints/002300'
assert hashlib.sha256((oldsource/'pretrained_model/adapter_model.safetensors').read_bytes()).hexdigest() == '1d25e5495d7710a39e06cfc06c8940b981a04e8d409e9d6439e03a1a1ed3f7ba'
scripts = RUN/'server_scripts'
scripts.mkdir()
original = ROOT/'outputs/hourly_dual_20261026/round_0001'
native = (original/'continue_native_hourly.py').read_text(encoding='utf-8')
native = native.replace('start == 15000 and target == 15500', 'start == 15500 and target == 16000')
native = native.replace('from10000 to15000.', 'from15500 to16000, repaired loss only.')
ast.parse(native)
(scripts/'continue_native_hourly.py').write_text(native, encoding='utf-8')
shutil.copy2(original/'dual_runtime_manifest_20261025.json', scripts/'dual_runtime_manifest_20261025.json')
shutil.copy2(ROOT/'scripts/native_valid_action_loss.py', scripts/'native_valid_action_loss.py')
control = (prior/'archive_followup_20261027_122528/control.py').read_text(encoding='utf-8')
control = control.replace('hourly-round0009-archive-20261027-122528', 'dual-resume-20261027-1300')
(RUN/'control.py').write_text(control, encoding='utf-8')
(RUN/'job.json').write_text(json.dumps({'job_id':RUN.name,'local_run':str(RUN),
    'server_root':'/public/home/xdzs2026_b0154/smolvla_start/document_runs/hourly_dual_20261026/'+RUN.name,
    'old_source':str(oldsource),'old_initial':2300,'old_target':2500,
    'new_initial':15500,'new_target':16000,'status':'prepared','user_authorization':'本聊天继续训练，服务器新模型、本机老模型，有限续训后验证'},indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'run':str(RUN),'old_script_sha256':hashlib.sha256(text.encode()).hexdigest(),'status':'prepared'}))
