from pathlib import Path
import json,shutil
ROOT=Path('D:/project/DCU')
R=ROOT/'outputs/old_weight_compare_20261028_1620';R.mkdir(exist_ok=False)
old=ROOT/'outputs/hourly_dual_20261026/dual_resume_20261027_1300/control.py'
t=old.read_text(encoding='utf-8').replace('9ec52a137cf54d6db7ef7ac61da2bcfd','3663db40995d4159ab73e0d55e296e53').replace('dual-resume-20261027-1300','old-weight-compare-20261028-1620')
(R/'control.py').write_text(t,encoding='utf-8')
local=ROOT/'outputs/hourly_dual_20261026/dual_resume_20261027_1300/exp_20261028_1341/old_eval60_3100/result.json'
shutil.copy2(local,R/'local3100_reference.json')
print(json.dumps({'run':str(R)}))
