"""Write the bounded CPU loss audit; no VLM construction or GPU execution."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
sys.path.insert(0,str(ROOT/'handoff/remote'))
import training_loss_compat as compat

out=ROOT/'outputs/training_loss_compat_cpu_20261024'
out.mkdir(exist_ok=False)
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_remote_training_loss_compat.py')
stream=io.StringIO()
result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
(out/'tests.log').write_text(stream.getvalue(),encoding='utf-8')
source=ROOT/'handoff/remote/training_loss_compat.py'
ast.parse(source.read_text(encoding='utf-8'),feature_version=(3,11))
report={'status':'cpu_semantics_verified' if result.wasSuccessful() else 'failed',
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'image_forward_ast_sha256':compat.IMAGE_FORWARD_AST_SHA256,
        'training_forward_ast_sha256':compat.TRAINING_FORWARD_AST_SHA256,
        'compatibility_module_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'python311_syntax_check':True,'device':'cpu','vlm_loaded':False,
        'weights_modified':False,'installed_packages_modified':False,
        'actual_dcu_audit':'pending; before a new formal training process, validate actual image AST, loss/backward/one scratch optimizer step',
        'scope':'Original image loss differs; replacement matches installed local0.6.1 forward for mixed/no/all padding, both reductions and valid7/padded32 gradients.'}
(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
if not result.wasSuccessful():raise SystemExit(1)
