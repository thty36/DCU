"""Check a saved prefix-only training result against its initialization."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',type=Path,required=True)
    parser.add_argument('--trained',type=Path,required=True)
    parser.add_argument('--run-manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.run_manifest.read_text(encoding='utf-8'))
    assert manifest['status']=='completed'
    scope=manifest['trainable_scope_audit']
    assert scope['scope']=='visual-prefix' and scope['trainable_tensors']==58
    allowed={row['name'].replace('.lora_A.default.weight','.lora_A.weight').replace(
        '.lora_B.default.weight','.lora_B.weight') for row in scope['parameters']}
    before=load_file(str(args.initial/'adapter_model.safetensors'))
    after=load_file(str(args.trained/'adapter_model.safetensors'))
    assert before.keys()==after.keys() and len(before)==292 and allowed.issubset(before)
    frozen=set(before)-allowed
    assert len(frozen)==234
    differences=[]
    changed=[]
    for name in before:
        assert before[name].shape==after[name].shape and torch.isfinite(after[name]).all()
        equal=torch.equal(before[name],after[name])
        if not equal:
            if name in frozen:differences.append(name)
            else:changed.append(name)
    assert not differences,f'Frozen old tensors changed: {differences}'
    assert changed,'No visual-prefix weights were trained'
    processors={}
    for path in args.initial.glob('policy_*'):
        if not path.is_file():continue
        target=args.trained/path.name
        assert target.is_file() and sha(path)==sha(target),path.name
        processors[path.name]=sha(path)
    report={'status':'saved_prefix_only_update_verified','device':'cpu','initial_adapter_sha256':sha(args.initial/'adapter_model.safetensors'),
            'trained_adapter_sha256':sha(args.trained/'adapter_model.safetensors'),
            'tensors':len(after),'frozen_old_tensors_unchanged':len(frozen),
            'allowed_prefix_tensors':len(allowed),'changed_prefix_tensors':len(changed),
            'processor_files_unchanged':processors,'scope':'Weight integrity only; not simulator task success'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
