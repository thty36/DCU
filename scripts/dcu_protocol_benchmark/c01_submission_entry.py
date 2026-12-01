"""Pinned entry point for the 72.17 C01 submission."""
import ast
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / 'protocol_comparison_20261115/submission'
MAIN = PACKAGE / 'heads/main_blend/adapter_model.safetensors'
WRIST = ROOT / 'wrist/trained_head/adapter_model.safetensors'
MAIN_SHA = '021e57d5976271dd330d130b2217cbfcc13bd7f8c53b4b553ee86b619afec153'
WRIST_SHA = '8bee829953dbe30333262bdf83e0f706fec60b09130bb358b3dabe026def44e6'
PACKAGE_SHA = 'c155bfbc0f08058039dd89788b3c631545dbd86f102c7588c5fc4d48d2150400'
CONFIG = {'K': 10, 'approach_NS': 10, 'transport_NS': 5, 'approach_batch': 4, 'transport_batch': 1}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),
            f'Invalid submission path {path}')
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def literal(tree, name):
    value = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
    return ast.literal_eval(value)


def verify():
    manifest = read(ROOT/'seal_manifest.json')
    require(manifest['mean'] == '72.17' and manifest['scores'] == [71.5,72.5,72.5]
            and manifest['cases'] == 180 and manifest['configuration'] == CONFIG,
            'Wrong score provenance or inference configuration')
    require(sha(PACKAGE/'manifest.json') == PACKAGE_SHA, 'Wrong evaluated model package')
    require(sha(MAIN) == MAIN_SHA and sha(WRIST) == WRIST_SHA, 'Wrong merged adapter weights')
    roles = read(PACKAGE/'candidates.json')['candidates']['c01_triple']
    require(roles == {'default':'clean', 'fault':'main_blend', 'wrist':'c01_wrist'}, 'Wrong bundled head roles')
    main = read(ROOT/'evidence/main_head_override.json')
    wrist = read(ROOT/'wrist/head_override.json')
    require(main['role'] == 'fault' and main['trained_sha256'] == MAIN_SHA
            and main['weights'] == {'step3100':.7,'step3200':.3}
            and main['source_sha256'] == {
                'step3100':'d9466b4ef916d71d22114b14bdc4a7e89c28ebbc77b2daaed2e9f517920bb219',
                'step3200':'2074cb89f3c0cdd20473001944dc0118b631725e60ae66c34f28a120cb18909a'},
            'Wrong main head blend provenance')
    require(wrist['role'] == 'wrist' and wrist['trained_sha256'] == WRIST_SHA
            and wrist['weights'] == {'c01_wrist':.7,'prior300':.3}
            and wrist['source_sha256'] == {
                'c01_wrist':'94ddbeb5b600ab161ce5ef2becf2b010b82e105d7cb198084ed20bc2722cf8cd',
                'prior300':'ddc47f3e68fe7588aa61429589f7891589d70d079ff693fdf92ab4e0dbc77f16'},
            'Wrong wrist head blend provenance')
    names = ('evaluate.py','phase_action_ensemble.py','protocol_diagnosis_ablations_20261117/run_ablations.py',
             'protocol_c01_ns1_three_20261116/diagnose_protocol.py')
    for name in names:
        require(sha(ROOT/name) == manifest['evaluated_source_sha256'][name], f'Evaluated source differs: {name}')
    entry, sampler, ablation, engine = (ast.parse((ROOT/name).read_text(encoding='utf-8')) for name in names)
    base = literal(engine,'BASELINE')
    require((base['K'],base['NS'],base['recovery'],base['normal_only']) == (10,10,False,False)
            and literal(sampler,'BATCH_SIZE') == 4, 'Wrong executed action count or approach ensemble size')
    require(any(isinstance(node, ast.Dict) and ast.unparse(node) == "{ARM: {'phase_ns': 5}}"
                for node in ast.walk(entry)), 'Wrong transport sampling schedule')
    require('self.model.config.num_steps = self.config[\'phase_ns\'] if self.transport else self.config[\'NS\']'
            in ast.unparse(ablation), 'The transport sampling gate changed')
    require('self.ensemble_finished_approach |= self.transport' in ast.unparse(sampler)
            and 'if self.ensemble_finished_approach or getattr(self, \'recovery\', None) is not None:\n'
                '            return super().predict_action_chunk(batch)' in ast.unparse(sampler),
            'The transport ensemble cutoff changed')
    return {'status':'pass','configuration':CONFIG, 'main':str(MAIN.relative_to(ROOT)), 'main_sha256':MAIN_SHA,
            'wrist':str(WRIST.relative_to(ROOT)), 'wrist_sha256':WRIST_SHA, 'evaluated_package_sha256':PACKAGE_SHA}


def main():
    result = verify()
    if sys.argv[1:] == ['--static-check']:
        print(json.dumps(result),flush=True)
        return
    sys.dont_write_bytecode = True
    import evaluate

    evaluate.main()


if __name__ == '__main__':
    main()
