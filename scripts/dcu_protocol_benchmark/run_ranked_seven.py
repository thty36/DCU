"""Complete official-protocol coverage of seven historical checkpoint identities."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
BASE = ROOT.parent / 'protocol_comparison_20261115/submission'
PACKAGE = ROOT / 'submission'
INDEX = ROOT / 'comparison.json'
SKIPPED = ('step3100_dual', 'original_dual', 'c01_triple')
NEW = ('prior300_dual', 'm01_triple', 'm08_triple', 'step2700_dual')
CSV_SHA = '45832146c8e6fe86b5d179d14fb2870fdb54cbde04523c24046b7e20f3bfad48'
NEW_HEADS = {
    'prior300': {'path': HOME / 'dcu_workspace/runs/fault_continuation_20261024/checkpoints/000300/pretrained_model',
                 'sha256': 'ddc47f3e68fe7588aa61429589f7891589d70d079ff693fdf92ab4e0dbc77f16'},
    'm01': {'path': HOME / 'smolvla_start/document_runs/wrist_sweep_20261031_0040/models/M01/training/checkpoints/001000/pretrained_model',
            'sha256': '3881fdd1457b3bb61bc9ba9d401bbfa46388a2d69ea3adea5d49a4778faf77b6'},
    'm08': {'path': HOME / 'smolvla_start/document_runs/wrist_sweep_20261031_0040/models/M08/training/checkpoints/001000/pretrained_model',
            'sha256': 'b2a24dea0f527dc91bc472aeb833ed81448d7acc8b494373d1db2efceea4fedb'},
    'step2700': {'path': None, 'sha256': '05542ae587c821e07d35f42f4712dea244f441f72a951eb15aa61cb569a6d9e4'},
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    scratch.replace(path)


def verify_package(package):
    manifest_path = package / 'manifest.json'
    files = json.loads(manifest_path.read_text())['files_sha256']
    for name, digest in files.items():
        path = package / name
        if not path.resolve().is_relative_to(package.resolve()) or sha(path) != digest:
            raise RuntimeError(f'Frozen package differs: {path}')
    return sha(manifest_path)


def read_cases(package):
    if sha(package / 'cases60.csv') != CSV_SHA:
        raise RuntimeError('Official case manifest checksum differs')
    with (package / 'cases60.csv').open(encoding='utf-8-sig', newline='') as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 60 or len({c['case_id'] for c in cases}) != 60:
        raise RuntimeError('Missing or duplicate official cases')
    return cases


def audit_report(path, candidate, package, environment):
    report = json.loads(path.read_text())
    rows = report.get('cases', [])
    if (report.get('status') != 'complete' or len(rows) != 60 or report['candidate'] != candidate
            or report['package_sha256'] != sha(package / 'manifest.json')
            or report['K'] != 10 or report['flow_matching_steps'] != 10
            or report['environment'] != environment or not environment['hip'] or environment['device'] != 'BW'):
        raise RuntimeError(f'Invalid official DCU report: {path}')
    bundle = json.loads((package / 'candidates.json').read_text())
    roles = bundle['candidates'][candidate]
    if set(report['weights_loaded']) != set(roles) or any(
            entry['max_error'] != 0 or entry['tensors_verified'] <= 0 for entry in report['weights_loaded'].values()):
        raise RuntimeError(f'Adapter loading differs: {candidate}')
    for role, head in roles.items():
        if sha(package / 'heads' / head / 'adapter_model.safetensors') != bundle['heads'][head]['sha256']:
            raise RuntimeError(f'Wrong checkpoint identity: {role}, {head}')
    counts = dict.fromkeys(('clean', 'main_fault', 'wrist_fault'), 0)
    for expected, row in zip(read_cases(package), rows, strict=True):
        audit = row['settling']
        if (any(row[k] != value for k, value in expected.items()) or not audit['passed']
                or audit['steps'] != 10 or audit['action'] != [0]*7
                or audit['gap_delta_mm'] > .5 or audit['eef_delta_mm'] > 2):
            raise RuntimeError(f'Official initialization differs in {path}')
        counts[row['condition']] += bool(row['success'])
        if row['status'] == 'model_error':
            if row['success']:
                raise RuntimeError('A model error was counted as successful')
            continue
        steps = row['control_steps']
        if not 0 < steps <= 500 or (not row['success'] and steps != 500):
            raise RuntimeError('Control step or success accounting differs')
        calls = row['inference_calls']
        if [c['at_control_step'] for c in calls] != list(range(0, steps, 10)):
            raise RuntimeError('Fixed K differs')
        if row['fault_type'] != 'none':
            camera = row['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (row['fault_type'] == 'zero') for call in calls)):
                raise RuntimeError('Official fault injection differs')
    c, m, w = counts.values()
    score = {'C': c, 'M': m, 'W': w, 'score': 2*c + 1.5*(m+w)}
    if any(report[key] != value for key, value in score.items()):
        raise RuntimeError('Score differs from per-case recount')
    return {**score, 'cases': 60, 'report': str(path), 'report_sha256': sha(path)}


def original_reports(environment):
    reports = {}
    for name in SKIPPED:
        sources = [ROOT.parent / 'protocol_comparison_20261115/results' / f'{name}.json']
        if name in ('step3100_dual', 'c01_triple'):
            sources.append(ROOT.parent / 'protocol_retest_20261116/results' / f'{name}.json')
        reports[name] = [audit_report(path, name, BASE, environment) for path in sources]
    return reports


def import_2700():
    archive = ROOT / 'inputs/step2700_original.zip'
    if sha(archive) != 'c697c25eaf85ff5925e17af0ad4ef50ca3ba0480f0362e94047f09572642ed3c':
        raise RuntimeError('2700 transfer archive checksum differs')
    head = ROOT / 'step2700_original'
    head.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as stream:
        manifest = json.loads(stream.read('original_files_sha256.json'))
        if set(stream.namelist()) != {*manifest, 'original_files_sha256.json'}:
            raise RuntimeError('Unexpected original checkpoint archive contents')
        for name, digest in manifest.items():
            if Path(name).name != name or Path(name).suffix not in ('.json', '.safetensors'):
                raise RuntimeError('Invalid checkpoint member name')
            data = stream.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f'2700 original file checksum differs: {name}')
            (head / name).write_bytes(data)
    if sha(head / 'adapter_model.safetensors') != NEW_HEADS['step2700']['sha256']:
        raise RuntimeError('2700 archived weight identity differs')
    return head


def prepare(deferred=()):
    verify_package(BASE)
    base_manifest = json.loads((BASE / 'manifest.json').read_text())
    PACKAGE.mkdir(exist_ok=False)
    # Hard links preserve the audited runtime and base-model bytes without recopying multi-GB files.
    files = {}
    for name, digest in base_manifest['files_sha256'].items():
        if name == 'candidates.json':
            continue
        path = PACKAGE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(BASE / name, path)
        files[name] = digest
    bundle = json.loads((BASE / 'candidates.json').read_text())
    bundle['candidates'] = {name: bundle['candidates'][name] for name in SKIPPED}
    ready_heads = {name: record for name, record in NEW_HEADS.items()
                   if not (name == 'step2700' and 'step2700_dual' in deferred)
                   and (name != 'step2700' or (ROOT / 'inputs/step2700_original.zip').is_file())}
    for name, record in ready_heads.items():
        source = import_2700() if name == 'step2700' else record['path']
        if sha(source / 'adapter_model.safetensors') != record['sha256']:
            raise RuntimeError(f'Checkpoint identity differs: {name}')
        destination = PACKAGE / 'heads' / name
        destination.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.json', '.safetensors'):
                target = destination / path.name
                shutil.copy2(path, target)
                files[target.relative_to(PACKAGE).as_posix()] = sha(target)
        bundle['heads'][name] = {'path': str(source), 'sha256': record['sha256']}
    bundle['candidates'].update({
        'prior300_dual': {'default': 'clean', 'fault': 'prior300'},
        'm01_triple': {'default': 'clean', 'fault': 'step3100', 'wrist': 'm01'},
        'm08_triple': {'default': 'clean', 'fault': 'step3100', 'wrist': 'm08'},
    })
    if 'step2700' in ready_heads:
        bundle['candidates']['step2700_dual'] = {'default': 'clean', 'fault': 'step2700'}
    save(PACKAGE / 'candidates.json', bundle)
    files['candidates.json'] = sha(PACKAGE / 'candidates.json')
    save(PACKAGE / 'manifest.json', {'files_sha256': files, 'base_package_sha256': sha(BASE / 'manifest.json'),
                                     'K': 10, 'NS': 10, 'candidate_count': len(bundle['candidates'])})
    verify_package(PACKAGE)
    return tuple(name for name in NEW if name in bundle['candidates'])


def worker(candidate):
    sys.path.insert(0, str(PACKAGE / 'scripts'))
    import run_model
    run_model.main(candidate, ROOT / 'results' / f'{candidate}.json')


def main():
    if INDEX.exists():
        raise RuntimeError('Seven-model comparison was already launched')
    environment = json.loads((ROOT / 'existing_audit.json').read_text())['existing']['original_dual']['environment']
    existing = original_reports(environment)
    selection_path = ROOT / 'selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else {}
    deferred = selection.get('deferred_models', [])
    if any(name not in NEW for name in deferred):
        raise RuntimeError('Unknown deferred model')
    ready = prepare(deferred)
    pending = [name for name in NEW if name not in ready and name not in deferred]
    package_sha = sha(PACKAGE / 'manifest.json')
    (ROOT / 'results').mkdir()
    state = {'status': 'running', 'active': None, 'settings': {'K': 10, 'NS': 10},
             'existing': existing, 'new_results': {}, 'new_cases_planned': 60*(len(NEW)-len(deferred)),
             'ready_candidates': ready, 'pending_checkpoint': pending, 'deferred_models': deferred,
             'package_sha256': package_sha, 'source_sha256': sha(Path(__file__)),
             'environment': environment, 'prerequisites': json.loads((ROOT / 'prerequisites.json').read_text())}
    save(INDEX, state)
    lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        for name in ready:
            state['active'] = name
            save(INDEX, state)
            with (ROOT / 'results' / f'{name}.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--model', name], check=True,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            if verify_package(PACKAGE) != package_sha or sha(Path(__file__)) != state['source_sha256']:
                raise RuntimeError('Frozen evaluation package changed')
            state['new_results'][name] = audit_report(ROOT / 'results' / f'{name}.json', name, PACKAGE, environment)
            save(INDEX, state)
        state.update(status='awaiting_2700_upload' if pending else 'complete', active=None,
                     models_with_official_coverage=len(SKIPPED)+len(ready), new_cases_completed=60*len(ready))
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        save(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--model' and sys.argv[2] in NEW:
        worker(sys.argv[2])
    else:
        main()
