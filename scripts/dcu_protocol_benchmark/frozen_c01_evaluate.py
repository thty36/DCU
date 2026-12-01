"""Evaluate the frozen C01 70/30 wrist strategy in the official DCU runtime."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'protocol_diagnosis_ablations_20261117'))
import run_ablations as ablation
import phase_action_ensemble as sampler


ENGINE = ablation.engine
ARM = 'phase_ns5'
BASE_TRACE = ablation.record_rollout


class FrozenPolicy(sampler.ApproachEnsemble, ablation.AblationPolicy):
    pass


@contextmanager
def trace(raw, episode, policy):
    with BASE_TRACE(raw, episode, policy):
        yield
    episode.summary['ensemble_calls'] = policy.ensemble_calls


def verify():
    path = ROOT / 'seal_manifest.json'
    manifest = json.loads(path.read_text())
    expected = manifest['files_sha256']
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and p != path}
    if actual != set(expected):
        raise RuntimeError('Frozen submission file inventory differs')
    for name, digest in expected.items():
        p = ROOT / name
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT) or ENGINE.sha(p) != digest:
            raise RuntimeError(f'Frozen submission file differs: {name}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output, case_ids=()):
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError('Evaluation output must use a separate directory')
    output.mkdir(parents=True, exist_ok=False)
    ENGINE.write_json(output / 'confirmation.json', {ARM: {'phase_ns': 5}})
    shutil.copy2(ROOT / 'wrist/head_override.json', output / 'head_override.json')
    shutil.copytree(ROOT / 'wrist/trained_head', output / 'trained_head', copy_function=shutil.copyfile)
    selected = set(case_ids)
    full_plan = ablation.plan

    def plan(cases, variants):
        return [row for row in full_plan(cases, variants) if row['case']['case_id'] in selected]

    partial = patch.object(ablation, 'plan', plan) if selected else nullcontext()
    scoring = patch.object(ENGINE, 'scores', return_value={}) if selected else nullcontext()
    with partial, scoring, patch.multiple(ablation, ROOT=output, AblationPolicy=FrozenPolicy, record_rollout=trace):
        ablation.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Run three official manifest cases to check the package')
    arguments = parser.parse_args()
    print('seal_manifest_sha256', verify(), flush=True)
    if not arguments.verify_only:
        if arguments.output is None:
            parser.error('--output is required for an evaluation')
        run(arguments.output, ('01', '21', '41') if arguments.smoke else ())


if __name__ == '__main__':
    main()
