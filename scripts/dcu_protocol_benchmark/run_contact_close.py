"""Targeted 60-case test of the frozen phase-sampling policy plus a jaw cue."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'protocol_diagnosis_ablations_20261117'
sys.path.insert(0, str(REFERENCE))
import run_ablations as base

from contact_cue import ContactCue


class ContactPolicy(base.AblationPolicy):
    def reset(self):
        super().reset()
        self.jaw_cue = ContactCue()
        self.close_override = False
        self.commands_changed = 0

    def note_action(self, obs, physical_action):
        super().note_action(obs, physical_action)
        self.jaw_cue.observe(obs['robot_state']['gripper']['qpos'], float(physical_action[-1]), self.control_step)

    def predict_action_chunk(self, batch):
        self.close_override = self.jaw_cue.activate(self.control_step)
        return super().predict_action_chunk(batch)

    def physical_output(self, post, action):
        value = super().physical_output(post, action)
        if self.close_override and float(value[..., 6].item()) < 1.0:
            value = value.clone()
            value[..., 6] = 1.0
            self.commands_changed += 1
        return value


@contextmanager
def record_rollout(raw, trace, policy):
    with ORIGINAL_RECORD(raw, trace, policy):
        yield
    trace.summary['contact_close'] = {'detected_at_step': policy.jaw_cue.detected_at,
        'applied_at_boundary': policy.jaw_cue.activated_at, 'changed_gripper_commands': policy.commands_changed}


ORIGINAL_RECORD = base.record_rollout


def main():
    reference = json.loads((REFERENCE / 'gate.json').read_text())
    recipe = json.loads((REFERENCE / 'confirmation.json').read_text())
    if base.engine.sha(REFERENCE / 'run_ablations.py') != reference['ablation_sha256']:
        raise RuntimeError('Previous ablation code hash differs')
    if base.engine.sha(REFERENCE / 'confirmation.json') != reference['recipe_sha256']:
        raise RuntimeError('Previous phase-sampling recipe hash differs')
    previous = reference['scores']['phase_ns5']
    if previous != {'C': 14, 'M': 15, 'W': 9, 'score': 64.0} or recipe['phase_ns5'] != {'phase_ns': 5}:
        raise RuntimeError('Wrong historical phase-sampling reference')
    config = ROOT / 'confirmation.json'
    with config.open('x') as stream:
        json.dump({'phase_contact_close': recipe['phase_ns5']}, stream)
    manifest = {'reference': previous, 'reference_ablation_sha256': reference['ablation_sha256'],
                'runner_sha256': base.engine.sha(Path(__file__)), 'cue_sha256': base.engine.sha(ROOT/'contact_cue.py'),
                'config_sha256': base.engine.sha(config), 'K': 10,
                'contact_rule': 'one-shot jaw deflection while commanded open, one closing chunk at next scheduled decision',
                'oracle_inputs_to_policy': False}
    base.engine.write_json(ROOT / 'contact_manifest.json', manifest)
    base.ROOT = ROOT
    base.AblationPolicy = ContactPolicy
    base.record_rollout = record_rollout
    base.main()


if __name__ == '__main__':
    main()
