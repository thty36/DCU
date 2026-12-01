"""Screen one empty-grasp recovery policy on the frozen phase-NS5 baseline."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'protocol_diagnosis_ablations_20261117'
sys.path.insert(0, str(REFERENCE))
import run_ablations as base


SETTINGS = {'empty_gap_mm': 15, 'minimum_close_steps': 5, 'low_gap_steps': 3,
            'attempt_window_steps': 32, 'max_retries': 2, 'lift_m': .04,
            'max_lift_command': .35, 'minimum_recovery_steps': 10, 'fixed_K': 10}
CANDIDATE = 'phase_ns5_empty_grasp_reset'


class EmptyRecoveryPolicy(base.AblationPolicy):
    def reset(self):
        super().reset()
        self.low_gap_run = 0
        self.held_proxy_seen = False
        self.recovery = None
        self.recovery_events = []
        self.reset_before_inference = False
        self.height = None

    def note_action(self, obs, action):
        cfg = SETTINGS
        self.height = float(obs['robot_state']['eef']['pos'][2])
        super().note_action(obs, action)
        self.held_proxy_seen |= self.transport
        if self.recovery is not None:
            if self.control_step == self.recovery['end']:
                self.recovery.update(actual_lift_m=self.height - self.recovery['height'],
                                     final_gap_mm=1000 * self.gap)
                self.recovery = None
                self.reset_before_inference = True
            return

        self.low_gap_run = self.low_gap_run + 1 if action[-1] > 0 and self.gap * 1000 < cfg['empty_gap_mm'] else 0
        if (not self.held_proxy_seen and self.retries < cfg['max_retries']
                and cfg['minimum_close_steps'] <= self.close_run <= cfg['attempt_window_steps']
                and self.low_gap_run >= cfg['low_gap_steps']):
            k = cfg['fixed_K']
            minimum_end = self.control_step + cfg['minimum_recovery_steps']
            end = ((minimum_end + k - 1) // k) * k
            self.recovery = {'trigger': self.control_step, 'end': end, 'height': self.height,
                             'trigger_gap_mm': 1000 * self.gap}
            self.recovery_events.append(self.recovery)
            self.retries += 1
            self.low_gap_run = 0

    def predict_action_chunk(self, batch):
        if self.reset_before_inference:
            self.model.reset()
            self.reset_before_inference = False
        return super().predict_action_chunk(batch)

    def physical_output(self, post, action):
        value = super().physical_output(post, action)
        if self.recovery is None:
            return value
        output = torch.zeros_like(value)
        output[..., 6] = -1.0
        if self.control_step > self.recovery['trigger']:
            error = self.recovery['height'] + SETTINGS['lift_m'] - self.height
            output[..., 2] = max(0, min(SETTINGS['max_lift_command'], error / .05))
        return output


@contextmanager
def record_rollout(raw, trace, policy):
    with base.record_rollout(raw, trace, policy):
        yield
    trace.summary['empty_grasp_recovery'] = policy.recovery_events


def main():
    engine = base.engine
    reference = json.loads((REFERENCE / 'gate.json').read_text())
    recipe = json.loads((REFERENCE / 'confirmation.json').read_text())
    previous = reference['scores']['phase_ns5']
    if (engine.sha(REFERENCE / 'run_ablations.py') != reference['ablation_sha256']
            or engine.sha(REFERENCE / 'confirmation.json') != reference['recipe_sha256']
            or previous != {'C': 14, 'M': 15, 'W': 9, 'score': 64.0}
            or recipe['phase_ns5'] != {'phase_ns': 5}):
        raise RuntimeError('Frozen phase-NS5 reference differs')
    with (ROOT / 'confirmation.json').open('x') as stream:
        json.dump({CANDIDATE: recipe['phase_ns5']}, stream)
    engine.write_json(ROOT / 'empty_grasp_manifest.json', {'settings': SETTINGS, 'prior_result': previous,
                      'source_sha256': engine.sha(Path(__file__)), 'baseline_sha256': reference['ablation_sha256']})
    with patch.multiple(engine, ROOT=ROOT, full60_plan=base.plan, DiagnosticPolicy=EmptyRecoveryPolicy,
                        record_rollout=record_rollout, run_episode=base.run_episode,
                        initialize=base.initialize, make_pre_post_processors=base.processors):
        engine.main()


if __name__ == '__main__':
    main()
