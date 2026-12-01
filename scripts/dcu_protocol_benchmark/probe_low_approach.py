"""Test low approach speed, startup opening, and close-timeout recovery."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'protocol_grasp_damping_probe_20261117'))
import probe_grasp_damping as prior


UPDATES = {'approach_center_m': [.005, -.025], 'approach_radius_m': .12, 'approach_ceiling_m': 1.12,
           'xy_command_limit': .15, 'close_timeout_steps': 15, 'startup_open_gap_mm': 70,
           'startup_open_deadline_steps': 20}
CASE_IDS = ('45', '05', '44')


class LowApproach(prior.DampedGrasp):
    def reset(self):
        super().reset()
        self.startup_open = True
        self.startup_result = None
        self.near_close_run = 0

    def near_approach(self):
        return (self.xyz is not None and self.xyz[2] <= UPDATES['approach_ceiling_m']
                and math.dist(self.xyz[:2], UPDATES['approach_center_m']) <= UPDATES['approach_radius_m'])

    def note_action(self, obs, action):
        previous_recovery = self.recovery
        super().note_action(obs, action)
        if self.startup_open:
            reached = self.gap * 1000 >= UPDATES['startup_open_gap_mm']
            if reached or self.control_step == UPDATES['startup_open_deadline_steps']:
                self.startup_result = {'step': self.control_step, 'gap_mm': self.gap * 1000, 'reached': reached}
                self.startup_open = not reached
            return
        if previous_recovery is not None or self.recovery is not None:
            if previous_recovery is None:
                self.recovery['reason'] = 'empty_gap'
            self.near_close_run = 0
            return
        if action[-1] <= 0:
            self.near_close_run = 0
        elif self.near_close_run or self.near_approach():
            self.near_close_run += 1
        if (self.near_close_run >= UPDATES['close_timeout_steps'] and not self.grasp_settled
                and not self.held_proxy_seen and self.retries < prior.SOURCE.SETTINGS['max_retries']):
            self.recovery = {'trigger': self.control_step, 'stage': 'open', 'trigger_gap_mm': self.gap * 1000,
                             'reason': 'unstable_gap_at_timeout'}
            self.recovery_events.append(self.recovery)
            self.retries += 1
            self.near_close_run = self.low_gap_run = self.stable_run = 0

    def physical_output(self, post, action):
        if self.recovery is not None:
            return super().physical_output(post, action)
        value = post(action)
        if self.startup_open:
            value = value.clone()
            value[..., 6] = -1
            value[..., 2].clamp_(min=0)
        if self.near_approach() and not self.held_proxy_seen:
            speed = math.hypot(float(value[..., 0].item()), float(value[..., 1].item()))
            cap = UPDATES['xy_command_limit']
            if speed > cap:
                value = value.clone()
                value[..., :2] *= cap / speed
                self.damped_steps.append(self.control_step + 1)
        return value


@contextmanager
def record(raw, trace, policy):
    with PRIOR_RECORD(raw, trace, policy):
        yield
    trace.summary['startup_open'] = policy.startup_result


PRIOR_RECORD = prior.record_telemetry


def main():
    settings = {**prior.SETTINGS, **UPDATES}
    with patch.multiple(prior, ROOT=ROOT, CASE_IDS=CASE_IDS, SETTINGS=settings,
                        DampedGrasp=LowApproach, record_telemetry=record):
        prior.main()


if __name__ == '__main__':
    main()
