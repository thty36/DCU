"""C01 inference policy using only the model's legal observations and own actions."""
from contextlib import contextmanager

import torch

import diagnose_protocol as engine


CANDIDATE = 'c01_inference_combo'
K = 10
SETTINGS = {
    'K': K,
    'NS': 10,
    'transport_NS': 5,
    'transport_translation_gain': 1.15,
    'grasp_box_m': [[-.05, .06], [-.075, .025], [.96, 1.08]],
    'grasp_close_steps': 8,
    'grasp_lift_m': .03,
    'held_gap_m': [.014, .065],
    'empty_gap_m': .01,
    'recovery_before_step': 220,
    'recovery_lift_steps': 2,
    'recovery_lift_command': .15,
    'recovery_open_steps': 10,
}
WRIST = 'observation.images.camera2'


class InferenceCombo(engine.DiagnosticPolicy):
    def reset(self):
        super().reset()
        self.control_step = 0
        self.eef = None
        self.close_height = None
        self.transport = False
        self.lift_seen = False
        self.recovery_remaining = 0
        self.recovery_started = None
        self.phase_events = []
        self.adapter_events = []

    def predict_action_chunk(self, batch):
        cfg = self.config
        bad = self.health.update(batch)
        if bad and self.detected_fault is None:
            self.detected_fault = {'at_decision': self.health.observations - 1,
                                   'detected_at_control_step': self.control_step, 'cameras': bad}
        in_grasp_box = self.eef is not None and all(lo <= x <= hi for x, (lo, hi) in
                                                    zip(self.eef, cfg['grasp_box_m'], strict=True))
        next_adapter = 'default'
        if bad and set(bad) != {WRIST}:
            next_adapter = 'fault'
        elif WRIST in bad and in_grasp_box and not self.lift_seen:
            next_adapter = 'wrist'
        if next_adapter != self.active:
            self.model.set_adapter(next_adapter)
            self.model.requires_grad_(False)
            self.active = next_adapter
            self.adapter_events.append({'step': self.control_step, 'head': next_adapter})
        if bad:
            batch = {**batch, **{key: torch.zeros_like(batch[key]) for key in bad}}
        self.model.config.num_steps = cfg['transport_NS'] if self.transport else cfg['NS']
        chunk = self.model.predict_action_chunk(batch)
        if len(self.first_chunks) < 10:
            self.first_chunks.append(chunk[0].detach().cpu().tolist())
        return chunk

    def physical_output(self, post, action):
        value = post(action)
        cfg = self.config
        if self.recovery_remaining:
            value = torch.zeros_like(value)
            if self.recovery_remaining > cfg['recovery_open_steps']:
                value[..., 2] = cfg['recovery_lift_command']
                value[..., 6] = 1.0
            else:
                value[..., 6] = -1.0
        elif self.transport and cfg['transport_translation_gain'] != 1:
            value = value.clone()
            value[..., :3] = torch.clamp(value[..., :3] * cfg['transport_translation_gain'], -1, 1)
        return value

    def observe_control(self, state, action):
        cfg = self.config
        self.control_step += 1
        self.eef = tuple(float(x) for x in state['eef']['pos'])
        self.observe_action(state['gripper']['qpos'], action)
        height = self.eef[2]
        if self.recovery_remaining:
            self.recovery_remaining -= 1
            return

        if self.close_run and self.close_height is None:
            self.close_height = height
        if (not self.transport and self.close_run >= cfg['grasp_close_steps'] and self.close_height is not None
                and height - self.close_height >= cfg['grasp_lift_m']
                and cfg['held_gap_m'][0] <= self.gap <= cfg['held_gap_m'][1]):
            self.transport = self.lift_seen = True
            self.phase_events.append({'step': self.control_step, 'transport': True})
        if action[-1] < 0:
            self.close_height = None
            if self.transport:
                self.phase_events.append({'step': self.control_step, 'transport': False})
            self.transport = False

        duration = cfg['recovery_lift_steps'] + cfg['recovery_open_steps']
        # End recovery on a regular decision boundary so no stale actions execute afterward.
        if (not self.lift_seen and self.retries == 0 and self.control_step < cfg['recovery_before_step']
                and (self.control_step + duration) % cfg['K'] == 0
                and self.close_run >= cfg['grasp_close_steps'] and self.gap < cfg['empty_gap_m']):
            self.retries = 1
            self.recovery_started = self.control_step
            self.recovery_remaining = duration
            self.close_height = None


@contextmanager
def record_rollout(raw, trace, policy):
    native_step = engine.protocol.native_step

    def readback(env, action):
        if env is not raw:
            raise RuntimeError('Diagnostic trace attached to wrong environment')
        obs, done, success = native_step(env, action)
        policy.observe_control(obs['robot_state'], action)
        trace.record(policy.control_step, obs, action)
        return obs, done, success

    with engine.patch.object(engine.protocol, 'native_step', readback), engine.patch.object(engine.protocol, 'K', K):
        yield
    trace.summary['inference_combo'] = {'phase_events': policy.phase_events, 'adapter_events': policy.adapter_events,
                                        'recovery_after_step': policy.recovery_started}


def evaluate(directory):
    full60_plan = engine.full60_plan

    def combination_plan(cases, variants):
        if variants != {CANDIDATE: SETTINGS}:
            raise ValueError('Unexpected frozen inference settings')
        rows = full60_plan(cases, {CANDIDATE: {'K': K, 'NS': SETTINGS['NS']}})
        for row in rows:
            row['config'].update(SETTINGS)
        return rows

    with engine.patch.multiple(engine, ROOT=directory, full60_plan=combination_plan,
                               DiagnosticPolicy=InferenceCombo, record_rollout=record_rollout):
        engine.main()
