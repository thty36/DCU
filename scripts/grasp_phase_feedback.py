"""One-time feedback interval change from physical finger width and executed actions.

The width criterion is a heuristic, not proof of object holding. No object poses,
success predicates, fault/scenario labels, initial IDs or simulator APIs enter it.
"""
import math
import numpy as np


class GraspPhaseFeedback:
    def __init__(self, transport_action_steps=10, hold_frames=8, gap_min=.015, gap_max=.060):
        if type(transport_action_steps) is not int or not 1<=transport_action_steps<=50:
            raise ValueError("Expected1..50 transport actions")
        if type(hold_frames) is not int or not 1<=hold_frames<=100:
            raise ValueError("Expected1..100 consecutive grip observations")
        if not all(math.isfinite(value) for value in (gap_min,gap_max)) or not 0<gap_min<gap_max<.08:
            raise ValueError("Expected positive physical finger-gap bounds below fully open width")
        self.transport_action_steps = transport_action_steps
        self.hold_frames = hold_frames
        self.gap_min,self.gap_max = gap_min,gap_max
        self.reset()

    @property
    def configuration(self):
        return {"type":"proprioceptive_grasp_phase_feedback","version":1,
                "transport_action_steps":self.transport_action_steps,"hold_frames":self.hold_frames,
                "finger_gap_min_m":self.gap_min,"finger_gap_max_m":self.gap_max,
                "one_time_switch":True,"criterion_is_object_hold_heuristic":True}

    def reset(self):
        self.observations = 0
        self.hold_run = 0
        self.triggered = False
        self.event = None

    def observe(self, state, executed_action):
        state,action = np.asarray(state),np.asarray(executed_action)
        if state.shape!=(8,) or action.shape!=(7,) or not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError("Expected finite physical state8 and executed action7")
        step = self.observations
        self.observations += 1
        gap = float(abs(state[-2]-state[-1]))
        self.hold_run = self.hold_run+1 if action[-1]>0 and self.gap_min<gap<self.gap_max else 0
        if not self.triggered and self.hold_run>=self.hold_frames:
            self.triggered = True
            self.event = {"control_step":step,"finger_gap_m":gap,"consecutive_hold_observations":self.hold_run}
            return True
        return False

    def summary(self):
        return {"observations":self.observations,"triggered":self.triggered,
                "event":None if self.event is None else dict(self.event)}
