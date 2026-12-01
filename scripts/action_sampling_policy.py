"""Observation-only action chunk sampling experiments for SmolVLA.

The caller keeps the ordinary episode seed. No scenario, simulator goal,
initial-state ID or elapsed episode step is provided to this policy.
"""
from collections import deque

import torch
from torch import nn


class ActionSamplingPolicy(nn.Module):
    def __init__(self, policy, mode="zero", samples=4):
        super().__init__()
        if mode not in ("zero", "mean") or type(samples) is not int or samples < 1:
            raise ValueError("Expected zero/mean sampling and a positive integer sample count")
        self.policy = policy
        self.mode = mode
        self.samples = 1 if mode == "zero" else samples
        self.actions = deque()
        self.chunk_predictions = 0

    @property
    def config(self):
        return self.policy.config

    @property
    def configuration(self):
        return {"type": "action_chunk_sampling", "version": 1,
                "mode": self.mode, "samples": self.samples,
                "execution_interval": self.config.n_action_steps}

    def reset(self):
        self.policy.reset()
        self.actions.clear()
        self.chunk_predictions = 0

    def flush_actions(self):
        self.actions.clear()
        flush = getattr(self.policy, "flush_actions", None)
        if callable(flush):
            flush()
        else:
            self.policy.reset()

    @torch.no_grad()
    def select_action(self, batch):
        if not self.actions:
            if self.mode == "zero":
                state = batch["observation.state"]
                noise = torch.zeros((state.shape[0], self.config.chunk_size, self.config.max_action_dim),
                                    dtype=state.dtype, device=state.device)
                chunk = self.policy.predict_action_chunk(batch, noise=noise)
            else:
                # Sequential calls bound inference memory and preserve the
                # ordinary RNG stream. Average actions, never observations.
                chunk = None
                for _ in range(self.samples):
                    prediction = self.policy.predict_action_chunk(batch)
                    chunk = prediction if chunk is None else chunk + prediction
                chunk = chunk / self.samples
            if chunk.ndim != 3 or chunk.shape[1] < self.config.n_action_steps:
                raise ValueError("Policy returned an invalid action chunk")
            self.actions.extend(chunk[:, :self.config.n_action_steps].transpose(0, 1))
            self.chunk_predictions += 1
        return self.actions.popleft()
