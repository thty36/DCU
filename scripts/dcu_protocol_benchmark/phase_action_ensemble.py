"""Four independent SmolVLA action samples at each approach decision."""
from unittest.mock import patch

import torch


BATCH_SIZE = 4


def repeat_observation(batch):
    if batch['observation.state'].shape[0] != 1:
        raise ValueError('Action ensembling expects a single rollout environment')
    output = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 1:
            value = value.repeat_interleave(BATCH_SIZE, dim=0)
        elif isinstance(value, (tuple, list)) and len(value) == 1:
            value = value * BATCH_SIZE
        output[key] = value
    return output


def aggregate(chunks, k):
    if chunks.ndim != 3 or chunks.shape[0] != BATCH_SIZE or chunks.shape[2] != 7 or chunks.shape[1] < k:
        raise ValueError(f'Unexpected batched action shape {tuple(chunks.shape)}')
    if not torch.isfinite(chunks).all().item():
        raise ValueError('Non-finite action samples')
    motions = chunks[:, :k, :6].float().flatten(1)
    distances = (motions[:, None] - motions[None, :]).square().mean(dim=-1).sqrt()
    medoid = distances.sum(dim=1).argmin()
    # Keep the three closest samples to the medoid, including a zero-distance sample.
    order_values = distances.index_select(0, medoid.reshape(1)).squeeze(0)
    keep = order_values.argsort(stable=True)[:3]
    inliers = chunks.float().index_select(0, keep)
    motion = inliers[..., :6].mean(dim=0, keepdim=True)
    gripper = inliers[..., 6:].median(dim=0, keepdim=True).values
    return torch.cat((motion, gripper), dim=-1).to(chunks.dtype)


class ApproachEnsemble:
    def reset(self):
        super().reset()
        if self.model.config.n_obs_steps != 1:
            raise ValueError('Mixed sampling batch sizes require single-frame policy history')
        self.ensemble_calls = 0
        self.ensemble_finished_approach = False

    def note_action(self, obs, action):
        super().note_action(obs, action)
        self.ensemble_finished_approach |= self.transport

    def predict_action_chunk(self, batch):
        if self.ensemble_finished_approach or getattr(self, 'recovery', None) is not None:
            return super().predict_action_chunk(batch)
        predict = self.model.predict_action_chunk

        def ensemble(processed):
            samples = predict(repeat_observation(processed))
            self.ensemble_calls += 1
            return aggregate(samples, self.config['K'])

        # Camera health and head selection still run on the original batch of one.
        with patch.object(self.model, 'predict_action_chunk', ensemble):
            return super().predict_action_chunk(batch)
