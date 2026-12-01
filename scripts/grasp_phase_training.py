"""Oversample original grasp-transition frames without changing any labels."""
import numpy as np
import torch
from lerobot.datasets.sampler import EpisodeAwareSampler


def grasp_phase_weights(episodes, frames, grippers, window=20, multiplier=3.0):
    episodes, frames, grippers = map(np.asarray, (episodes, frames, grippers))
    if episodes.ndim != 1 or episodes.shape != frames.shape or episodes.shape != grippers.shape:
        raise ValueError("Episode, frame and gripper columns must be aligned one-dimensional arrays")
    if window < 0 or not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Window must be nonnegative and multiplier must be finite and at least one")
    if not len(episodes) or not np.isfinite(grippers).all():
        raise ValueError("Training rows must be nonempty and finite")
    weights = np.ones(len(episodes), dtype=np.float64)
    records = []
    for episode in sorted(set(episodes.tolist())):
        rows = np.flatnonzero(episodes == episode)
        if len(set(frames[rows].tolist())) != len(rows):
            raise ValueError("Duplicate original frame indices")
        positive = rows[grippers[rows] > 0]
        if not len(positive):
            raise ValueError(f"Official episode {episode} has no positive gripper action")
        first = int(frames[positive].min())
        selected = rows[np.abs(frames[rows] - first) <= window]
        weights[selected] = multiplier
        records.append({"episode": int(episode), "first_close_frame": first,
                        "weighted_frames": len(selected), "total_frames": len(rows)})
    return weights, records


class GraspPhaseSampler(EpisodeAwareSampler):
    """Seeded replacement sampling over the parent's allowed episode frames.

    The parent still enforces episode selection, frame exclusions and the
    absolute-to-relative mapping. Only its sampling probabilities change.
    Epoch size stays unchanged, and a private generator preserves model RNG.
    """

    def __init__(self, *args, frame_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self._allowed_indices = self.indices
        weights = torch.as_tensor(frame_weights, dtype=torch.float64)
        if weights.ndim != 1 or not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("Frame weights must be finite, positive and one-dimensional")
        if max(self._allowed_indices) >= len(weights):
            raise ValueError("Frame weights do not cover the selected relative dataset indices")
        self._phase_weights = weights[self._allowed_indices]

    def _iter_epoch(self, epoch, start):
        order = torch.multinomial(self._phase_weights, self._num_frames, replacement=True,
                                  generator=self._epoch_generator(epoch))
        for position in order[start:].tolist():
            yield self._allowed_indices[position]
