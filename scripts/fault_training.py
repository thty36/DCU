"""Camera-only training augmentation and portable checkpoint pointers."""
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset


CAMERAS = ("observation.images.image", "observation.images.image2")


class CameraFaultDataset(Dataset):
    """Augment sampled observations; leave actions, state and language untouched.

    Clean observations have probability 1-p. With camera='all', each of the four
    single-camera black/freeze combinations has probability p/4. A selected
    main/wrist camera instead receives black/freeze with probability p/2 each.
    Freeze always uses the
    *same recorded episode's initial frame*, even with shuffled sampling.
    """

    def __init__(self, dataset, probability=0.5, seed=42, camera="all"):
        if not 0 <= probability <= 1:
            raise ValueError("Fault probability must be in [0, 1].")
        if camera not in ("all", "main", "wrist"):
            raise ValueError("Expected fault camera all, main or wrist.")
        self.dataset = dataset
        self.probability = probability
        self.seed = seed
        self.cameras = CAMERAS if camera == "all" else (CAMERAS[0 if camera == "main" else 1],)
        self.counts = Counter()
        self._first_frames = {}
        self._generator = None

    def __getattr__(self, name):
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __len__(self):
        return len(self.dataset)

    def _sample_mode(self):
        if self._generator is None:
            worker = torch.utils.data.get_worker_info()
            seed = self.seed if worker is None else worker.seed
            self._generator = torch.Generator().manual_seed(seed)
        draw = torch.rand((), generator=self._generator).item()
        if draw >= self.probability:
            return None, "clean"
        # Keep the original all-camera recipe's draw order and probabilities.
        choices = 2 * len(self.cameras)
        choice = min(choices - 1, int(draw / self.probability * choices))
        return self.cameras[choice // 2], ("zero", "freeze")[choice % 2]

    def _initial_frame(self, episode, camera):
        cache_key = (episode, camera)
        if cache_key not in self._first_frames:
            absolute = int(self.dataset.meta.episodes[episode]["dataset_from_index"])
            mapping = self.dataset.absolute_to_relative_idx
            relative = absolute if mapping is None else mapping[absolute]
            first = self.dataset[relative]
            if int(first["episode_index"]) != episode or int(first["frame_index"]) != 0:
                raise ValueError("Initial-frame lookup crossed an episode boundary.")
            frame = first[camera]
            if frame.ndim == 4:
                frame = frame[0]
            self._first_frames[cache_key] = frame.clone()
        return self._first_frames[cache_key]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        original = self.dataset[index]
        camera, mode = self._sample_mode()
        if camera is None:
            self.counts["clean"] += 1
            return original
        item = dict(original)
        image = item[camera]
        if mode == "zero":
            item[camera] = torch.zeros_like(image)
        else:
            first = self._initial_frame(int(item["episode_index"]), camera)
            item[camera] = first.expand_as(image).clone()
        self.counts[f"{camera}/{mode}"] += 1
        return item


def update_last_checkpoint(checkpoint_dir):
    """Record the numbered checkpoint without requiring symlink privileges.

    The project launcher/evaluator use concrete numbered paths. The pointer is
    also usable in restricted Windows sessions where junction creation is denied.
    """
    target = Path(checkpoint_dir).resolve(strict=True)
    if target.name == "last":
        raise ValueError("Checkpoint target must be a numbered directory.")
    pointer = target.parent / "last_checkpoint.json"
    temporary = pointer.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"checkpoint": target.name}), encoding="utf-8")
    temporary.replace(pointer)
    return target
