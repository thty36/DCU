import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fault_training import CAMERAS, CameraFaultDataset, update_last_checkpoint


class FakeDataset:
    def __init__(self):
        self.meta = SimpleNamespace(episodes={7: {"dataset_from_index": 100}, 12: {"dataset_from_index": 200}})
        self.absolute_to_relative_idx = {100: 0, 101: 1, 200: 2, 201: 3}
        self.items = []
        for episode in (7, 12):
            for frame in (0, 1):
                item = {key: torch.full((3, 2, 2), episode * 10 + frame + i, dtype=torch.uint8) for i, key in enumerate(CAMERAS)}
                item.update(episode_index=torch.tensor(episode), frame_index=torch.tensor(frame),
                            action=torch.arange(7), **{"observation.state": torch.arange(8), "task": "mug task"})
                self.items.append(item)
    def __len__(self):
        return len(self.items)
    def __getitem__(self, index):
        return self.items[index]


class FaultTrainingTests(unittest.TestCase):
    def test_all_fault_modes_preserve_labels_and_other_camera(self):
        source = FakeDataset()
        dataset = CameraFaultDataset(source, probability=1)
        for camera in CAMERAS:
            for mode in ("zero", "freeze"):
                dataset._sample_mode = lambda: (camera, mode)
                # Noncontiguous absolute episode indices must map to the same episode's frame 0.
                for index in (1, 3):
                    actual = dataset[index]
                    original = source[index]
                    expected = torch.zeros_like(original[camera]) if mode == "zero" else source[index - 1][camera]
                    self.assertTrue(torch.equal(actual[camera], expected))
                    self.assertFalse(torch.equal(source[index][camera], expected))
                    for key in original.keys() - {camera}:
                        self.assertIs(actual[key], original[key], key)

    def test_sampling_is_seeded_and_covers_clean_and_four_faults(self):
        a, b = (CameraFaultDataset(FakeDataset(), probability=0.5, seed=42) for _ in range(2))
        modes_a = [a._sample_mode() for _ in range(1000)]
        self.assertEqual(modes_a, [b._sample_mode() for _ in range(1000)])
        self.assertEqual(len(set(modes_a)), 5)
        self.assertTrue(430 < modes_a.count((None, "clean")) < 570)

    def test_clean_returns_original(self):
        source = FakeDataset()
        self.assertIs(CameraFaultDataset(source, probability=0)[1], source[1])

    def test_targeted_camera_keeps_other_view_and_all_supervision_unchanged(self):
        for selection, camera in zip(("main", "wrist"), CAMERAS):
            source = FakeDataset()
            dataset = CameraFaultDataset(source, probability=1, camera=selection)
            observed = set()
            for _ in range(80):
                item = dataset[3]
                original = source[3]
                for key in original.keys() - {camera}:
                    self.assertIs(item[key], original[key], key)
                if torch.count_nonzero(item[camera]).item() == 0:
                    observed.add("zero")
                else:
                    self.assertTrue(torch.equal(item[camera], source[2][camera]))
                    observed.add("freeze")
                self.assertTrue(torch.equal(original[camera], torch.full_like(original[camera], 121 + CAMERAS.index(camera))))
            self.assertEqual(observed, {"zero", "freeze"})

    def test_targeted_sampling_is_reproducible_and_retains_clean_examples(self):
        for camera, key in zip(("main", "wrist"), CAMERAS):
            a, b = (CameraFaultDataset(FakeDataset(), probability=.75, seed=42, camera=camera) for _ in range(2))
            modes = [a._sample_mode() for _ in range(1000)]
            self.assertEqual(modes, [b._sample_mode() for _ in range(1000)])
            self.assertEqual(set(modes), {(None, "clean"), (key, "zero"), (key, "freeze")})
            self.assertTrue(200 < modes.count((None, "clean")) < 300)
        with self.assertRaises(ValueError):
            CameraFaultDataset(FakeDataset(), camera="other")

    def test_last_checkpoint_updates_without_deleting_saved_checkpoints(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "tmp") as temporary:
            root = Path(temporary)
            for name in ("000001", "000002"):
                checkpoint = root / name
                checkpoint.mkdir()
                (checkpoint / "state.txt").write_text(name)
                saved = update_last_checkpoint(checkpoint)
                self.assertEqual((saved / "state.txt").read_text(), name)
                self.assertEqual(json.loads((root / "last_checkpoint.json").read_text())["checkpoint"], name)
            self.assertTrue((root / "000001/state.txt").is_file())
            self.assertTrue((root / "000002/state.txt").is_file())
            # Never replace an unrelated real directory named last.
            other = root / "other"
            other.mkdir()
            (other / "000003").mkdir()
            (other / "last").mkdir()
            update_last_checkpoint(other / "000003")
            self.assertTrue((other / "last").is_dir())


if __name__ == "__main__":
    unittest.main()
