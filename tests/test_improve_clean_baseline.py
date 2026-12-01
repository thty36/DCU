"""Prevent incomplete or mismatched evaluations from satisfying the clean target."""
import copy
import contextlib
import io
import json
import hashlib
import sys
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from improve_clean_baseline import read_clean_result
import improve_clean_baseline as controller


class CleanTargetValidationTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        self.directory = Path(self.temp.name)
        checkpoint = self.directory / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture")
        outcomes = [True] * 16 + [False] * 4
        self.result = {"complete": True, "per_episode": {"clean": outcomes},
                       "episode_details": {"clean": [{"init_state_id": i, "success": ok}
                                                     for i, ok in enumerate(outcomes)]},
                       "metadata": {"episodes_per_scenario": 20, "max_steps": 500,
                                    "policy_seed": 42, "suite": "libero_10", "task_id": 9,
                                    "control_mode": "relative", "init_state_ids": list(range(20)),
                                    "n_action_steps": 10, "chunk_size": 50, "policy_path": str(checkpoint)}}

    def tearDown(self):
        self.temp.cleanup()

    def read(self, value):
        path = self.directory / "result.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return read_clean_result(path)

    def test_complete_twenty_state_result(self):
        record = self.read(self.result)
        self.assertEqual((record["successes"], record["episodes"]), (16, 20))
        self.assertEqual(len(record["adapter_sha256"]), 64)
        self.assertEqual(record["num_inference_steps"], 10)
        value = copy.deepcopy(self.result)
        value["metadata"]["num_inference_steps"] = 1
        self.assertEqual(self.read(value)["num_inference_steps"], 1)
        value["metadata"]["n_action_steps"] = 5
        value["metadata"]["chunk_size"] = 10
        self.assertEqual(self.read(value)["n_action_steps"], 5)

    def test_stop_between_stages_does_not_start_training(self):
        report_path = self.directory / "baseline.json"
        report_path.write_text(json.dumps(self.result), encoding="utf-8")
        plan = self.directory / "baselines.json"
        plan.write_text(json.dumps([{"report": str(report_path), "total_training_updates": 3000}]), encoding="utf-8")
        stop = self.directory / "STOP"
        stop.touch()
        output = self.directory / "experiment"
        process = subprocess.run([sys.executable, str(ROOT / "scripts/improve_clean_baseline.py"),
                                  "--output-dir", str(output), "--baselines", str(plan),
                                  "--target-successes", "20", "--stop-file", str(stop)],
                                 cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        state = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "stopped_for_reconfiguration")
        self.assertEqual(state["stages"], [])
        self.assertFalse((output / "round_01").exists())

    def test_training_continues_latest_weights_when_validation_does_not_improve(self):
        report_path = self.directory / "baseline.json"
        report_path.write_text(json.dumps(self.result), encoding="utf-8")
        plan = self.directory / "baselines.json"
        plan.write_text(json.dumps([{"report": str(report_path), "total_training_updates": 3000}]), encoding="utf-8")
        output = self.directory / "lineage"
        parents = []

        def fake_stage(command, **kwargs):
            def argument(name):
                return command[command.index(name) + 1]
            if Path(command[2]).name == "train_fault_lora.py":
                self.assertEqual(argument("--num-workers"), "0")
                parents.append(argument("--policy-path"))
                checkpoint = Path(argument("--output-dir")) / "checkpoints/000002/pretrained_model"
                checkpoint.mkdir(parents=True)
                (checkpoint / "adapter_model.safetensors").write_bytes(f"weights-round-{len(parents)}".encode())
            else:
                value = copy.deepcopy(self.result)
                value["metadata"]["policy_path"] = argument("--policy.path")
                outcomes = [True] * 15 + [False] * 5  # Below the original 16/20.
                value["per_episode"]["clean"] = outcomes
                value["episode_details"]["clean"] = [{"init_state_id": i, "success": ok}
                                                      for i, ok in enumerate(outcomes)]
                Path(argument("--out")).write_text(json.dumps(value), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0)

        argv = ["improve_clean_baseline.py", "--output-dir", str(output), "--baselines", str(plan),
                "--target-successes", "20", "--round-steps", "2", "--checkpoint-interval", "2", "--max-rounds", "2", "--num-workers", "0"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(controller.subprocess, "run", side_effect=fake_stage):
            with contextlib.redirect_stdout(io.StringIO()):
                controller.main()
        self.assertEqual(parents[0], self.result["metadata"]["policy_path"])
        self.assertEqual(parents[1], str(output / "round_01/checkpoints/000002/pretrained_model"))
        state = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(state["selected"]["successes"], 16)  # Best checkpoint stays preserved.
        self.assertEqual([v["total_training_updates"] for v in state["candidates"]], [3000, 3002, 3004])

    def test_reject_partial_or_short_result(self):
        for kind in ("incomplete", "short"):
            with self.subTest(kind=kind):
                value = copy.deepcopy(self.result)
                if kind == "incomplete":
                    value["complete"] = False
                else:
                    value["per_episode"]["clean"].pop()
                with self.assertRaises(ValueError):
                    self.read(value)

    def test_reject_wrong_protocol(self):
        for key, wrong in (("policy_seed", 7), ("max_steps", 1000), ("task_id", 2),
                           ("n_action_steps", 51), ("control_mode", "absolute"),
                           ("chunk_size", 5), ("num_inference_steps", 0)):
            with self.subTest(key=key):
                value = copy.deepcopy(self.result)
                value["metadata"][key] = wrong
                with self.assertRaises(ValueError):
                    self.read(value)

    def test_reject_duplicate_state_or_disagreeing_outcomes(self):
        for key, wrong in (("init_state_id", 0), ("success", False)):
            with self.subTest(key=key):
                value = copy.deepcopy(self.result)
                value["episode_details"]["clean"][1][key] = wrong
                with self.assertRaises(ValueError):
                    self.read(value)

    def test_reject_adapter_changed_since_evaluation(self):
        value = copy.deepcopy(self.result)
        value["metadata"]["adapter_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.read(value)
        value["metadata"]["adapter_sha256"] = hashlib.sha256(b"fixture").hexdigest()
        self.assertEqual(self.read(value)["successes"], 16)


if __name__ == "__main__":
    unittest.main()
