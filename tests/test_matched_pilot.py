"""A matched comparison must forward identical optimization/inference settings."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_local_pilot


class MatchedPilotTests(unittest.TestCase):
    def test_clean_and_fault_use_same_parent_budget_and_inference_settings(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as temporary:
            folder = Path(temporary)
            output = folder / "matched"
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                def argument(name): return command[command.index(name) + 1]
                if Path(command[2]).name == "eval_libero_faults.py":
                    report = {"summary": {"clean": 0.8, "image": 0.25, "image2": 0.3}, "score": 48.5,
                              "by_fault_mode": {"image": {"zero": {"successes": 3, "episodes": 10}, "freeze": {"successes": 2, "episodes": 10}},
                                                "image2": {"zero": {"successes": 4, "episodes": 10}, "freeze": {"successes": 2, "episodes": 10}}}}
                    Path(argument("--out")).write_text(json.dumps(report), encoding="utf-8")
                return subprocess.CompletedProcess(command, 0)

            argv = ["run_local_pilot.py", "--output-dir", str(output), "--policy-path", str(folder / "same_parent"),
                    "--steps", "1000", "--batch-size", "32", "--num-workers", "2", "--lora-r", "64",
                    "--precision", "bfloat16", "--chunk-size", "10", "--n-action-steps", "5",
                    "--num-inference-steps", "1", "--fault-probability", "0.5", "--episodes", "20", "--max-steps", "500"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(run_local_pilot.subprocess, "run", side_effect=fake_run):
                with contextlib.redirect_stdout(io.StringIO()): run_local_pilot.main()
            self.assertEqual([Path(command[2]).name for command in calls],
                             ["train_fault_lora.py", "train_fault_lora.py", "eval_libero_faults.py", "eval_libero_faults.py"])
            def flags(command): return dict(zip(command[3::2], command[4::2]))
            clean, fault = map(flags, calls[:2])
            self.assertEqual(clean["--fault-probability"], "0")
            self.assertEqual(fault["--fault-probability"], "0.5")
            for ignore in ("--output-dir", "--fault-probability"):
                clean.pop(ignore); fault.pop(ignore)
            self.assertEqual(clean, fault)
            self.assertEqual((clean["--precision"], clean["--chunk-size"], clean["--num-inference-steps"]), ("bfloat16", "10", "1"))
            for command in calls[2:]:
                actual = flags(command)
                self.assertEqual((actual["--n-action-steps"], actual["--num-inference-steps"], actual["--episodes"]), ("5", "1", "20"))
                self.assertIn("--record-dir", actual)
            state = json.loads((output / "experiment.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertTrue((output / "source/fault_training.py").is_file())


if __name__ == "__main__":
    unittest.main()
