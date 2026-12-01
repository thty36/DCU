"""Reject partial/malformed scores and fault gains that sacrifice the clean target."""
import copy
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fault_results import is_fault_improvement, read_full_result


class FullFaultReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        self.folder = Path(self.temp.name)
        checkpoint = self.folder / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture")
        self.result = {"complete": True,
                       "metadata": {"episodes_per_scenario": 20, "max_steps": 500, "policy_seed": 42,
                                    "suite": "libero_10", "task_id": 9, "control_mode": "relative",
                                    "init_state_ids": list(range(20)), "full_protocol": True,
                                    "chunk_size": 10, "n_action_steps": 10, "num_inference_steps": 1,
                                    "policy_path": str(checkpoint)},
                       "per_episode": {}, "episode_details": {}, "by_fault_mode": {}, "summary": {}, "score": 59.0}
        for scenario, successes in (("clean", 16), ("image", 10), ("image2", 8)):
            outcomes = [True] * successes + [False] * (20 - successes)
            modes = ["normal"] * 20 if scenario == "clean" else ["zero"] * 10 + ["freeze"] * 10
            self.result["per_episode"][scenario] = outcomes
            details = [{"init_state_id": i, "success": ok, "fault_mode": modes[i], "steps": 250 if ok else 500}
                       for i, ok in enumerate(outcomes)]
            self.result["episode_details"][scenario] = details
            self.result["summary"][scenario] = successes / 20
            self.result["by_fault_mode"][scenario] = {mode: {"successes": sum(row["success"] for row in details if row["fault_mode"] == mode),
                                                               "episodes": modes.count(mode)} for mode in set(modes)}

    def tearDown(self):
        self.temp.cleanup()

    def read(self, value):
        path = self.folder / "result.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return read_full_result(path)

    def test_complete_sixty_episode_result(self):
        actual = self.read(self.result)
        self.assertEqual(actual["counts"], {"clean": 16, "image": 10, "image2": 8})
        self.assertEqual(actual["score"], 59)
        self.assertEqual(actual["fault_average"], 0.45)

    def test_reject_incomplete_wrong_protocol_or_missing_scenario(self):
        for change in ("partial", "scenario", "seed", "step_limit"):
            value = copy.deepcopy(self.result)
            if change == "partial": value["complete"] = False
            elif change == "scenario": del value["per_episode"]["image2"]
            elif change == "seed": value["metadata"]["policy_seed"] = 7
            else: value["metadata"]["max_steps"] = 1000
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(value)

    def test_reject_bad_fault_schedule_duplicate_states_or_false_score(self):
        for change in ("fault_mode", "init_state_id", "score", "totals", "summary"):
            value = copy.deepcopy(self.result)
            if change == "fault_mode": value["episode_details"]["image"][10][change] = "zero"
            elif change == "init_state_id": value["episode_details"]["image"][1][change] = 0
            elif change == "score": value[change] = 99
            elif change == "totals": value["by_fault_mode"]["image"]["zero"]["successes"] = 9
            else: value["summary"]["image"] = 0.9
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(value)

    def test_improvement_requires_more_fault_successes_and_clean_target(self):
        baseline = self.read(self.result)
        for clean, faults, score, expected in ((20, 20, 70, True), (19, 30, 83, False),
                                                (20, 18, 67, False), (20, 20, 58, False)):
            candidate = {"counts": {"clean": clean}, "fault_successes": faults, "score": score}
            self.assertEqual(is_fault_improvement(candidate, baseline), expected)
        historical = {"counts": {"clean": 16}, "fault_successes": 20, "score": 62}
        self.assertFalse(is_fault_improvement(historical, baseline))
        self.assertTrue(is_fault_improvement(historical, baseline, minimum_clean=16))

    def test_reject_adapter_changed_since_evaluation(self):
        value = copy.deepcopy(self.result)
        value["metadata"]["adapter_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.read(value)
        value["metadata"]["adapter_sha256"] = hashlib.sha256(b"fixture").hexdigest()
        self.assertEqual(self.read(value)["score"], 59)

    def test_environment_lifecycle_is_preserved_and_not_cross_compared(self):
        baseline=self.read(self.result)
        candidate={"counts":{"clean":20},"fault_successes":40,"score":100,
                   "environment_lifecycle":"fresh_native_per_episode"}
        self.assertFalse(is_fault_improvement(candidate,baseline))
        value=copy.deepcopy(self.result)
        value["metadata"]["environment_lifecycle"]="fresh_native_per_episode"
        fresh=self.read(value)
        self.assertEqual(fresh["environment_lifecycle"],"fresh_native_per_episode")
        self.assertTrue(is_fault_improvement(candidate,fresh))

    def test_composite_result_binds_both_weights_and_inference_schedules(self):
        value = copy.deepcopy(self.result)
        fault_path = self.folder / "fault"
        fault_path.mkdir()
        (fault_path / "adapter_model.safetensors").write_bytes(b"fault fixture")
        clean_hash = hashlib.sha256(b"fixture").hexdigest()
        fault_hash = hashlib.sha256(b"fault fixture").hexdigest()
        audit_row = {"max_error": 0, "tensors_verified": 74}
        selection = {"fault_adapter_sha256": fault_hash,
                     "clean_inference_steps": 1, "clean_action_steps": 10,
                     "fault_inference_steps": 1, "fault_action_steps": 10,
                     "load_audit": {"clean_sha256": clean_hash, "fault_sha256": fault_hash,
                                    "fault_path": str(fault_path), "clean_before_load": audit_row,
                                    "clean_after_load": audit_row, "fault_after_load": audit_row}}
        value["metadata"].update(adapter_sha256=clean_hash, adapter_selection=selection)
        self.assertEqual(self.read(value)["adapter_selection"], selection)
        selection["fault_action_steps"] = 11
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.read(value)
        selection["fault_action_steps"] = 10
        (fault_path / "adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Fault adapter changed"):
            self.read(value)


if __name__ == "__main__":
    unittest.main()
