import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

path = Path(__file__).resolve().parents[1] / "tmp/eval_clean_search_20261023.py"
spec = importlib.util.spec_from_file_location("clean_search", path)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


class CleanSearchTests(unittest.TestCase):
    def test_failure_is_recorded_before_rejection_and_other_inputs_untouched(self):
        records, saved, received = [], [], []
        def original(*args):
            received.append(args)
            return False, 500
        callback = search.rejection_callback(original, records, lambda: saved.append([dict(row) for row in records]))
        environment = SimpleNamespace(init_state_id=8)
        policy = object()
        with self.assertRaises(search.CandidateRejected):
            callback(environment, policy, None, None, None, None, None, 500, 42)
        self.assertEqual(saved, [[{"init_state_id": 8, "success": False, "steps": 500}]])
        self.assertIs(received[0][0], environment)
        self.assertIs(received[0][1], policy)
        self.assertEqual(len(received[0]), 12)  # No extra identifiers/labels passed to policy evaluation.

    def test_success_continues_with_exact_original_outcome(self):
        records = []
        callback = search.rejection_callback(lambda *args: (True, 260), records, lambda: None)
        self.assertEqual(callback(SimpleNamespace(init_state_id=0), None, None, None, None,
                                  None, None, 500, 42), (True, 260))
        self.assertEqual(records[0]["steps"], 260)

    def test_wrong_protocol_is_rejected_before_episode(self):
        def forbidden(*args):
            raise AssertionError("Wrong protocol must not enter episode")
        callback = search.rejection_callback(forbidden, [], lambda: None)
        with self.assertRaises(ValueError):
            callback(None, None, None, None, None, "image", "freeze", 500, 42)

    def test_libero_reset_counter_increment_does_not_change_recorded_initial_id(self):
        records = []
        def original(env, *args):
            env.init_state_id += 1
            return False, 500
        callback = search.rejection_callback(original, records, lambda: None)
        with self.assertRaisesRegex(search.CandidateRejected, "state 8;"):
            callback(SimpleNamespace(init_state_id=8), None, None, None, None,
                     None, None, 500, 42)
        self.assertEqual(records[0]["init_state_id"], 8)


if __name__ == "__main__":
    unittest.main()
