"""Diagnostic probes must preserve actual IDs and never fabricate untested cases."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hard_probe",ROOT / "tmp/probe_normal_hard_cases_20261023.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class HardCaseProbeTests(unittest.TestCase):
    def check_run(self, failures):
        env = SimpleNamespace(init_state_id=0)
        recovery = SimpleNamespace(summary=lambda:{"retries":0})
        observed,records,saves = [],[],[]
        policy = object()

        def episode(actual_env,actual_policy,pre,post,stepper,camera,mode,max_steps,seed,path,controller,gripper):
            self.assertIs(actual_policy,policy)
            self.assertEqual((camera,mode,max_steps,seed,gripper),(None,None,500,42,None))
            initial = actual_env.init_state_id
            observed.append(initial)
            actual_env.init_state_id += 1  # Real LIBERO reset increments the public counter.
            return initial not in failures,200+initial

        passed = probe.run_cases(env,policy,None,None,None,[8,10],recovery,episode,
                                 lambda:saves.append(len(records)),records,Path("unused"))
        return passed,observed,records,saves

    def test_records_actual_requested_ids_despite_reset_increment(self):
        passed,observed,records,saves = self.check_run(set())
        self.assertTrue(passed)
        self.assertEqual(observed,[8,10])
        self.assertEqual([row["init_state_id"] for row in records],[8,10])
        self.assertEqual([row["steps"] for row in records],[208,210])
        self.assertEqual(saves,[1,2])

    def test_first_failure_stops_without_inventing_other_outcomes(self):
        passed,observed,records,saves = self.check_run({8})
        self.assertFalse(passed)
        self.assertEqual(observed,[8])
        self.assertEqual(len(records),1)
        self.assertIs(records[0]["success"],False)
        self.assertEqual(saves,[1])


if __name__=="__main__":
    unittest.main()
