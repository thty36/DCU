"""Prevent mixing models or skipping initial states when recovering evaluations."""
import copy
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_libero_faults import read_resume_report
import eval_libero_faults as evaluator


class EvaluationResumeTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {"policy_path": "model-A", "device": "cuda", "episodes_per_scenario": 20,
                         "max_steps": 500, "policy_seed": 42, "suite": "libero_10", "task_id": 9,
                         "control_mode": "relative", "init_state_ids": list(range(20)),
                         "n_action_steps": 10, "chunk_size": 50}
        self.report = {"metadata": self.metadata, "per_episode": {"clean": [True, False]},
                       "episode_details": {"clean": [{"init_state_id": 0, "success": True},
                                                        {"init_state_id": 1, "success": False}]}}

    def load(self, report, expected=None):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            assert Path(directory).resolve().is_relative_to(temporary_root.resolve())
            path = Path(directory) / "partial.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            return read_resume_report(path, expected or self.metadata, {"clean"})

    def test_preserves_completed_episodes(self):
        self.assertEqual(self.load(self.report)["per_episode"]["clean"], [True, False])

    def test_rejects_different_model_or_action_horizon(self):
        for key, value in (("policy_path", "model-B"), ("n_action_steps", 50)):
            expected = {**self.metadata, key: value}
            with self.assertRaises(ValueError):
                self.load(self.report, expected)

    def test_resume_cannot_mix_native_environment_lifecycles(self):
        self.load(self.report, {**self.metadata, "environment_lifecycle": "shared_native_hard_reset"})
        fresh={**self.metadata, "environment_lifecycle": "fresh_native_per_episode"}
        with self.assertRaisesRegex(ValueError,"environment lifecycle"):
            self.load(self.report,fresh)
        report=copy.deepcopy(self.report)
        report["metadata"]["environment_lifecycle"]="fresh_native_per_episode"
        self.load(report,fresh)
        with self.assertRaisesRegex(ValueError,"environment lifecycle"):
            self.load(report,self.metadata)

    def test_legacy_reports_only_resume_with_ten_integration_steps(self):
        self.load(self.report, {**self.metadata, "num_inference_steps": 10})
        with self.assertRaises(ValueError):
            self.load(self.report, {**self.metadata, "num_inference_steps": 1})

    def test_new_reports_preserve_integration_step_setting(self):
        report = copy.deepcopy(self.report)
        report["metadata"]["num_inference_steps"] = 1
        self.load(report, {**self.metadata, "num_inference_steps": 1})
        with self.assertRaises(ValueError):
            self.load(report, {**self.metadata, "num_inference_steps": 10})

    def test_rejects_skipped_initial_state(self):
        report = copy.deepcopy(self.report)
        report["episode_details"]["clean"][1]["init_state_id"] = 2
        with self.assertRaises(ValueError):
            self.load(report)

    def test_cannot_resume_with_different_health_policy(self):
        health = {"type": "initial_frame_health_mask", "version": 1, "source_sha256": "fixture"}
        with self.assertRaises(ValueError):
            self.load(self.report, {**self.metadata, "camera_health": health})
        report = copy.deepcopy(self.report)
        report["metadata"]["camera_health"] = health
        self.load(report, {**self.metadata, "camera_health": health})
        with self.assertRaises(ValueError):
            self.load(report)

    def test_cannot_resume_with_different_fault_adapter_or_schedule(self):
        selection = {"fault_adapter_sha256": "head-a", "fault_inference_steps": 1}
        report = copy.deepcopy(self.report)
        report["metadata"]["adapter_selection"] = selection
        self.load(report, {**self.metadata, "adapter_selection": selection})
        for changed in (None, {**selection, "fault_adapter_sha256": "head-b"},
                        {**selection, "fault_inference_steps": 10}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.load(report, {**self.metadata, "adapter_selection": changed})

    def test_cannot_resume_with_different_grasp_phase_feedback(self):
        phase = {"transport_action_steps":10,"hold_frames":8}
        report = copy.deepcopy(self.report)
        report["metadata"]["grasp_phase_feedback"] = phase
        self.load(report,{**self.metadata,"grasp_phase_feedback":phase})
        for changed in (None,{**phase,"hold_frames":12}):
            with self.assertRaises(ValueError):
                self.load(report,{**self.metadata,"grasp_phase_feedback":changed})

    def test_cannot_resume_after_flow_integrator_changes(self):
        report = copy.deepcopy(self.report)
        report["metadata"]["flow_matching_source_sha256"] = "original"
        self.load(report, {**self.metadata, "flow_matching_source_sha256": "original"})
        with self.assertRaises(ValueError):
            self.load(report, {**self.metadata, "flow_matching_source_sha256": "changed"})

    def test_scenario_order_requires_a_full_permutation_and_is_bound_on_resume(self):
        order = ["image", "image2", "clean"]
        with mock.patch.object(sys, "argv", ["eval", "--scenario-order", *order]):
            self.assertEqual(evaluator.parse_args().scenario_order, order)
        for options in (["--scenario-order", "image", "image", "clean"],
                        ["--scenario", "image", "--scenario-order", *order]):
            with mock.patch.object(sys, "argv", ["eval", *options]), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                evaluator.parse_args()
        report = copy.deepcopy(self.report)
        report["metadata"]["scenario_order"] = order
        self.load(report, {**self.metadata, "scenario_order": order})
        with self.assertRaises(ValueError):
            self.load(report, {**self.metadata, "scenario_order": ["clean", "image", "image2"]})

    def test_phase_changes_interval_before_flush_and_resets_without_extra_controls(self):
        import torch
        from grasp_phase_feedback import GraspPhaseFeedback

        class Policy:
            def __init__(self):
                self.config = SimpleNamespace(num_steps=10,n_action_steps=3)
                self.selected_intervals,self.flushed_intervals = [],[]
                self.resets = 0
            def reset(self):
                self.resets += 1
            def select_action(self,batch):
                self.selected_intervals.append(self.config.n_action_steps)
                return torch.tensor([[0.,0.,0.,0.,0.,0.,1.]])
            def flush_actions(self):
                self.flushed_intervals.append(self.config.n_action_steps)

        class Environment:
            task_description = "original instruction"
            def __init__(self):
                self.resets = 0
            def reset(self,seed):
                self.steps = 0
                self.resets += 1
                return {},{}
            def step(self,action):
                self.steps += 1
                return {},0.,False,self.steps==2,{"is_success":False}

        policy,env = Policy(),Environment()
        phase = GraspPhaseFeedback(transport_action_steps=10,hold_frames=1)
        stepper = SimpleNamespace(observation=lambda batch:batch)
        with mock.patch.object(evaluator,"preprocess_observation",side_effect=lambda _: {
                "observation.state":torch.tensor([[0.,0.,0.,0.,0.,0.,.015,-.015]])}), \
                mock.patch.object(evaluator.torch.cuda,"is_available",return_value=False):
            for _ in range(2):
                result = evaluator.run_episode(env,policy,lambda batch:batch,lambda action:action,
                    stepper,None,None,2,42,phase_feedback=phase)
                self.assertEqual(result,(False,2))
                self.assertEqual(env.steps,2)
                self.assertEqual(policy.config.n_action_steps,3)
                self.assertEqual(phase.event["control_step"],0)
        self.assertEqual(policy.selected_intervals,[3,10,3,10])
        self.assertEqual(policy.flushed_intervals,[10,10])
        self.assertEqual((policy.resets,env.resets),(2,2))

    def test_rejects_inconsistent_outcomes(self):
        report = copy.deepcopy(self.report)
        report["episode_details"]["clean"][0]["success"] = False
        with self.assertRaises(ValueError):
            self.load(report)

    def test_cannot_resume_with_different_action_sampler(self):
        sampler = {"type": "action_chunk_sampling", "mode": "zero", "samples": 1}
        with self.assertRaises(ValueError):
            self.load(self.report, {**self.metadata, "action_sampling": sampler})
        report = copy.deepcopy(self.report)
        report["metadata"]["action_sampling"] = sampler
        self.load(report, {**self.metadata, "action_sampling": sampler})
        with self.assertRaises(ValueError):
            self.load(report)

    def test_cannot_resume_with_different_grasp_recovery(self):
        config = {"type": "empty_grasp_open_replan", "finger_gap_m": 0.01}
        with self.assertRaises(ValueError):
            self.load(self.report, {**self.metadata, "grasp_recovery": config})
        report = copy.deepcopy(self.report)
        report["metadata"]["grasp_recovery"] = config
        self.load(report, {**self.metadata, "grasp_recovery": config})

    def test_cannot_resume_with_different_gripper_hysteresis(self):
        config = {"type": "physical_gripper_hysteresis", "close_threshold": .25, "open_threshold": -.1}
        with self.assertRaises(ValueError):
            self.load(self.report, {**self.metadata, "gripper_hysteresis": config})
        report = copy.deepcopy(self.report)
        report["metadata"]["gripper_hysteresis"] = config
        self.load(report, {**self.metadata, "gripper_hysteresis": config})
        with self.assertRaises(ValueError):
            self.load(report, {**self.metadata, "gripper_hysteresis": {**config, "close_threshold": .5}})

    def test_recorded_source_and_weights_cannot_change_during_resume(self):
        for key in ("evaluation_script_sha256", "adapter_sha256"):
            report = copy.deepcopy(self.report)
            report["metadata"][key] = "original"
            self.load(report, {**self.metadata, key: "original"})
            with self.assertRaises(ValueError):
                self.load(report, {**self.metadata, key: "changed"})

    def test_retry_sampler_is_restored_between_episodes_and_on_exception(self):
        policy = SimpleNamespace(config=SimpleNamespace(num_steps=10))
        def fake_episode(*args):
            policy.config.num_steps = 1
            return True, 250
        with mock.patch.object(evaluator, "_run_episode", side_effect=fake_episode):
            self.assertEqual(evaluator.run_episode(None, policy, None, None, None, None, None, 500, 42), (True, 250))
        self.assertEqual(policy.config.num_steps, 10)
        def broken_episode(*args):
            policy.config.num_steps = 1
            raise RuntimeError("fixture")
        with mock.patch.object(evaluator, "_run_episode", side_effect=broken_episode):
            with self.assertRaises(RuntimeError):
                evaluator.run_episode(None, policy, None, None, None, None, None, 500, 42)
        self.assertEqual(policy.config.num_steps, 10)

    def test_router_execution_interval_is_restored_even_on_exception(self):
        policy = SimpleNamespace(config=SimpleNamespace(num_steps=10, n_action_steps=5))
        def fault_routed_episode(*args):
            policy.config.num_steps = 1
            policy.config.n_action_steps = 10
            raise RuntimeError("fixture")
        with mock.patch.object(evaluator, "_run_episode", side_effect=fault_routed_episode):
            with self.assertRaises(RuntimeError):
                evaluator.run_episode(None, policy, None, None, None, None, None, 500, 42)
        self.assertEqual(policy.config.num_steps, 10)
        self.assertEqual(policy.config.n_action_steps, 5)
        def successful_routed_episode(*args):
            policy.config.num_steps = 1
            policy.config.n_action_steps = 10
            return True, 250
        with mock.patch.object(evaluator, "_run_episode", side_effect=successful_routed_episode):
            self.assertEqual(evaluator.run_episode(None, policy, None, None, None, None, None, 500, 42), (True, 250))
        self.assertEqual(policy.config.num_steps, 10)
        self.assertEqual(policy.config.n_action_steps, 5)


if __name__ == "__main__":
    unittest.main()
