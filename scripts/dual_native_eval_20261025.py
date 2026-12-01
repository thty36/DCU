"""Evaluate one fixed initial state using the unchanged course-native model path."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import types


def main():
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from lerobot.envs.libero import LiberoEnv
    import lerobot.scripts.lerobot_eval as evaluator

    root = Path(os.environ['DCU_DUAL_ROOT']).resolve()
    output = Path(os.environ['DCU_NATIVE_EVAL_OUT']).resolve()
    assert output.is_relative_to(root) and not output.exists()
    output.mkdir(parents=True)
    source = Path(os.environ['DCU_NATIVE_EVAL_SOURCE']).resolve()
    expected_sha = os.environ['DCU_NATIVE_EVAL_SHA']
    assert hashlib.sha256((source / 'adapter_model.safetensors').read_bytes()).hexdigest() == expected_sha
    initial_state = int(os.environ['DCU_NATIVE_INIT_ID'])
    action_steps = int(os.environ['DCU_NATIVE_ACTION_STEPS'])
    assert 0 <= initial_state < 20 and action_steps in (10, 50)
    package = Path(next(iter(importlib.util.find_spec('lerobot').submodule_search_locations)))
    manifest = json.loads(Path(__file__).with_name('dual_runtime_manifest_20261025.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((package / name).read_bytes()).hexdigest() == digest, name
    audit = {'source': str(source), 'adapter_sha256': expected_sha,
             'initial_state_id': initial_state, 'n_action_steps': action_steps,
             'chunk_size': 50, 'policy_seed': 42, 'native_runtime': True,
             'per_episode_policy_rng_reset': True, 'initial_resets': []}

    def save():
        (output / 'load_and_environment_audit.json').write_text(json.dumps(audit, indent=2))

    original_init, original_reset = LiberoEnv.__init__, LiberoEnv.reset

    def fixed_initial_state(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.init_state_id = initial_state

    def audited_reset(self, *args, **kwargs):
        used_id = self.init_state_id
        result = original_reset(self, *args, **kwargs)
        obs = result[0]
        audit['initial_resets'].append({
            'initial_state_id': used_id,
            'model_body_pos_sha256': hashlib.sha256(self._env.sim.model.body_pos.tobytes()).hexdigest(),
            'sim_state_sha256': hashlib.sha256(self._env.get_sim_state().tobytes()).hexdigest(),
            'camera_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in obs['pixels'].items()},
        })
        save()
        return result

    LiberoEnv.__init__, LiberoEnv.reset = fixed_initial_state, audited_reset
    original_make = evaluator.make_policy

    def audited_make(cfg, *args, **kwargs):
        assert Path(cfg.pretrained_path).resolve() == source
        assert cfg.n_action_steps == action_steps and cfg.chunk_size == 50
        policy = original_make(cfg, *args, **kwargs)
        expected = load_file(str(source / 'adapter_model.safetensors'))
        actual = get_peft_model_state_dict(policy)
        assert set(actual) == set(expected) and len(actual) == 74
        assert all(torch.equal(x.detach().cpu(), expected[k]) for k, x in actual.items())
        original_policy_reset = policy.reset

        def seeded_reset(self):
            np.random.seed(42)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            return original_policy_reset()

        policy.reset = types.MethodType(seeded_reset, policy)
        audit.update(loaded_tensors=74, max_load_error=0.0)
        save()
        return policy

    evaluator.make_policy = audited_make
    evaluator.main()
    info = json.loads((output / 'eval_info.json').read_text())
    assert info['overall']['n_episodes'] == 1 and audit['loaded_tensors'] == 74
    assert audit['initial_resets'][0]['initial_state_id'] == initial_state
    assert hashlib.sha256((source / 'adapter_model.safetensors').read_bytes()).hexdigest() == expected_sha
    audit['completed'] = True
    save()


if __name__ == '__main__':
    main()
