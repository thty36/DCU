import sys
import unittest
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/dcu_protocol_benchmark'))
from c01_wrist_expert_lora import pack_wrist_delta
from phase_windows import partition_wrist_expert_windows


class WristExpertTests(unittest.TestCase):
    def test_partition_covers_interleaved_episodes_and_incomplete_landmarks(self):
        episodes = np.tile([1, 2], 70)
        frames = np.repeat(np.arange(70), 2)
        records = [{'episode': 1, 'first_close': 35, 'lift_proxy': 40, 'release_proxy': 50},
                   {'episode': 2, 'first_close': None, 'lift_proxy': None, 'release_proxy': None}]
        masks, details = partition_wrist_expert_windows(episodes, frames, records)

        np.testing.assert_array_equal(sum(mask.astype(int) for mask in masks.values()), np.ones(len(frames)))
        self.assertEqual(details[0]['phase_counts'], {'early_approach':15, 'grasp':25, 'transport':11, 'post_release':19})
        self.assertEqual(frames[episodes == 1][masks['post_release'][episodes == 1]][0], 51)
        self.assertEqual(details[1]['phase_counts'], {'early_approach':70, 'grasp':0, 'transport':0, 'post_release':0})

    def test_cat_merges_only_the_adapted_layer_and_preserves_effective_scaling(self):
        torch.manual_seed(42)
        trainable = 'model.action_out_proj'
        fixed = 'model.state_proj'

        def pair(name, rank):
            prefix = f'base_model.model.{name}.lora_'
            return {prefix+'A.weight':torch.randn(rank,4), prefix+'B.weight':torch.randn(5,rank)}

        parent = {**pair(trainable,128), **pair(fixed,128)}
        residual = pair(trainable,8)
        base_config = {'peft_type':'LORA','r':128,'lora_alpha':64}
        residual_config = {'peft_type':'LORA','r':8,'lora_alpha':12}
        merged, config = pack_wrist_delta(parent,base_config,residual,residual_config)
        self.assertEqual(config['rank_pattern'],{trainable:136})
        self.assertEqual(config['alpha_pattern'],{trainable:136})

        def delta(weights, layer):
            prefix = f'base_model.model.{layer}.lora_'
            return weights[prefix+'B.weight'] @ weights[prefix+'A.weight']

        torch.testing.assert_close(delta(merged,trainable),delta(parent,trainable)*.5+delta(residual,trainable)*1.5,
                                   atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(delta(merged,fixed),delta(parent,fixed)*.5)

    def test_pack_rejects_a_residual_on_the_robot_state_projector(self):
        prefix = 'base_model.model.model.state_proj.lora_'
        tensors = {prefix+'A.weight':torch.zeros(8,4), prefix+'B.weight':torch.zeros(5,8)}
        config = {'peft_type':'LORA','r':8,'lora_alpha':8}
        with self.assertRaisesRegex(ValueError,'Action Expert'):
            pack_wrist_delta(tensors,config,tensors,config)
