"""Run with the simulator Python: python tools/test_encoder_inputs.py. No simulator is launched."""
import unittest

import gymnasium as gym
import torch

from rover_envs.envs.navigation.learning.skrl.models import (
    CriticConv,
    GaussianPolicyConv,
    GaussianPolicyDepth,
    GaussianPolicyResnet,
)

ACTIONS = gym.spaces.Box(-1.0, 1.0, shape=(2,))


def encoder_input(model, observations, **states):
    received = []
    hook = model.encoder.register_forward_pre_hook(lambda _, args: received.append(args[0].detach()))
    model.compute({"observations": observations, **states})
    hook.remove()
    return received[0]


class EncoderInputTests(unittest.TestCase):
    def setUp(self):
        # 5 navigation inputs followed by a 4x4 heightmap.
        self.observations = torch.arange(21, dtype=torch.float32).repeat(2, 1)
        self.space = gym.spaces.Box(-100.0, 100.0, shape=(21,))

    def test_all_sliced_models_feed_only_encoder_terms_by_default(self):
        models = [
            GaussianPolicyConv(self.space, ACTIONS, "cpu", encoder_input_size=16, encoder_layers=[4]),
            CriticConv(self.space, ACTIONS, "cpu", mlp_input_size=5 + 2, encoder_input_size=16, encoder_layers=[4]),
            GaussianPolicyResnet(self.space, ACTIONS, "cpu"),
        ]
        extra = {"taken_actions": torch.zeros(2, 2)}
        for model in models:
            model.eval()
            # CriticConv concatenates actions after the encoder, so its direct inputs stay the 5 observations.
            model.mlp_input_size = 5
            self.assertTrue(torch.equal(encoder_input(model, self.observations, **extra), self.observations[:, 5:]),
                            type(model).__name__)

    def test_legacy_slice_reproduces_pre_fix_layout(self):
        model = GaussianPolicyConv(self.space, ACTIONS, "cpu", encoder_input_size=16, encoder_layers=[4],
                                   legacy_encoder_slice=True).eval()
        self.assertTrue(torch.equal(encoder_input(model, self.observations), self.observations[:, 4:-1]))

    def test_depth_models_reject_legacy_slice(self):
        with self.assertRaisesRegex(ValueError, "corrected encoder slice"):
            GaussianPolicyDepth(gym.spaces.Box(0.0, 1.0, shape=(4101,)), ACTIONS, "cpu", legacy_encoder_slice=True)


if __name__ == "__main__":
    unittest.main()
