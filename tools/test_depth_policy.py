"""Run with the simulator Python: python tools/test_depth_policy.py."""
import unittest

import gymnasium as gym
import torch

from rover_envs.envs.navigation.learning.skrl.models import GaussianPolicyDepth, ValueNetworkDepth


class DepthPolicyTests(unittest.TestCase):
    def test_depth_affects_actions_and_receives_gradients(self):
        torch.manual_seed(42)
        observation_space = gym.spaces.Box(0.0, 1.0, shape=(4101,))
        action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,))
        observations = torch.zeros(2, 4101)
        observations[1, 5:] = 1.0
        actor = GaussianPolicyDepth(observation_space, action_space, "cpu")
        received = []
        hook = actor.encoder.register_forward_pre_hook(lambda _, args: received.append(args[0].detach()))
        actions, _ = actor.compute({"observations": observations})
        hook.remove()
        self.assertTrue(torch.equal(received[0], observations[:, 5:]))
        self.assertFalse(torch.allclose(actions[0], actions[1]))
        actions.sum().backward()
        self.assertGreater(actor.encoder[1].weight.grad.abs().sum().item(), 0)
        critic = ValueNetworkDepth(observation_space, action_space, "cpu")
        values, _ = critic.compute({"observations": observations})
        self.assertEqual(values.shape, (2, 1))
        self.assertTrue(torch.isfinite(values).all())
        self.assertFalse(torch.allclose(values[0], values[1]))

    def test_wrong_image_size_rejected(self):
        with self.assertRaisesRegex(ValueError, "64x64"):
            GaussianPolicyDepth(gym.spaces.Box(0.0, 1.0, shape=(105,)),
                                gym.spaces.Box(-1.0, 1.0, shape=(2,)), "cpu")


if __name__ == "__main__":
    unittest.main()
