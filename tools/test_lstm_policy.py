"""Run with the simulator Python: python tools/test_lstm_policy.py."""
import unittest

import gymnasium as gym
import torch
from skrl.memories.torch import RandomMemory

from rover_envs.envs.navigation.learning.skrl.models import GaussianPolicyDepthLSTM, ValueNetworkDepthLSTM
from rover_envs.learning.agents.skrl import RecurrentPPO

OBSERVATION_SPACE = gym.spaces.Box(0.0, 1.0, shape=(4101,))
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, shape=(2,))


class LSTMPolicyTests(unittest.TestCase):
    def test_update_sequences_match_rollout_steps(self):
        """Batched update mode reproduces step-by-step rollout outputs, including mid-sequence resets."""
        torch.manual_seed(0)
        envs, steps, length = 3, 8, 4
        actor = GaussianPolicyDepthLSTM(OBSERVATION_SPACE, ACTION_SPACE, "cpu", num_envs=envs, sequence_length=length)
        observations = torch.rand(steps, envs, 4101)
        done = torch.zeros(steps, envs, dtype=torch.bool)
        done[1, 0] = done[5, 2] = done[3, 1] = True  # inside a sequence, and at a sequence end

        actor.eval()
        size = actor.get_specification()["rnn"]["sizes"][0]
        state = [torch.zeros(size), torch.zeros(size)]
        stored, expected = [], []
        with torch.no_grad():
            for t in range(steps):
                stored.append([s.clone() for s in state])
                actions, outputs = actor.compute({"observations": observations[t], "rnn": state})
                expected.append(actions)
                state = [s.clone() for s in outputs["rnn"]]
                for s in state:
                    s[:, done[t]] = 0

        # skrl's sequential sampling order: every step of env 0, then env 1, ...
        order = lambda x: x.transpose(0, 1).reshape(envs * steps, *x.shape[2:])
        rnn = [order(torch.stack([s[i][0] for s in stored])).unsqueeze(0) for i in range(2)]
        actor.train()
        with torch.no_grad():
            actions, _ = actor.compute({"observations": order(observations), "rnn": rnn,
                                        "terminated": order(done).unsqueeze(-1), "truncated": None})
        torch.testing.assert_close(actions, order(torch.stack(expected)))

    def test_skrl_sequences_stay_within_one_env(self):
        """With num_envs divisible by mini_batches, no sampled sequence spans two envs."""
        envs, rollouts, mini_batches, length = 8, 6, 4, 3
        memory = RandomMemory(memory_size=rollouts, num_envs=envs, device="cpu")
        memory.create_tensor(name="id", size=2, dtype=torch.float32)
        for t in range(rollouts):
            memory.add_samples(id=torch.stack([torch.full((envs,), float(t)), torch.arange(envs).float()], dim=1))
        for (batch,) in memory.sample_all(names=["id"], mini_batches=mini_batches, sequence_length=length):
            for sequence in batch.view(-1, length, 2):
                self.assertEqual(len(set(sequence[:, 1].tolist())), 1)
                self.assertEqual(sequence[:, 0].tolist(), list(range(int(sequence[0, 0]), int(sequence[0, 0]) + length)))

    def test_value_network_shapes_and_gradients(self):
        critic = ValueNetworkDepthLSTM(OBSERVATION_SPACE, ACTION_SPACE, "cpu", num_envs=2)
        size = critic.get_specification()["rnn"]["sizes"][0]
        critic.eval()
        values, outputs = critic.compute({"observations": torch.rand(2, 4101),
                                          "rnn": [torch.zeros(size), torch.zeros(size)]})
        self.assertEqual(values.shape, (2, 1))
        self.assertEqual(outputs["rnn"][0].shape, size)
        values.sum().backward()
        self.assertGreater(critic.core.encoder[1].weight.grad.abs().sum().item(), 0)

    def test_evaluation_carries_policy_state_and_resets_finished_episodes(self):
        envs = 2
        models = {"policy": GaussianPolicyDepthLSTM(OBSERVATION_SPACE, ACTION_SPACE, "cpu", num_envs=envs),
                  "value": ValueNetworkDepthLSTM(OBSERVATION_SPACE, ACTION_SPACE, "cpu", num_envs=envs)}
        agent = RecurrentPPO(models=models, memory=RandomMemory(memory_size=20, num_envs=envs, device="cpu"),
                             observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE, device="cpu")
        agent.init()
        agent.enable_training_mode(False)
        observations = torch.rand(envs, 4101)
        with torch.no_grad():
            actions, _ = agent.act(observations, None, timestep=0, timesteps=1)
            agent.record_transition(observations=observations, states=None, actions=actions,
                                    rewards=torch.zeros(envs, 1), next_observations=observations, next_states=None,
                                    terminated=torch.tensor([[True], [False]]), truncated=torch.tensor([[False], [False]]),
                                    infos={}, timestep=0, timesteps=1)
        hidden = agent._rnn_initial_states["policy"][0]
        self.assertTrue(torch.all(hidden[:, 0] == 0))
        self.assertTrue(torch.any(hidden[:, 1] != 0))


if __name__ == "__main__":
    unittest.main()
