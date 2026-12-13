"""Run with the simulator Python; these tests do not launch a simulator."""
import json
import tempfile
import unittest
from collections import deque
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from rover_envs.learning.validation import ValidationTrainer, wilson_interval


class ValidationTests(unittest.TestCase):
    def test_validation_does_not_record_transitions_or_update_and_restores_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            t = object.__new__(ValidationTrainer)
            row = dict(env_id=0, success=False, collision=True, timeout=False, far_from_target=False,
                       duration_s=1., path_length_m=2., initial_goal_distance_m=9., min_clearance_m=0.)
            t.metrics = NS(base=NS(max_episode_length=3), validation_rows=None, validation_seen=set(),
                           writer=Mock(), total=110)
            t.terrain = NS(validation_mode=False)
            t.agents = Mock(cfg=NS(random_timesteps=0))
            t.agents.act.return_value = (torch.ones(1, 2), {'mean_actions': torch.zeros(1, 2)})
            t.cfg = NS(timesteps=1000)
            t.interval = 100; t.interrupted = 3; t.log_dir = Path(directory)
            t.history = deque(maxlen=5); t.first_pair = 512; t.best_smoothed_success = -1.; t.pair_history = {}
            t.env = Mock(num_envs=1)
            t.env.reset.return_value = (torch.zeros(1, 2), {})
            def step(actions):
                self.assertTrue(torch.equal(actions, torch.zeros(1, 2)))
                self.assertTrue(t.terrain.validation_mode)
                t.metrics.validation_rows.append(row)
                t.metrics.validation_seen.add(0)
                return (torch.zeros(1, 2), None, None, None, {})
            t.env.step.side_effect = step
            before = torch.get_rng_state().clone()
            t.validate(59)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertFalse(t.terrain.validation_mode)
            self.assertIsNone(t.metrics.validation_rows)
            t.agents.record_transition.assert_not_called()
            t.agents.post_interaction.assert_not_called()
            t.agents.update.assert_not_called()
            self.assertEqual(t.next_validation, 210)
            t.metrics.writer.add_scalar.assert_any_call('Validation/Collision_rate_pct', 100., 60)
            self.assertEqual(len((Path(directory)/'validation_episodes.jsonl').read_text().splitlines()), 1)

    def test_rolling_success_saves_best_checkpoint_only_on_improvement(self):
        with tempfile.TemporaryDirectory() as directory:
            t = object.__new__(ValidationTrainer)
            outcomes = iter([True, False, True])
            t.metrics = NS(base=NS(max_episode_length=3), validation_rows=None, validation_seen=set(),
                           writer=Mock(), total=0)
            t.terrain = NS(validation_mode=False)
            t.agents = Mock(cfg=NS(random_timesteps=0), experiment_dir=directory)
            t.agents.act.return_value = (torch.ones(1, 2), {'mean_actions': torch.zeros(1, 2)})
            t.cfg = NS(timesteps=1000)
            t.interval = 1; t.interrupted = 0; t.log_dir = Path(directory)
            t.history = deque(maxlen=2); t.first_pair = 7; t.best_smoothed_success = -1.; t.pair_history = {}
            t.env = Mock(num_envs=1)
            t.env.reset.return_value = (torch.zeros(1, 2), {})
            def step(actions):
                t.metrics.validation_rows.append(dict(
                    env_id=0, success=next(outcomes), collision=False, timeout=False, far_from_target=False,
                    duration_s=1., path_length_m=2., initial_goal_distance_m=9., min_clearance_m=0.))
                t.metrics.validation_seen.add(0)
                return (torch.zeros(1, 2), None, None, None, {})
            t.env.step.side_effect = step
            t.validate(0)
            t.agents.save.assert_not_called()  # window not yet full
            t.validate(1)
            t.agents.save.assert_called_once_with(str(Path(directory) / 'checkpoints' / 'best_validation_agent.pt'))
            t.metrics.writer.add_scalar.assert_any_call('Validation_smoothed/Success_rate_pct', 50., 2)
            t.validate(2)  # rolling mean stays 50%: no new save
            self.assertEqual(t.agents.save.call_count, 1)
            lines = (Path(directory)/'validation_episodes.jsonl').read_text().splitlines()
            pair_ids = [json.loads(line)['pair_id'] for line in lines]
            self.assertEqual(pair_ids, [7, 7, 7])
            pairs = (Path(directory) / 'validation_pairs.csv').read_text().splitlines()
            self.assertEqual(pairs[1].split(',')[-2:], ['?S', 'S?S'])  # last 2 checks, all checks
            t.metrics.writer.add_scalar.assert_any_call('Validation/Pairs_never_solved_recent', 0, 3)
            t.metrics.writer.add_scalar.assert_any_call('Validation/Pairs_always_solved_recent', 0, 3)

    def test_wilson_interval(self):
        low, high = wilson_interval(32, 64)
        self.assertAlmostEqual(low, 38.1, places=1)
        self.assertAlmostEqual(high, 61.9, places=1)
        self.assertEqual(wilson_interval(0, 0), (0.0, 100.0))
        self.assertEqual(wilson_interval(64, 64)[1], 100.0)

    def test_metrics_validation_excludes_repeated_episodes_and_training_window(self):
        from test_episode_metrics import Scene
        from test_trajectory import FakeEnv
        from rover_envs.utils.episode_metrics import EpisodeMetrics
        with tempfile.TemporaryDirectory() as directory:
            env=FakeEnv(); env.scene=Scene(env.scene)
            env.scene.terrain=NS(_terrainManager=NS(rock_mask=np.zeros((160,160), dtype=bool),
                _heightmap_manager=NS(min_x=0.,min_y=0.,resolution_in_m=1.)))
            metrics=EpisodeMetrics(env,directory)
            metrics.validation_rows=[]
            metrics.reset(); metrics.step(None); metrics.step(None)
            self.assertEqual(len(metrics.validation_rows),1)
            self.assertEqual(metrics.total,0)
            self.assertEqual(metrics.global_step,0)
            self.assertEqual(len(metrics.window),0)
            metrics.validation_rows=None
            metrics.reset(); metrics.step(None)
            self.assertEqual(metrics.total,1)
            self.assertEqual(metrics.global_step,1)
            metrics.close()

if __name__ == '__main__':
    unittest.main()
