"""Run with the simulator Python: python tools/test_shaped_rewards.py. No simulator is launched."""
import unittest
from types import SimpleNamespace as NS

import importlib.util
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from rover_envs.utils.obstacle_pairs import geodesic_fields

# Load rewards.py alone: importing the navigation mdp package pulls in terrain configs that
# need a running Isaac Sim app.
_spec = importlib.util.spec_from_file_location(
    "nav_rewards", Path(__file__).parents[1] / "rover_envs/envs/navigation/mdp/rewards.py")
rewards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rewards)
distance_to_target_reward = rewards.distance_to_target_reward
geodesic_distance_to_goal = rewards.geodesic_distance_to_goal
geodesic_distance_to_target_reward = rewards.geodesic_distance_to_target_reward
rock_proximity_penalty = rewards.rock_proximity_penalty


class SceneDict(NS):
    def __getitem__(self, key):
        return getattr(self, key)


class FakeEnv:
    """Wall at x = 15 m (rows 40-80 of a 0.25 m grid); goal just east of it."""

    def __init__(self, rover_xy):
        free = np.ones((120, 120), dtype=bool)
        free[40:80, 60] = False
        goal = np.array([17.6, 15.1])
        fields, origins = geodesic_fields(free, .25, 0., 0., goal[None], half_width=13.)
        rocks = ~free
        self.device = "cpu"
        self.max_episode_length = 10
        xy = torch.tensor(rover_xy, dtype=torch.float32)
        self.scene = SceneDict(robot=NS(data=NS(root_pos_w=torch.cat([xy, torch.zeros(len(xy), 1)], dim=1))), terrain=NS(
            geodesic_fields=torch.as_tensor(fields), geodesic_origins=torch.as_tensor(origins),
            geodesic_resolution=.25, obstacle_pair_indices=torch.zeros(len(xy), dtype=torch.long),
            rock_distance=torch.as_tensor(distance_transform_edt(~rocks) * .25, dtype=torch.float32),
            rock_distance_origin=(0., 0.), rock_distance_resolution=.25))
        command = torch.zeros(len(xy), 4)
        command[:, :2] = torch.as_tensor(goal) - xy  # world frame is fine for a distance
        self.command_manager = NS(get_command=lambda name: command)


class ShapedRewardTests(unittest.TestCase):
    def test_geodesic_exceeds_straight_line_behind_wall_only(self):
        env = FakeEnv([[14.0, 15.1], [20.0, 15.1]])
        geodesic = geodesic_distance_to_goal(env, "target_pose")
        euclidean = torch.norm(env.command_manager.get_command("")[:, :2], dim=-1)
        self.assertGreater(geodesic[0].item(), euclidean[0].item() + 5)
        self.assertLess(abs(geodesic[1].item() - euclidean[1].item()), .3)

    def test_detour_increases_geodesic_reward_but_not_euclidean(self):
        # Straight at the wall vs. walking to its southern end: the end is farther in a straight
        # line but closer along the path the rover must actually take.
        env = FakeEnv([[13.0, 15.1], [14.5, 9.0]])
        geodesic = geodesic_distance_to_target_reward(env, "target_pose")
        euclidean = distance_to_target_reward(env, "target_pose")
        self.assertGreater(geodesic[1], geodesic[0])
        self.assertLess(euclidean[1], euclidean[0])

    def test_rock_proximity_ramps_from_margin_to_footprint(self):
        # Wall face at x = 15.0 m; distances 2.0, 1.0 and 0.5 m from the rock pixels.
        env = FakeEnv([[13.0, 15.1], [14.0, 15.1], [14.5, 15.1]])
        penalty = rock_proximity_penalty(env, footprint_radius=.8, margin=.3) * env.max_episode_length
        self.assertEqual(penalty[0].item(), 0.)
        self.assertGreater(penalty[1].item(), 0.)
        self.assertLess(penalty[1].item(), 1.)
        self.assertEqual(penalty[2].item(), 1.)


if __name__ == "__main__":
    unittest.main()
