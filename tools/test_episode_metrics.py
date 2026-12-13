import csv
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

import gymnasium as gym
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from test_trajectory import FakeEnv
from rover_envs.utils.episode_metrics import EpisodeMetrics, summarize


class Scene(dict):
    pass


def flat_terrain(rocks=None, **extra):
    rocks = np.zeros((160, 160), dtype=bool) if rocks is None else rocks
    return NS(_terrainManager=NS(rock_mask=rocks, _heightmap_manager=NS(min_x=0., min_y=0., resolution_in_m=1.)), **extra)


class ScriptedEnv(gym.Env):
    """One rover following ``poses`` (x, y, heading); the last pose ends the episode with ``end_terms``."""

    num_envs = 1
    step_dt = 1.0

    def __init__(self, poses, end_terms, goal=(10., 0.), terrain=None, reward_sums=None):
        self.poses = poses
        self.robot = NS(data=NS(root_link_pos_w=np.zeros((1, 3)), heading_w=np.zeros(1)))
        self.scene = Scene(robot=self.robot)
        self.scene.terrain = terrain or flat_terrain()
        self.command = NS(pos_command_w=np.array([[*goal, 0.]]), heading_command_w=np.array([0.]))
        self.command_manager = NS(get_term=lambda name: self.command)
        self.end_terms = end_terms
        self.termination_manager = NS(active_terms=list(end_terms),
                                      get_term=lambda name: np.array([self.end_terms[name]]),
                                      get_term_cfg=lambda name: NS(params={"threshold": .5}))
        if reward_sums is not None:
            self.reward_manager = NS(_episode_sums={k: np.array([v]) for k, v in reward_sums.items()})
        self.t = 0

    def _set(self, pose):
        self.robot.data.root_link_pos_w[0, :2] = pose[:2]
        self.robot.data.heading_w[0] = pose[2]

    def _reset_idx(self, ids):
        self._set((50., 50., 0.))  # teleport: must never count as travel

    def reset(self, **kwargs):
        self.t = 0
        self._set(self.poses[0])
        return {}, {}

    def step(self, action):
        self.t += 1
        self._set(self.poses[self.t])
        if self.t == len(self.poses) - 1:
            self._reset_idx(np.array([0]))
        return {}, 0., False, False, {}


def run(env, directory, actions=None):
    metrics = EpisodeMetrics(env, directory)
    metrics.reset()
    for t in range(len(env.poses) - 1):
        metrics.step(None if actions is None else np.array([actions[t]]))
    metrics.close()
    return metrics.window[0]


class EpisodeMetricsTests(unittest.TestCase):
    def test_window_rates_and_success_only_time(self):
        rows = deque(maxlen=2)
        def row(success, collision, duration):
            return dict(success=success, collision=collision, timeout=False, far_from_target=False,
                        duration_s=duration, path_length_m=12., initial_goal_distance_m=9., shortest_path_m=10.,
                        min_footprint_clearance_m=.3)
        rows.append(row(False, True, 100))
        rows.append(row(True, False, 10))
        rows.append(row(False, True, 20))
        s = summarize(rows)
        self.assertEqual(s['Success_rate_pct'], 50.)
        self.assertEqual(s['Collision_rate_pct'], 50.)
        self.assertEqual(s['Success_time_to_goal_s_mean'], 10.)
        self.assertEqual(s['Success_extra_path_vs_shortest_m_mean'], 2.)
        self.assertEqual(s['Near_miss_rate_pct'], 0.)
        self.assertNotIn('Success_time_to_goal_s_mean', summarize([row(False, True, 5)]))

    def test_pre_reset_path_no_teleport_or_unfinished_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            env = FakeEnv()
            env.scene = Scene(env.scene)
            rocks = np.zeros((160, 160), dtype=bool); rocks[0, 10] = True
            env.scene.terrain = flat_terrain(rocks)
            recorder = EpisodeMetrics(env, directory)
            recorder.reset(); recorder.step(None)
            self.assertEqual(recorder.total, 1)
            row = recorder.window[0]
            self.assertEqual(row['path_length_m'], 5.)
            self.assertEqual(row['duration_s'], .2)
            self.assertTrue(row['collision'])
            self.assertEqual(recorder.length[0], 0.)
            self.assertAlmostEqual(row['min_rock_distance_m'], np.hypot(7, 4))  # at (3, 4), rock pixel (10, 0)
            self.assertLess(row['min_footprint_clearance_m'], row['min_rock_distance_m'] - .4)
            recorder.close()
            ea = EventAccumulator(directory); ea.Reload()
            self.assertEqual(ea.Scalars('Navigation/Collision_rate_pct')[0].value, 100.)
            self.assertEqual(ea.Scalars('Navigation/Completed_episodes')[0].value, 1.)

    def test_timeout_at_goal_with_bad_heading_and_behaviour(self):
        # Stand still, drive to 0.2 m from the goal facing 1 rad off, then reverse 1 m and time out.
        poses = [(0., 0., 0.), (0., 0., 0.), (5., 0., 0.), (9.8, 0., 1.), (8.8, 0., 1.)]
        actions = [[0., 0.], [1., 0.], [1., .5], [0., .5]]
        with tempfile.TemporaryDirectory() as directory:
            row = run(ScriptedEnv(poses, {"time_limit": True}, reward_sums={"progress": 3., "penalty": -1.}),
                      directory, actions)
        self.assertTrue(row['timeout'] and row['reached_goal_position'])
        self.assertAlmostEqual(row['min_goal_distance_m'], .2)
        self.assertEqual(row['first_reached_goal_s'], 3.)
        self.assertAlmostEqual(row['best_heading_error_in_radius_rad'], 1.)
        self.assertAlmostEqual(row['final_goal_distance_m'], 1.2)
        self.assertAlmostEqual(row['path_length_m'], 10.8)
        self.assertEqual(row['shortest_path_source'], 'straight_line')
        self.assertAlmostEqual(row['progress_ratio'], .88)
        self.assertEqual(row['spl'], 0.)
        self.assertEqual(row['stuck_time_pct'], 25.)
        self.assertEqual(row['reversing_time_pct'], 25.)
        self.assertEqual(row['blocked_time_pct'], 0.)  # the stationary step commanded zero speed
        self.assertAlmostEqual(row['action_jitter'], (1 + .5 + 1) / 3)
        s = summarize([row])
        self.assertEqual(s['Timeout_at_goal_misaligned_pct'], 100.)
        self.assertEqual(s['Timeout_never_reached_goal_pct'], 0.)
        self.assertAlmostEqual(s['Reached_but_failed_heading_error_deg_mean'], np.degrees(1.))
        self.assertEqual(s['Reward_share/progress_pct'], 75.)
        self.assertEqual(s['Reward_share/penalty_pct'], -25.)
        self.assertEqual(s['Episode_return_mean'], 2.)

    def test_geodesic_shortest_path_spl_progress_and_pair_stats(self):
        # Window of a 1 m field around the goal: 20 m from the start cell, 2 m from the end cell.
        field = torch.full((1, 30, 30), 20.)
        field[0, 5, 13] = 2.
        terrain = flat_terrain(geodesic_fields=field, geodesic_origins=torch.tensor([[-5., -5.]]),
                               geodesic_resolution=1., obstacle_pair_indices=torch.tensor([0]))
        poses = [(0., 0., 0.), (4., 3., 0.), (8., 0., 0.)]
        with tempfile.TemporaryDirectory() as directory:
            row = run(ScriptedEnv(poses, {"is_success": True}, terrain=terrain), directory)
            stats = list(csv.DictReader((Path(directory) / 'pair_stats.csv').open()))
        self.assertEqual(row['shortest_path_source'], 'geodesic')
        self.assertEqual(row['shortest_path_m'], 20.)
        self.assertEqual(row['detour_ratio'], 2.)
        self.assertEqual(row['spl'], 1.)  # 10 m driven, never below the shortest-path reference
        self.assertAlmostEqual(row['progress_ratio'], .9)
        self.assertEqual(row['pair_id'], 0)
        s = summarize([row])
        self.assertEqual(s['Detour_high/Success_rate_pct'], 100.)
        self.assertEqual(stats[0]['pair_id'], '0')
        self.assertEqual(stats[0]['recent_outcomes'], 'S')

    def test_alignment_time_after_first_entering_goal_radius(self):
        # Enter the 0.5 m radius misaligned at t=2, loop, finish aligned at t=4.
        poses = [(0., 0., 0.), (5., 0., 0.), (9.8, 0., 1.), (9., 1., 2.), (9.9, 0., 0.)]
        with tempfile.TemporaryDirectory() as directory:
            row = run(ScriptedEnv(poses, {"is_success": True}), directory)
        self.assertEqual(summarize([row])['Success_alignment_time_s_mean'], 2.)
        self.assertNotIn('Reached_but_failed_heading_error_deg_mean', summarize([row]))

    def test_blocked_when_commanding_speed_without_moving(self):
        poses = [(0., 0., 0.), (0., 0., 0.), (0., 0., 0.)]
        with tempfile.TemporaryDirectory() as directory:
            row = run(ScriptedEnv(poses, {"time_limit": True}), directory, [[.8, 0.], [.0, 0.]])
        self.assertEqual(row['stuck_time_pct'], 100.)
        self.assertEqual(row['blocked_time_pct'], 50.)


if __name__ == '__main__':
    unittest.main()
