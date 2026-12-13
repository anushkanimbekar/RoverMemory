"""Regression checks for pre-reset positions and episode path lengths."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import gymnasium as gym
import numpy as np

from rover_envs.utils.trajectory import TrajectoryRecorder, ParallelTrajectoryRecorder, export_trajectories, path_length


class FakeEnv(gym.Env):
    num_envs = 1
    step_dt = .2
    def __init__(self):
        self.robot = NS(data=NS(root_link_pos_w=np.array([[0., 0., 0.]]), heading_w=np.array([0.])))
        self.scene = {"robot": self.robot}
        self.command = NS(pos_command_w=np.array([[9., 0., 0.]]), heading_command_w=np.array([0.]))
        self.command_manager = NS(get_term=lambda name: self.command)
        self.termination_manager = NS(active_terms=["collision"], get_term=lambda name: np.array([True]))
    def _reset_idx(self, ids):
        self.robot.data.root_link_pos_w[:] = [100., 100., 0.]
        self.command.pos_command_w[:] = [109., 100., 0.]
    def reset(self, **kwargs):
        return {}, {}
    def step(self, action):
        self.robot.data.root_link_pos_w[:] = [3., 4., 0.]
        self._reset_idx(np.array([0]))
        return {}, 0., True, False, {}


class TrajectoryTests(unittest.TestCase):
    def test_terminal_pose_is_not_reset_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            env = FakeEnv()
            recorder = TrajectoryRecorder(env, directory)
            recorder.reset()
            recorder.step(None)
            self.assertEqual(recorder.episodes[0]["outcome"], "collision")
            self.assertEqual(recorder.episodes[0]["points"][-1][1:3], [3., 4.])
            self.assertEqual(recorder.episodes[0]["path_length_m"], 5.)
            self.assertEqual(recorder.current["points"][0][1:3], [100., 100.])
            self.assertEqual(path_length(recorder.current["points"]), 0.)
            recorder.csv_file.close()
            env._reset_idx = recorder.original_reset

    def test_parallel_resets_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            env = FakeEnv()
            env.num_envs = 2
            env.robot.data.root_link_pos_w = np.zeros((2, 3))
            env.robot.data.heading_w = np.zeros(2)
            env.command.pos_command_w = np.array([[9., 0., 0.], [9., 0., 0.]])
            env.command.heading_command_w = np.zeros(2)
            env.termination_manager.get_term = lambda name: np.array([True, False])
            def reset_selected(ids):
                env.robot.data.root_link_pos_w[ids] = [100., 100., 0.]
            env._reset_idx = reset_selected
            recorder = ParallelTrajectoryRecorder(env, directory)
            recorder.reset()
            recorder.step(None)
            first, second = recorder.recorders
            self.assertEqual(len(first.episodes), 1)
            self.assertEqual(first.episodes[0]["path_length_m"], 5.)
            self.assertEqual(len(second.episodes), 0)
            self.assertEqual(second.current["points"][-1][1:3], [3., 4.])
            self.assertEqual(path_length(second.current["points"]), 5.)
            for child in recorder.recorders:
                child.csv_file.close()
            env._reset_idx = reset_selected

    def test_export_artifacts(self):
        episode = {"episode": 0, "outcome": "evaluation_stopped", "path_length_m": 5.,
                   "points": [[0., 0., 0., 0., 4., 4., 0.], [.2, 3., 4., 0., 4., 4., 0.]]}
        with tempfile.TemporaryDirectory() as directory:
            export_trajectories(directory, [episode], np.ones((20, 20)), np.zeros((20, 20)), -5., -5., 1.)
            for name in ["index.html", "episode_000.png", "trajectory.json"]:
                self.assertGreater((Path(directory) / name).stat().st_size, 100)
            self.assertNotIn("__TRAJECTORY_DATA__", (Path(directory) / "index.html").read_text())


    def test_frames_match_points_policy_depth_and_stale_first_frame(self):
        import json
        env = FakeEnv()
        depth = np.full((1, 4, 4, 1), 5.0)
        rgb = np.full((1, 4, 4, 3), 200, dtype=np.uint8)
        class Scene(dict):
            pass
        env.scene = Scene(env.scene)
        env.scene.sensors = {"tiled_camera": NS(data=NS(output={"depth": depth, "rgb": rgb}))}
        seen = []
        def policy_depth(base, own_body_mask=None):
            seen.append(own_body_mask)
            return np.full((1, 16), .25)
        env.observation_manager = NS(_group_obs_term_names={"policy": ["actions", "depth"]},
                                     _group_obs_term_cfgs={"policy": [None, NS(func=policy_depth, params={"own_body_mask": (2, 4, 1, 3)}, scale=None)]})
        env.cfg = NS(num_rerenders_on_reset=0,
                     scene=NS(tiled_camera=NS(spawn=NS(focal_length=2.1, horizontal_aperture=4.416))))
        env.reward_buf = np.array([.5])
        env.scene.terrain = NS(_terrainManager=NS(rock_mask=np.zeros((20, 20)), _heightmap_manager=NS(
            heightmap=np.ones((20, 20)), min_x=-5., min_y=-5., resolution_in_m=1.)))
        with tempfile.TemporaryDirectory() as directory:
            recorder = TrajectoryRecorder(env, directory, frames=True)
            recorder.reset()
            recorder.step(np.array([[.3, -.2]]))
            recorder.close()
            episodes = json.loads((Path(directory) / "trajectory.json").read_text())
            first, second = episodes[0], episodes[1]
            # Start point, terminal point before reset, then the next episode's (stale) start point.
            self.assertEqual(len(first["frames"]), len(first["points"]), 2)
            self.assertEqual([i["stale"] for i in first["info"]], [True, False])
            self.assertEqual([i["terminal"] for i in first["info"]], [False, True])
            self.assertIsNone(first["info"][0]["action"])
            self.assertEqual(first["info"][1]["action"], [.3, -.2])
            self.assertEqual(first["info"][1]["reward"], .5)
            self.assertTrue(second["info"][0]["stale"])
            frame = Path(directory) / "frames" / f"{first['frames'][1]}_depth.png"
            from PIL import Image
            pixels = np.asarray(Image.open(frame))
            self.assertEqual(pixels.shape, (4, 4, 3))
            self.assertEqual(len(np.unique(pixels.reshape(-1, 3), axis=0)), 1)  # uniform 0.25 policy depth
            self.assertTrue((Path(directory) / "frames" / f"{first['frames'][1]}_rgb.png").exists())
            self.assertEqual(seen[0], (2, 4, 1, 3))  # the task's own mask parameters were used
            html = (Path(directory) / "index.html").read_text()
            for marker in ("__TRAJECTORY_DATA__", "__CAMERA_DATA__", "__STEP_DT__"):
                self.assertNotIn(marker, html)
            self.assertIn('"own_body_mask": [2, 4, 1, 3]', html)
            self.assertIn('"resolution": [4, 4]', html)
            header = (Path(directory) / "trajectory.csv").read_text().splitlines()[0]
            self.assertTrue(header.endswith("action_0,action_1,reward,frame_stale"))


if __name__ == "__main__":
    unittest.main()
