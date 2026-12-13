from typing import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
# TODO (anton): Remove the following import since they were changed in the Orbit API
# from isaaclab.envs.mdp.commands.commands_cfg import TerrainBasedPositionCommandCfg
# from isaaclab.envs.mdp.commands.position_command import TerrainBasedPositionCommand
from isaaclab.markers.config import GREEN_ARROW_X_MARKER_CFG
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_from_euler_xyz, quat_apply_inverse, wrap_to_pi, yaw_quat

from .terrain_importer_cfg import RoverTerrainImporterCfg
from .terrain_utils import TerrainManager

SPHERE_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.2,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0)),
        ),
    }
)

# TODO: THIS IS A TEMPORARY FIX, since terrain based command is changed in the Orbit API


class TerrainBasedPositionCommand(CommandTerm):
    """Command generator that generates position commands based on the terrain.

    The position commands are sampled from the terrain mesh and the heading commands are either set
    to point towards the target or are sampled uniformly.
    """

    """Configuration for the command generator."""

    def __init__(self, cfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # obtain the robot and terrain assets
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]
        # -- terrain
        self.terrain: TerrainImporter = env.scene.terrain

        # crete buffers to store the command
        # -- commands: (x, y, z, heading)
        self.pos_command_w = torch.ones(self.num_envs, 3, device=self.device)
        self.heading_command_w = torch.ones(self.num_envs, device=self.device)
        self.pos_command_b = torch.ones_like(self.pos_command_w)
        self.heading_command_b = torch.ones_like(self.heading_command_w)
        # -- metrics
        self.metrics["error_pos"] = torch.zeros(
            self.num_envs, device=self.device)
        self.metrics["error_heading"] = torch.zeros(
            self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "TerrainBasedPositionCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tStanding probability: {self.cfg.rel_standing_envs}"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired base position in base frame. Shape is (num_envs, 3)."""
        return torch.cat((self.pos_command_b, self.heading_command_b.unsqueeze(1)), dim=1)

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        # sample new position targets from the terrain
        self.pos_command_w[env_ids] = self.terrain.sample_new_targets(env_ids)
        # offset the position command by the current root position
        # Use config init-state z offset (constant across envs) to avoid backend-specific state buffer indexing.
        root_z_offset = float(self.robot.cfg.init_state.pos[2])
        self.pos_command_w[env_ids, 2] += root_z_offset
        # random heading command
        r = torch.empty(len(env_ids), device=self.device)
        if getattr(self.terrain, "validation_mode", False):
            low, high = self.cfg.ranges.heading
            self.heading_command_w[env_ids] = low + (high-low) * self.terrain.validation_heading_fractions[env_ids]
        else:
            self.heading_command_w[env_ids] = r.uniform_(*self.cfg.ranges.heading)

    def _update_command(self):
        """Re-target the position command to the current root position and heading."""
        root_link_pos_w = self.robot.data.root_link_pos_w.torch
        root_link_quat_w = self.robot.data.root_link_quat_w.torch
        heading_w = self.robot.data.heading_w.torch

        target_vec = self.pos_command_w - root_link_pos_w[:, :3]
        self.pos_command_b[:] = quat_apply_inverse(
            yaw_quat(root_link_quat_w), target_vec)
        self.heading_command_b[:] = wrap_to_pi(
            self.heading_command_w - heading_w)

    def _update_metrics(self):
        # logs data
        root_link_pos_w = self.robot.data.root_link_pos_w.torch
        heading_w = self.robot.data.heading_w.torch
        self.metrics["error_pos"] = torch.norm(
            self.pos_command_w - root_link_pos_w[:, :3], dim=1)
        self.metrics["error_heading"] = torch.abs(wrap_to_pi(
            self.heading_command_w - heading_w))

    def _set_debug_vis_impl(self, debug_vis: bool):

        if debug_vis:
            if not hasattr(self, "arrow_goal_visualizer"):
                arrow_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                arrow_cfg.prim_path = "/Visuals/Command/heading_goal"
                arrow_cfg.markers["arrow"].scale = (0.2, 0.2, 0.8)
                self.arrow_goal_visualizer = VisualizationMarkers(arrow_cfg)
            if not hasattr(self, "sphere_goal_visualizer"):
                sphere_cfg = SPHERE_MARKER_CFG.copy()
                sphere_cfg.prim_path = "/Visuals/Command/position_goal"
                sphere_cfg.markers["sphere"].radius = 0.2
                self.sphere_goal_visualizer = VisualizationMarkers(sphere_cfg)

            # set their visibility to true
            self.arrow_goal_visualizer.set_visibility(True)
            self.sphere_goal_visualizer.set_visibility(True)
        else:
            if hasattr(self, "arrow_goal_visualizer"):
                self.arrow_goal_visualizer.set_visibility(False)
            if hasattr(self, "sphere_goal_visualizer"):
                self.sphere_goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the sphere marker
        self.sphere_goal_visualizer.visualize(self.pos_command_w)

        # update the arrow marker
        zero_vec = torch.zeros_like(self.heading_command_w)
        quaternion = quat_from_euler_xyz(
            zero_vec, zero_vec, self.heading_command_w)
        position_arrow_w = self.pos_command_w + \
            torch.tensor([0.0, 0.0, 0.25], device=self.device)
        self.arrow_goal_visualizer.visualize(position_arrow_w, quaternion)


class RoverTerrainImporter(TerrainImporter):
    def __init__(self, cfg: RoverTerrainImporterCfg):
        super().__init__(cfg)
        self._cfg = cfg
        self._terrainManager = TerrainManager(
            num_envs=self._cfg.num_envs,
            device=self.device,
            spawn_obstacle_mesh_prim_path=self._cfg.spawn_obstacle_mesh_prim_path,
        )
        self.target_distance = float(getattr(cfg, "goal_distance", 9.0))
        self.obstacle_pairs = None
        self.geodesic_fields = None
        if cfg.require_obstacle_detour:
            self._build_obstacle_pairs()

    def _build_obstacle_pairs(self):
        from datetime import datetime
        from pathlib import Path
        import tempfile

        import matplotlib.pyplot as plt
        import numpy as np

        from rover_envs.utils.obstacle_pairs import build_pairs

        cfg = self._cfg
        manager = self._terrainManager
        hm = manager._heightmap_manager
        # Training pairs come first; the generator continues the same sequence for validation pairs,
        # so the training bank is identical with or without validation.
        pair_args = dict(radius=self.target_distance)
        terrain_args = (hm.heightmap, manager.rock_mask, manager.safe_gradient_mask,
                        manager.spawn_locations.detach().cpu().numpy(), hm.min_x, hm.min_y, hm.resolution_in_m)
        test_pairs = None
        if cfg.heldout_region_x is None:
            if cfg.heldout_test_pair_count:
                raise ValueError("heldout_test_pair_count needs heldout_region_x")
            pairs, routes = build_pairs(*terrain_args, count=cfg.obstacle_pair_count + cfg.validation_pair_count, **pair_args,
                                        x_range=cfg.training_region_x)
        else:
            # Validation and test pairs come from a region training never visits.
            train, train_routes = build_pairs(*terrain_args, count=cfg.obstacle_pair_count, x_range=cfg.training_region_x,
                                              **pair_args)
            heldout, heldout_routes = build_pairs(*terrain_args, count=cfg.validation_pair_count + cfg.heldout_test_pair_count, **pair_args,
                                                  x_range=cfg.heldout_region_x)
            pairs = np.concatenate([train, heldout[:cfg.validation_pair_count]])
            routes = train_routes + heldout_routes[:cfg.validation_pair_count]
            test_pairs = heldout[cfg.validation_pair_count:]
        self.training_pair_count = cfg.obstacle_pair_count
        self.obstacle_pair_indices = torch.zeros(self._cfg.num_envs, device=self.device, dtype=torch.long)
        self.set_obstacle_pairs(pairs)
        Path("outputs").mkdir(exist_ok=True)
        # mkdtemp guarantees a fresh directory even for launches within the same second.
        output = Path(tempfile.mkdtemp(prefix="obstacle_pairs_" + datetime.now().strftime("%Y%m%d_%H%M%S_"), dir="outputs"))
        if test_pairs is not None and len(test_pairs):
            rng = np.random.default_rng(8129)
            np.savez_compressed(output / "heldout_test_scenarios.npz", pairs=test_pairs,
                                yaws=rng.uniform(0, 2 * np.pi, len(test_pairs)).astype(np.float32),
                                goal_heading_fractions=rng.uniform(0, 1, len(test_pairs)).astype(np.float32))
            print(f"[INFO] Saved {len(test_pairs)} held-out test scenarios (x in {cfg.heldout_region_x}): "
                  f"{output / 'heldout_test_scenarios.npz'}")
        from rover_envs.utils.obstacle_pairs import lookup_geodesic

        starts = self.obstacle_pairs[:, 0, :2]
        geodesic = lookup_geodesic(self.geodesic_fields, self.geodesic_origins, self.geodesic_resolution,
                                   starts, torch.arange(len(starts), device=self.device))
        straight = torch.norm(self.obstacle_pairs[:, 1, :2] - starts, dim=1)
        detour_ratio = (torch.fmax(geodesic, straight) / straight).cpu().numpy()
        np.savez_compressed(output / "pairs.npz", pairs=pairs, training_pair_count=cfg.obstacle_pair_count,
                            detour_ratio=detour_ratio)
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        extent = [hm.min_x, hm.min_x + hm.heightmap.shape[1] * hm.resolution_in_m,
                  hm.min_y, hm.min_y + hm.heightmap.shape[0] * hm.resolution_in_m]
        for i, ax in enumerate(axes.flat):
            a, b = pairs[i]
            ax.imshow(manager.rock_mask, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1)
            ax.plot([a[0], b[0]], [a[1], b[1]], "r--", label="Blocked direct route")
            ax.plot(routes[i][:, 0], routes[i][:, 1], "b-", label="Grid validation route")
            ax.scatter(a[0], a[1], c="green", s=50)
            ax.scatter(b[0], b[1], c="orange", marker="*", s=100)
            points = np.vstack([a[:2], b[:2], routes[i]])
            low, high = points.min(axis=0)-2, points.max(axis=0)+2
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
                   title=f"Pair {i}", xlabel="X (m)", ylabel="Y (m)")
            ax.set_aspect("equal")
        axes.flat[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(output / "validated_pairs.png", dpi=120); plt.close(fig)
        print(f"[INFO] Validated {cfg.obstacle_pair_count} training + {cfg.validation_pair_count} "
              f"validation obstacle-detour pairs: {output}")
        q = np.percentile(detour_ratio[:cfg.obstacle_pair_count], [0, 25, 50, 75, 100])
        print("[INFO] Training-pair detour ratio (shortest path / straight line) min/25/50/75/max: "
              + " / ".join(f"{v:.2f}" for v in q))

    def set_obstacle_pairs(self, pairs):
        """Install a (P, 2, 3) start/goal bank and rebuild any reward fields that depend on it."""
        self.obstacle_pairs = torch.as_tensor(pairs, device=self.device, dtype=torch.float32)
        self._terrainManager.spawn_locations = self.obstacle_pairs[:, 0].clone()
        self._build_geodesic_fields()

    def _build_geodesic_fields(self):
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        from rover_envs.utils.obstacle_pairs import geodesic_fields, planning_grid

        manager = self._terrainManager
        hm = manager._heightmap_manager
        free, grid_res = planning_grid(hm.heightmap, manager.rock_mask, manager.safe_gradient_mask, hm.resolution_in_m)
        # Window half-width covers the far-from-target termination radius (goal distance + 3 m) plus a margin.
        fields, origins = geodesic_fields(free, grid_res, hm.min_x, hm.min_y,
                                          self.obstacle_pairs[:, 1].cpu().numpy(), half_width=self.target_distance + 4)
        self.geodesic_fields = torch.as_tensor(fields, device=self.device)
        self.geodesic_origins = torch.as_tensor(origins, device=self.device)
        self.geodesic_resolution = grid_res
        rocks = np.asarray(manager.rock_mask).astype(bool)
        rock_distance = (distance_transform_edt(~rocks) * hm.resolution_in_m if rocks.any()
                         else np.full(rocks.shape, np.inf))
        self.rock_distance = torch.as_tensor(rock_distance, device=self.device, dtype=torch.float32)
        self.rock_distance_origin = (hm.min_x, hm.min_y)
        self.rock_distance_resolution = hm.resolution_in_m
        print(f"[INFO] Built geodesic reward fields for {len(fields)} obstacle pairs "
              f"({fields.shape[1]}x{fields.shape[2]} cells at {grid_res:.2f} m)")

    def sample_new_targets(self, env_ids):
        if self.obstacle_pairs is not None:
            return self.obstacle_pairs[self.obstacle_pair_indices[env_ids], 1].clone()

        # We need to keep track of the original env_ids, because we need to resample some of them
        original_env_ids = env_ids

        # Initialize the target position
        target_position = torch.zeros(
            self._cfg.num_envs, 3, device=self.device)

        # Sample new targets
        reset_buf_len = len(env_ids)
        while reset_buf_len > 0:
            # sample new random targets
            # print(reset_buf_len)
            # print(f'env_ids: {env_ids}')
            target_position[env_ids] = self.generate_random_targets(
                env_ids, target_position)

            # Here we check if the target is valid, and if not, we resample a new random target
            env_ids, reset_buf_len = self._terrainManager.check_if_target_is_valid(
                env_ids, target_position[env_ids, 0:2], device=self.device
            )

        # Adjust the height of the target, so that it matches the terrain
        target_position[original_env_ids, 2] = self._terrainManager._heightmap_manager.get_height_at(
            target_position[original_env_ids, 0:2]
        )

        return target_position[original_env_ids]

    def generate_random_targets(self, env_ids, target_position):
        """
        This function generates random targets for the rover to navigate to.
        The targets are generated in a circle around the environment origin.

        Args:
            env_ids: The ids of the environments for which we need to generate targets.
            target_position: The target position buffer.
        """
        radius = self.target_distance
        theta = torch.rand(len(env_ids), device=self.device) * 2 * torch.pi

        # set the target x and y positions
        target_position[env_ids, 0] = torch.cos(
            theta) * radius + self.env_origins[env_ids, 0]
        target_position[env_ids, 1] = torch.sin(
            theta) * radius + self.env_origins[env_ids, 1]

        return target_position[env_ids]

    def get_spawn_locations(self):
        """
        This function returns valid spawn locations, that avoids spawning the rover on top of obstacles.

        Returns:
            spawn_locations: The spawn locations buffer. Shape (num_env, 3).
        """
        return self._terrainManager.spawn_locations


# class TerrainBasedPositionCommandCustom(TerrainBasedPositionCommand):

#     cfg: TerrainBasedPositionCommandCfg

#     def __init__(self, cfg: TerrainBasedPositionCommandCfg, env):
#         super().__init__(cfg, env)

#     def _set_debug_vis_impl(self, debug_vis: bool):
#         # create markers if necessary for the first tome
#         if debug_vis:
#             if not hasattr(self, "box_goal_visualizer"):
#                 marker_cfg = VisualizationMarkersCfg(
#                     prim_path="/Visuals/Command/position_goal",
#                     markers={
#                         "sphere": sim_utils.SphereCfg(
#                             radius=0.2,
#                             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
#                         ),
#                     },
#                 )
#                 self.box_goal_visualizer = VisualizationMarkers(marker_cfg)
#             # set their visibility to true
#             self.box_goal_visualizer.set_visibility(True)
#         else:
#             if hasattr(self, "box_goal_visualizer"):
#                 self.box_goal_visualizer.set_visibility(False)

#     def _debug_vis_callback(self, event):
#         self.box_goal_visualizer.visualize(translations=self.pos_command_w, marker_indices=[0])
