from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster

# from isaaclab.command_generators import UniformPoseCommandGenerator

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def angle_to_target_observation(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle to the target."""

    # Get vector(x,y) from rover to target, in base frame of the rover.
    target_vector_b = env.command_manager.get_command(command_name)[:, :2]

    # Calculate the angle between the rover's heading [1, 0] and the vector to the target.
    angle = torch.atan2(target_vector_b[:, 1], target_vector_b[:, 0])

    return angle.unsqueeze(-1)


def distance_to_target_euclidean(env: ManagerBasedRLEnv, command_name: str):
    """Calculate the euclidean distance to the target."""
    target = env.command_manager.get_command(command_name)
    target_position = target[:, :2]
    distance: torch.Tensor = torch.norm(target_position, p=2, dim=-1)
    return distance.unsqueeze(-1)


def height_scan_rover(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Calculate the height scan of the rover.

    This function uses a ray caster to generate a height scan of the rover's surroundings.
    The height scan is normalized by the maximum range of the ray caster.
    """
    # extract the used quantities (to enable type-hinting)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    # height scan: height = sensor_height - hit_point_z - 0.26878
    # Note: 0.26878 is the distance between the sensor and the rover's base
    return sensor.data.pos_w.torch[:, 2].unsqueeze(1) - sensor.data.ray_hits_w.torch[..., 2] - 0.26878


def angle_diff(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle difference between the rover's heading and the target."""
    # Get the angle to the target
    heading_angle_diff = env.command_manager.get_command(command_name)[:, 3]

    return heading_angle_diff.unsqueeze(-1)


# Pixels of the 64x64 upright mast depth image where the AAU rover's own body can appear:
# (row_start, row_end, col_start, col_end), end-exclusive. Measured in simulation over 80 parked
# and turning states (body seen in rows 56-63, cols 22-32; 7-9 pixels per frame), plus a 1-pixel margin.
OWN_BODY_MASK_64 = (55, 64, 21, 34)


def normalized_depth(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    max_distance: float = 10.0,
    own_body_mask: tuple[int, int, int, int] | None = None,
    mask_value: float = 0.0,
) -> torch.Tensor:
    """Flatten metric depth to [0, 1], with no-hit pixels mapped to the far limit.

    ``own_body_mask`` overwrites a fixed pixel box with ``mask_value``. Use it when robots are hidden
    from rendering, so simulation and the real camera both see a constant where the body would be.
    """
    depth = env.scene.sensors[sensor_cfg.name].data.output["depth"]
    depth = torch.nan_to_num(depth, nan=max_distance, posinf=max_distance, neginf=0.0)
    depth = depth.clamp(0.0, max_distance) / max_distance
    if own_body_mask is not None:
        if depth.shape[1:3] != (64, 64):
            raise ValueError(f"own_body_mask was measured for 64x64 depth images, got {tuple(depth.shape[1:3])}")
        r0, r1, c0, c1 = own_body_mask
        depth = depth.clone()
        depth[:, r0:r1, c0:c1] = mask_value
    return depth.flatten(start_dim=1)

