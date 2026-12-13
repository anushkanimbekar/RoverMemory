from __future__ import annotations

from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass


@configclass
class RoverTerrainImporterCfg(TerrainImporterCfg):
    """Terrain importer config with rover-specific spawn analysis inputs."""

    spawn_obstacle_mesh_prim_path: str | None = None
    """Runtime mesh prim used to build obstacle masks for spawn generation."""

    require_obstacle_detour: bool = False
    """Draw every episode from a validated bank of rock-blocked start/goal pairs.

    Also precomputes path-around-rocks goal distances and a rock distance map, used by the
    shaped rewards and by the navigation metrics (SPL, progress, detour difficulty)."""

    goal_distance: float = 9.0
    """Straight-line start-to-goal distance (m). The far-from-target termination is this + 3 m."""

    obstacle_pair_count: int = 512
    """Number of training pairs in the bank."""

    validation_pair_count: int = 0
    """Extra pairs appended after the training pairs; never sampled during training."""


    training_region_x: tuple[float, float] | None = None
    """World X range (m) that training pairs' start and goal must lie in; None uses the whole map."""

    heldout_region_x: tuple[float, float] | None = None
    """World X range (m) for validation and held-out test pairs, kept apart from ``training_region_x``.

    Leave a gap between the regions: a training rover can wander 12 m from its goal and its
    depth camera sees 10 m further, so a ~20 m gap keeps held-out routes unseen in training."""

    heldout_test_pair_count: int = 0
    """Held-out pairs saved to ``heldout_test_scenarios.npz`` for ``eval.py --scenario-file``;
    never installed in the training or validation bank."""


# Task-level settings that must survive RoverSceneCfg.set_terrain() swapping the terrain asset.
TASK_TERRAIN_FIELDS = ("require_obstacle_detour", "goal_distance", "obstacle_pair_count", "validation_pair_count",
                       "training_region_x", "heldout_region_x", "heldout_test_pair_count")
