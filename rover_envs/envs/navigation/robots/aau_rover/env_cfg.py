from __future__ import annotations

from isaaclab.utils import configclass
import rover_envs.mdp as mdp
from rover_envs.assets.robots.aau_rover import AAU_ROVER_CFG
from rover_envs.assets.robots.aau_rover_simple import AAU_ROVER_SIMPLE_CFG
from rover_envs.envs.navigation.rover_env_cfg import RoverEnvCfg
from rover_envs.envs.navigation.rover_env_camera_cfg import (
    RoverRGBDRawEnvCfg,
    RoverRGBDRawHD1080EnvCfg,
    RoverRGBDRawHD720EnvCfg,
    RoverRGBDRawTempEnvCfg,
    RoverRGBDRawWVGAEnvCfg,
    RoverRGBResnetEnvCfg,
)
from rover_envs.envs.navigation.rover_env_cfg import RoverEnvDictCfg, RewardsCfg
from isaaclab.managers import RewardTermCfg as RewTerm
import rover_envs.envs.navigation.mdp as nav_mdp
@configclass
class AAURoverEnvCfgSimple(RoverEnvCfg):
    """Configuration for the AAU rover environment (simple version)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_SIMPLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )

@configclass
class AAURoverEnvCfg(RoverEnvCfg):
    """Configuration for the AAU rover environment."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 30
        self.decimation = 6
        self.sim.physics.solver_type = 0  # 0: PGS, 1: TGS
        self.sim.physics.enable_external_forces_every_iteration = False

@configclass
class AAURoverEnvDictCfg(RoverEnvDictCfg):
    """Configuration for the AAU rover environment with dictionary-based observation and action spaces."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 30
        self.decimation = 6
        self.sim.physics.solver_type = 0  # 0: PGS, 1: TGS
        self.sim.physics.enable_external_forces_every_iteration = False

@configclass
class AAURoverRGBResnetEnvCfg(RoverRGBResnetEnvCfg):
    """Configuration for the AAU rover environment with RGB ResNet."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )

@configclass
class AAURoverRGBDRawEnvCfg(RoverRGBDRawEnvCfg):
    """Configuration for the AAU rover environment with RGB-D raw observations, will be used for learning by cheating."""

    def __post_init__(self):
        super().__post_init__()
        # Make robot invisible to its own sensors and other robots
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawHD720EnvCfg(RoverRGBDRawHD720EnvCfg):
    """Configuration for the AAU rover with ZED2i HD720 RGB-D raw observations."""

    def __post_init__(self):
        super().__post_init__()
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawHD1080EnvCfg(RoverRGBDRawHD1080EnvCfg):
    """Configuration for the AAU rover with ZED2i HD1080 RGB-D raw observations."""

    def __post_init__(self):
        super().__post_init__()
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawWVGAEnvCfg(RoverRGBDRawWVGAEnvCfg):
    """Configuration for the AAU rover with ZED2i WVGA RGB-D raw observations."""

    def __post_init__(self):
        super().__post_init__()
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawTempEnvCfg(RoverRGBDRawTempEnvCfg):
    """Temporary configuration for the AAU rover environment with RGB-D raw observations, will be used for learning by cheating."""
    
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        


@configclass
class AAURoverDepthEnvCfg(AAURoverRGBResnetEnvCfg):
    """Upright, 64x64 depth-only camera policy with no height scanner."""

    def __post_init__(self):
        from rover_envs.envs.navigation.rover_env_camera_cfg import RoverDepthObservationsCfg
        super().__post_init__()
        self.observations = RoverDepthObservationsCfg()
        self.scene.tiled_camera.width = 64
        self.scene.tiled_camera.height = 64
        self.scene.tiled_camera.data_types = ["depth"]


@configclass
class AAURoverDepthObstacleEnvCfg(AAURoverDepthEnvCfg):
    """Depth navigation with validated rock-blocked start/goal pairs."""
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.require_obstacle_detour = True


@configclass
class ShapedObstacleRewardsCfg(RewardsCfg):
    """Obstacle-detour rewards: geodesic goal progress plus a rock-proximity penalty."""

    distance_to_target = RewTerm(
        func=nav_mdp.geodesic_distance_to_target_reward,
        weight=5.0,
        params={"command_name": "target_pose"},
    )
    rock_proximity = RewTerm(
        func=nav_mdp.rock_proximity_penalty,
        weight=-2.0,
        params={"footprint_radius": 0.8, "margin": 0.3},
    )


@configclass
class AAURoverDepthObstacleShapedEnvCfg(AAURoverDepthObstacleEnvCfg):
    """AAURoverEnvDepthObstacle-v0 with rewards that do not penalize detours around rocks."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards = ShapedObstacleRewardsCfg()


def hide_rovers_from_cameras(cfg):
    """Remove other rovers ("ghost" obstacles with no collision) from every rover's depth camera.

    All rovers share one terrain and Isaac Lab cannot hide them per camera, so every robot is made
    invisible to rendering (physics is unaffected). That also hides each rover's own body, so the
    fixed box where the body can appear is overwritten with a constant; apply the same box to the
    real camera image. Rovers are then also invisible in the GUI viewport and recorded videos.
    """
    cfg.scene.robot = cfg.scene.robot.replace(spawn=cfg.scene.robot.spawn.replace(visible=False))
    cfg.observations.policy.depth.params = {"own_body_mask": nav_mdp.OWN_BODY_MASK_64}


@configclass
class AAURoverDepthObstacleIsolatedEnvCfg(AAURoverDepthObstacleEnvCfg):
    """AAURoverEnvDepthObstacle-v0 without other rovers in the depth image."""

    def __post_init__(self):
        super().__post_init__()
        hide_rovers_from_cameras(self)


@configclass
class AAURoverDepthObstacleShapedIsolatedEnvCfg(AAURoverDepthObstacleShapedEnvCfg):
    """AAURoverEnvDepthObstacleShaped-v0 without other rovers in the depth image."""

    def __post_init__(self):
        super().__post_init__()
        hide_rovers_from_cameras(self)



@configclass
class AAURoverDepthObstacleShapedIsolatedHeldoutEnvCfg(AAURoverDepthObstacleShapedIsolatedEnvCfg):
    """ShapedIsolated with a held-out map region for measuring memorization.

    Training pairs lie in world x <= 110 m; validation and held-out test pairs in x >= 150 m,
    which a training rover never drives into (12 m wander limit) or sees (10 m depth range).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.obstacle_pair_count = 1400  # the region holds 1412 valid pairs
        self.scene.terrain.training_region_x = (0.0, 110.0)
        self.scene.terrain.heldout_region_x = (150.0, 200.0)
        self.scene.terrain.heldout_test_pair_count = 256


@configclass
class AAURoverDepthObstacleShapedIsolatedHeldoutSmallNoLowRocksEnvCfg(AAURoverDepthObstacleShapedIsolatedHeldoutEnvCfg):
    """Easier Heldout: 6 m goals (was 9 m), a smaller training area, and no rocks <= 25 cm tall.

    Low rocks can be straddled yet still end the episode on contact. The ``mars_nolowrocks``
    terrain (``tools/edit_rocks.py --remove-below 0.25``) deletes them (494 of 2000), so collisions,
    the rock map used for routes and rewards, and the depth image all agree. Other rocks are unchanged.
    The far-from-target termination shrinks with the goal distance (6 + 3 = 9 m).

    Training pairs: x <= 60 m (284 valid there, 280 used). Validation and test pairs: x >= 90 m
    (1017 valid; needs num_envs + 256). The 30 m gap exceeds the 9 m wander limit + 10 m depth range.
    The test bank differs from Heldout's, so compare models within this task only.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.set_terrain("mars_nolowrocks")  # keeps the task fields set above
        self.scene.terrain.goal_distance = 6.0
        self.scene.terrain.training_region_x = (0.0, 60.0)
        self.scene.terrain.obstacle_pair_count = 280
        self.scene.terrain.heldout_region_x = (90.0, 200.0)
