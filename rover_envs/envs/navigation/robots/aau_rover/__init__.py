import os

import gymnasium as gym

from . import env_cfg

gym.register(
    id="AAURoverEnv-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvCfg,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo.yaml",
            "TRPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_trpo.yaml",
            "TD3": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_td3.yaml",
            "SAC": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_sac.yaml",
            "RPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_rpo.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvSimple-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvCfgSimple,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo.yaml",
            "TRPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_trpo.yaml",
            "TD3": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_td3.yaml",
            "SAC": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_sac.yaml",
            "RPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_rpo.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvDict-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvDictCfg,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvCamera-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBResnetEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_camera_resnet.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_camera_resnet.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRaw-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawHD720-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawHD720EnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawHD1080-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawHD1080EnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawWVGA-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawWVGAEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawTemp-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawTempEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)


gym.register(
    id="AAURoverEnvDepth-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth.yaml",
        },
    },
)


gym.register(
    id="AAURoverEnvDepthObstacle-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleEnvCfg,
        "skrl_cfgs": {"PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth_obstacle.yaml"},
    },
)


gym.register(
    id="AAURoverEnvDepthObstacleShaped-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleShapedEnvCfg,
        "skrl_cfgs": {"PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth_obstacle_shaped.yaml"},
    },
)


gym.register(
    id="AAURoverEnvDepthObstacleIsolated-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleIsolatedEnvCfg,
        "skrl_cfgs": {"PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth_obstacle_isolated.yaml"},
    },
)


gym.register(
    id="AAURoverEnvDepthObstacleShapedIsolated-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleShapedIsolatedEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth_obstacle_shaped_isolated.yaml",
            "PPO_LSTM": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_lstm_depth_obstacle_shaped_isolated.yaml",
        },
    },
)


gym.register(
    id="AAURoverEnvDepthObstacleShapedIsolatedHeldout-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleShapedIsolatedHeldoutEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_depth_obstacle_shaped_isolated_heldout.yaml",
            "PPO_LSTM": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_lstm_depth_obstacle_shaped_isolated_heldout.yaml",
            "PPO_LSTM_MATCHED": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_lstm_matched_depth_obstacle_shaped_isolated_heldout.yaml",
            "PPO_LSTM_GATED": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_lstm_gated_depth_obstacle_shaped_isolated_heldout.yaml",
        },
    },
)


gym.register(
    id="AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthObstacleShapedIsolatedHeldoutSmallNoLowRocksEnvCfg,
        "skrl_cfgs": {
            agent: f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_{agent.lower()}_depth_obstacle_shaped_isolated_heldout_small_nolowrocks.yaml"
            for agent in ("PPO", "PPO_LSTM", "PPO_LSTM_MATCHED", "PPO_LSTM_GATED")
        },
    },
)
