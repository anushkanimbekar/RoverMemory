import argparse
import os
import random
import sys
import traceback

# Temporary work around for --viz=none
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from isaaclab.app import AppLauncher  # noqa: E402

# add argparse arguments
parser = argparse.ArgumentParser("Welcome to Isaac Lab: Omniverse Robotics Environments!")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--episode-length-s", type=float, default=None, help="Override episode duration, primarily for smoke tests.")
parser.add_argument("--validation-interval", type=int, default=0, help="Validate after this many completed training episodes; 0 disables.")
parser.add_argument(
    "--render-interval",
    type=int,
    default=None,
    help="Physics substeps between renders. Default: the env decimation, so cameras render once per policy step.",
)
parser.add_argument("--metrics-window", type=int, default=100, help="Completed episodes in the navigation metric window.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="AAURoverEnvSimple-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--agent", type=str, default="PPO", help="Name of the agent.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint to resume training.")
parser.add_argument(
    "--legacy-inputs",
    action="store_true",
    default=False,
    help="Resume a checkpoint trained before the October 2026 encoder-slice and camera-orientation fixes.",
)
parser.add_argument("--steps", type=int, default=None, help="Override the configured number of training steps.")
parser.add_argument(
    "--checkpoint-interval",
    type=int,
    default=None,
    help="Override the configured checkpoint interval (in training steps).",
)
parser.add_argument(
    "--wandb",
    action="store_true",
    default=False,
    help="Enable Weights & Biases logging during training.",
)
parser.add_argument("--terrain", type=str, default=None, help="Registered terrain name, e.g. 'mars' or 'debug'.")
parser.add_argument("--entropy-loss-scale", type=float, default=None,
                    help="Override the PPO entropy bonus coefficient (configs use 0.0).")
parser.add_argument("--tb-name", type=str, default=None,
                    help="Name for this run in the shared TensorBoard folder logs/tb (default: run folder + experiment).")
parser.add_argument("--obstacle-pairs", type=int, default=None,
                    help="Override the number of training start/goal pairs in an obstacle-detour task (default 512).")
parser.add_argument(
    "--list-terrains",
    action="store_true",
    default=False,
    help="List available terrain types and exit.",
)

# Handle --list-terrains before AppLauncher to avoid starting simulation
if "--list-terrains" in sys.argv:
    from rover_envs.assets.terrains import get_terrain, list_terrains

    print("\nAvailable terrains:")
    for name in list_terrains():
        terrain = get_terrain(name)
        print(f"  - {name}: {terrain.description}")
    sys.exit(0)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

from rover_envs.utils.launcher import configure_camera_launcher_args  # noqa: E402

configure_camera_launcher_args(args_cli)

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# app_launcher = AppLauncher(launcher_args=args_cli, experience=app_experience)

app_launcher = AppLauncher(args_cli)

import gymnasium as gym  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

simulation_app = app_launcher.app

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from skrl.agents.torch.base import Agent  # noqa: E402
from skrl.trainers.torch import SequentialTrainer  # noqa: E402
from skrl.utils import set_seed  # noqa: E402, F401

import rover_envs.envs.navigation.robots  # noqa: E402, F401
# Import the general agent factory
from rover_envs.learning.agents import create_agent  # noqa: E402
from rover_envs.utils.config import apply_legacy_inputs, parse_skrl_cfg  # noqa: E402
from rover_envs.utils.logging_utils import link_to_shared_tensorboard, log_setup, video_record  # noqa: E402
from rover_envs.utils.skrl_wandb import patch_skrl_summary_writer_for_wandb  # noqa: E402
from rover_envs.utils.terrain_utils import handle_terrain_config  # noqa: E402


def train():
    env = None
    exit_code = 0

    try:
        args_cli_seed = args_cli.seed if args_cli.seed is not None else random.randint(0, 100000000)
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)

        # The task configs render every physics substep for smooth GUI playback, but cameras only read
        # the image from the last substep of each policy step. Rendering once per step trains faster.
        env_cfg.sim.render_interval = args_cli.render_interval or env_cfg.decimation
        if args_cli.episode_length_s is not None:
            if args_cli.episode_length_s <= 0:
                raise ValueError("--episode-length-s must be positive")
            env_cfg.episode_length_s = args_cli.episode_length_s
        if args_cli.validation_interval < 0:
            raise ValueError("--validation-interval must be nonnegative")

        # Handle terrain configuration.
        terrain_name = handle_terrain_config(args_cli.terrain)
        if terrain_name is not None:
            env_cfg.scene.set_terrain(terrain_name)

        if args_cli.obstacle_pairs is not None:
            if not env_cfg.scene.terrain.require_obstacle_detour or args_cli.obstacle_pairs <= 0:
                raise ValueError("--obstacle-pairs needs a positive count and an obstacle-detour task")
            env_cfg.scene.terrain.obstacle_pair_count = args_cli.obstacle_pairs

        if args_cli.validation_interval:
            if not env_cfg.scene.terrain.require_obstacle_detour or args_cli.agent.upper() not in ("PPO", "PPO_LSTM", "PPO_LSTM_MATCHED", "PPO_LSTM_GATED"):
                raise ValueError("Periodic validation currently supports obstacle-detour PPO tasks only")
            # Training pairs are unchanged; one reserved pair per rover is appended after them.
            env_cfg.scene.terrain.validation_pair_count = env_cfg.scene.num_envs

        # key = agent name, value = path to config file
        experiment_cfg_file = gym.spec(args_cli.task).kwargs.get("skrl_cfgs")[args_cli.agent.upper()]
        experiment_cfg = parse_skrl_cfg(experiment_cfg_file)
        if args_cli.legacy_inputs:
            for change in apply_legacy_inputs(env_cfg, experiment_cfg):
                print(f"[INFO] Legacy inputs for pre-fix checkpoint: {change}")
        if args_cli.steps is not None:
            if args_cli.steps <= 0:
                raise ValueError("--steps must be greater than zero.")
            experiment_cfg["trainer"]["timesteps"] = args_cli.steps
        if args_cli.checkpoint_interval is not None:
            if args_cli.checkpoint_interval <= 0:
                raise ValueError("--checkpoint-interval must be greater than zero.")
            experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = args_cli.checkpoint_interval
        if args_cli.entropy_loss_scale is not None:
            if args_cli.entropy_loss_scale < 0:
                raise ValueError("--entropy-loss-scale must be nonnegative")
            experiment_cfg["agent"]["entropy_loss_scale"] = args_cli.entropy_loss_scale
        experiment_cfg.setdefault("agent", {}).setdefault("experiment", {})["wandb"] = bool(args_cli.wandb)
        if args_cli.wandb:
            patch_skrl_summary_writer_for_wandb()

        log_dir = log_setup(experiment_cfg, env_cfg, args_cli.agent)
        link_to_shared_tensorboard(log_dir, args_cli.tb_name)

        # Create the environment
        render_mode = "rgb_array" if args_cli.video else None
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
        # Check if video recording is enabled
        env = video_record(env, log_dir, args_cli.video, args_cli.video_length, args_cli.video_interval)
        from rover_envs.utils.episode_metrics import EpisodeMetrics
        env = EpisodeMetrics(env, log_dir, window=args_cli.metrics_window)
        metrics = env
        # Wrap the environment
        env = SkrlVecEnvWrapper(env, ml_framework="torch")
        set_seed(args_cli_seed if args_cli_seed is not None else experiment_cfg["seed"])

        # Get the observation and action spaces
        trainer_cfg = experiment_cfg["trainer"]

        agent: Agent = create_agent(args_cli.agent, env, experiment_cfg)
        if args_cli.checkpoint is not None:
            agent.load(args_cli.checkpoint)
        if args_cli.validation_interval:
            from rover_envs.learning.validation import ValidationTrainer
            trainer = ValidationTrainer(cfg=trainer_cfg, agents=agent, env=env,
                metrics=metrics, interval=args_cli.validation_interval, log_dir=log_dir)
        else:
            trainer = SequentialTrainer(cfg=trainer_cfg, agents=agent, env=env)
        trainer.train()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        exit_code = 1
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                exit_code = 1

        # Kit's fast shutdown exits the process directly, so preserve failures.
        simulation_app.close(exit_code=exit_code)

    return exit_code


if __name__ == "__main__":
    sys.exit(train())
