import argparse
import os
import random
import sys
import traceback

# Temporary work around for --viz=none
# NumPy's OpenBLAS runtime is already loaded. Keep BLAS single-threaded before
# any Isaac Lab imports to avoid OpenBLAS atfork crashes in --viz none.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from isaaclab.app import AppLauncher  # noqa: E402

# add argparse arguments
parser = argparse.ArgumentParser("Welcome to Isaac Lab: Omniverse Robotics Environments!")
parser.add_argument("--scenario-file", default=None, help="Replay fixed pairs, yaws, and goal_heading_fractions from an NPZ file.")
parser.add_argument("--scenario-indices", default=None, help="Comma-separated scenario indices; one per parallel rover.")
parser.add_argument("--scenario-cycle", action="store_true", help="Give each rover the next unused scenario every time it finishes one, "
                    "instead of repeating its own. Uses --scenario-indices (any number) or the whole file as the queue.")
parser.add_argument("--stochastic-evaluation", action="store_true", help="Sample policy actions as during training; learning remains disabled.")
parser.add_argument("--trajectory-dir", default=None, help="Save top-down path plots, replay HTML, and CSV positions.")
parser.add_argument("--trajectory-all", action="store_true", help="Record all parallel rovers with a shared top-down overview.")
parser.add_argument("--trajectory-env-id", type=int, default=0, help="Rover index to record.")
parser.add_argument(
    "--trajectory-frames",
    action="store_true",
    help="With --trajectory-dir, also save the onboard depth image the policy receives and the RGB image at every "
    "step, shown next to the path in index.html. Adds RGB rendering; about 10 MB per rover per 750 steps.",
)
parser.add_argument("--camera-data-type", choices=["rgb", "depth"], default="rgb", help="Camera output to capture; depth previews use 0-10 metres, dark to bright.")
parser.add_argument("--camera-output-dir", type=str, default=None, help="Save onboard camera frames and a GIF for the first rover (up to 200 frames).")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during evaluation.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--stream-port", type=int, default=None, help="Serve a live view (top-down route map plus onboard RGB and depth) at http://localhost:PORT; works over SSH port forwarding.")
parser.add_argument("--stream-env-id", type=int, default=0, help="Rover the live view follows and whose depth image is shown.")
parser.add_argument("--metrics-window", type=int, default=100, help="Completed episodes in the navigation metric window.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="AAURoverEnv-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--agent", type=str, default="PPO", help="Name of the agent.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint to evaluate.")
parser.add_argument(
    "--legacy-inputs",
    choices=["auto", "on", "off"],
    default="auto",
    help="Use the pre-October-2026 encoder slice and upside-down mast camera that older checkpoints expect. "
    "'auto' enables it only for a task's bundled best_agent_*.pt checkpoint.",
)
parser.add_argument("--steps", type=int, default=1000000, help="Number of evaluation steps to run.")
parser.add_argument(
    "--memory-ablation",
    choices=["none", "reset", "shuffle"],
    default="none",
    help="Recurrent agents only. 'reset' zeroes the policy's hidden state before every step (memoryless); "
    "'shuffle' gives each rover another rover's hidden state every step (memory present but wrong).",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Optional episode length override in seconds. Useful for bounding legacy recorder export memory.",
)
parser.add_argument("--dataset_dir", type=str, default="./datasets", help="Path to the dataset directory.")
parser.add_argument("--dataset_name", type=str, default=None, help="Name of the dataset.")
parser.add_argument(
    "--dataset_type",
    type=str,
    default="RL",
    choices=["IL", "RL", "RL_COMPRESSED"],
    help="Type of dataset to use. Options: IL, RL, or RL_COMPRESSED.",
)
parser.add_argument(
    "--wandb",
    action="store_true",
    default=False,
    help="Enable Weights & Biases logging during evaluation.",
)
parser.add_argument("--terrain", type=str, default=None, help="Registered terrain name, e.g. 'mars' or 'debug'.")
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
# Import the general agent factory.
from rover_envs.learning.agents import create_agent  # noqa: E402
from rover_envs.utils.config import apply_legacy_inputs, parse_skrl_cfg  # noqa: E402
from rover_envs.utils.logging_utils import configure_datarecorder, log_setup, video_record  # noqa: E402
from rover_envs.utils.skrl_wandb import patch_skrl_summary_writer_for_wandb  # noqa: E402
from rover_envs.utils.terrain_utils import handle_terrain_config  # noqa: E402


class OnboardCameraRecorder(gym.Wrapper):
    """Capture the actual RGB sensor output, rather than the spectator viewport."""

    def __init__(self, env, output_dir, data_type="rgb"):
        super().__init__(env)
        from pathlib import Path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_type = data_type
        self.frames = []
        self.frame_duration_ms = max(1, round(env.unwrapped.step_dt * 1000))

    def step(self, action):
        result = self.env.step(action)
        if len(self.frames) < 200:
            from PIL import Image
            output = self.env.unwrapped.scene.sensors["tiled_camera"].data.output[self.data_type][0]
            if self.data_type == "depth":
                import torch
                output = torch.nan_to_num(output, nan=10.0, posinf=10.0, neginf=0.0)
                output = output.clamp(0.0, 10.0).squeeze(-1) * 25.5
            else:
                output = output[..., :3]
            frame = Image.fromarray(output.detach().cpu().numpy().astype("uint8"))
            frame.save(self.output_dir / f"frame_{len(self.frames):04d}.png")
            self.frames.append(frame)
        return result

    def close(self):
        try:
            if self.frames:
                self.frames[0].save(
                    self.output_dir / "onboard_camera.gif", save_all=True,
                    append_images=self.frames[1:], duration=self.frame_duration_ms, loop=0,
                )
                print(f"[INFO] Saved {len(self.frames)} onboard {self.data_type} frames to {self.output_dir}")
                self.frames.clear()
        finally:
            self.env.close()


class LiveStream(gym.Wrapper):
    """Serve a live top-down map of one rover's route plus its onboard RGB and depth images as MJPEG over HTTP.

    Plain HTTP over TCP, so it can be viewed through SSH / VS Code port forwarding where WebRTC cannot.
    """

    PAGE = (b"<!DOCTYPE html><html><head><title>Rover live view</title></head>"
            b"<body style='margin:0;background:#000'>"
            b"<img src='/stream' style='width:100vw;height:100vh;object-fit:contain'></body></html>")

    def __init__(self, env, port, env_id=0):
        super().__init__(env)
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.env_id = env_id
        self.frame = None
        self.terrain = None
        self.goal = None
        self.path = []
        self.view = None
        self.outcomes = {}
        self.last_outcome = None
        self.cond = threading.Condition()
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(stream.PAGE)))
                    self.end_headers()
                    self.wfile.write(stream.PAGE)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = None
                try:
                    while True:
                        with stream.cond:
                            stream.cond.wait_for(lambda: stream.frame is not last, timeout=5)
                            last = frame = stream.frame
                        if frame is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"[INFO] Live view: http://localhost:{port} (forward port {port} in VS Code's Ports tab)")

    def step(self, action):
        result = self.env.step(action)
        try:
            self._publish()
        except Exception:
            traceback.print_exc()
        return result

    def _terrain_image(self):
        """Shaded heightmap of the whole terrain (row 0 = lowest y), rocks dark, built once."""
        import numpy as np

        terrain = self.env.unwrapped.scene.terrain._terrainManager
        hm = terrain._heightmap_manager
        heights = np.nan_to_num(np.asarray(hm.heightmap, dtype=np.float32))
        low, high = np.percentile(heights, [1, 99])
        shade = np.clip((heights - low) / max(high - low, 1e-6), 0, 1)[..., None]
        image = (np.array([150, 104, 76]) * (1 - shade) + np.array([236, 196, 160]) * shade).astype("uint8")
        image[np.asarray(terrain.rock_mask) > 0] = [45, 38, 36]
        return image, float(hm.min_x), float(hm.min_y), float(hm.resolution_in_m)

    def _publish(self):
        import io
        import math

        import numpy as np
        import torch
        from PIL import Image, ImageDraw

        base = self.env.unwrapped
        i = self.env_id
        if self.terrain is None:
            self.terrain = self._terrain_image()
        image_rgb, min_x, min_y, res = self.terrain

        robot = base.scene["robot"]
        pos = robot.data.root_link_pos_w[i, :2].detach().cpu().numpy()
        yaw = float(robot.data.heading_w[i])
        command = base.command_manager.get_term("target_pose")
        goal = command.pos_command_w[i, :2].detach().cpu().numpy()
        goal_yaw = float(command.heading_command_w[i])

        # A new goal, or a respawn (position jump), means a new route.
        jumped = bool(self.path) and np.linalg.norm(pos - self.path[-1]) > 1.0
        if self.goal is None or jumped or np.linalg.norm(goal - self.goal) > 0.05:
            self.goal, self.path = goal.copy(), []
            span = max(float(np.linalg.norm(goal - pos)) + 6.0, 12.0)
            self.view = ((pos + goal) / 2 - span / 2, span)
        self.path.append(pos.copy())

        manager = base.termination_manager
        for name in ("is_success", "collision", "far_from_target", "time_limit"):
            if name in manager.active_terms and bool(manager.get_term(name)[i]):
                self.outcomes[name] = self.outcomes.get(name, 0) + 1
                self.last_outcome = name
                break

        frame = Image.new("RGB", (1280, 720), (31, 26, 28))
        draw = ImageDraw.Draw(frame)
        try:
            from PIL import ImageFont
            small, big = ImageFont.load_default(size=17), ImageFont.load_default(size=26)
        except TypeError:
            small = big = None

        # Top-down map of the current route.
        size = 720
        (lx, ly), side = self.view
        x0, y0 = int((lx - min_x) / res), int((ly - min_y) / res)
        n = max(1, int(side / res))
        crop = np.full((n, n, 3), 220, dtype="uint8")
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(image_rgb.shape[1], x0 + n), min(image_rgb.shape[0], y0 + n)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image_rgb[sy0:sy1, sx0:sx1]
        frame.paste(Image.fromarray(np.flipud(crop)).resize((size, size), Image.BILINEAR), (0, 0))

        def px(p):
            return ((p[0] - lx) / side * size, size - (p[1] - ly) / side * size)

        if len(self.path) > 1:
            draw.line([px(p) for p in self.path], fill=(47, 102, 144), width=5)
        gx, gy = px(goal)
        draw.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], outline=(181, 71, 42), width=5)
        draw.line([gx, gy, gx + 30 * math.cos(goal_yaw), gy - 30 * math.sin(goal_yaw)], fill=(181, 71, 42), width=5)
        rx, ry = px(pos)
        tri = [(rx + 20 * math.cos(yaw + a), ry - 20 * math.sin(yaw + a)) for a in (0.0, 2.5, -2.5)]
        draw.polygon(tri, fill=(255, 255, 255), outline=(31, 26, 28))
        draw.rectangle([0, size - 40, size, size], fill=(31, 26, 28))
        draw.text((14, size - 31), "Top-down: blue = path, white = rover, red ring = goal + heading, dark = rocks",
                  fill=(255, 255, 255), font=small)

        # What the policy sees: onboard camera.
        output = base.scene.sensors["tiled_camera"].data.output
        panel_x, panel = 744, 248
        if "rgb" in output:
            rgb = output["rgb"][i][..., :3].detach().cpu().numpy().astype("uint8")
            frame.paste(Image.fromarray(rgb).resize((panel, panel), Image.NEAREST), (panel_x, 48))
            draw.text((panel_x, 20), "Onboard RGB (view only)", fill=(220, 210, 200), font=small)
        if "depth" in output:
            depth = torch.nan_to_num(output["depth"][i], nan=10.0, posinf=10.0, neginf=0.0)
            depth = (depth.clamp(0.0, 10.0).squeeze(-1) * 25.5).detach().cpu().numpy().astype("uint8")
            frame.paste(Image.fromarray(depth).convert("RGB").resize((panel, panel), Image.NEAREST),
                        (panel_x + panel + 24, 48))
            draw.text((panel_x + panel + 24, 20), "Depth 64x64 = policy input", fill=(220, 210, 200), font=small)

        lines = [
            f"Rover {i}: {float(np.linalg.norm(goal - pos)):.1f} m to goal",
            *([f"Test route #{base.scene.terrain.display_scenario_ids[i]}"]
              if getattr(base.scene.terrain, "display_scenario_ids", None) else []),
            f"Routes finished: {sum(self.outcomes.values())}",
            f"Success: {self.outcomes.get('is_success', 0)}   Collision: {self.outcomes.get('collision', 0)}",
            f"Last: {self.last_outcome or '-'}",
        ]
        for k, line in enumerate(lines):
            draw.text((panel_x, 350 + 44 * k), line, fill=(255, 255, 255), font=big)

        buffer = io.BytesIO()
        frame.save(buffer, "JPEG", quality=85)
        with self.cond:
            self.frame = buffer.getvalue()
            self.cond.notify_all()

    def close(self):
        try:
            self.server.shutdown()
        finally:
            self.env.close()


def main():
    env = None
    exit_code = 0

    try:
        if args_cli.steps <= 0:
            raise ValueError("--steps must be greater than zero.")
        if args_cli.episode_length_s is not None and args_cli.episode_length_s <= 0:
            raise ValueError("--episode_length_s must be greater than zero.")

        task_spec = gym.spec(args_cli.task)
        agent_policy_path = args_cli.checkpoint or task_spec.kwargs.get("best_model_path")
        if agent_policy_path is None:
            raise ValueError(f"Task '{args_cli.task}' has no default checkpoint; pass --checkpoint explicitly.")

        args_cli_seed = args_cli.seed if args_cli.seed is not None else random.randint(0, 100000000)
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
        if args_cli.episode_length_s is not None:
            env_cfg.episode_length_s = args_cli.episode_length_s

        # Handle terrain configuration.
        terrain_name = handle_terrain_config(args_cli.terrain)
        if terrain_name is not None:
            env_cfg.scene.set_terrain(terrain_name)

        if args_cli.dataset_name is not None:
            env_cfg = configure_datarecorder(
                env_cfg,
                args_cli.dataset_dir,
                args_cli.dataset_name,
                args_cli.dataset_type,
            )

        # key = agent name, value = path to config file
        experiment_cfg_file = task_spec.kwargs.get("skrl_cfgs")[args_cli.agent.upper()]
        experiment_cfg = parse_skrl_cfg(experiment_cfg_file)
        legacy_inputs = args_cli.legacy_inputs == "on" or (
            args_cli.legacy_inputs == "auto" and args_cli.checkpoint is None
        )
        if legacy_inputs:
            for change in apply_legacy_inputs(env_cfg, experiment_cfg):
                print(f"[INFO] Legacy inputs for pre-fix checkpoint: {change}")
        # Evaluation does not train, so keep SKRL memory small. This matters for HD images in dict observations.
        experiment_cfg["agent"]["rollouts"] = 1
        if args_cli.agent.upper().startswith("PPO_LSTM"):
            # The recurrent agent checks its sampling layout even though evaluation never samples.
            experiment_cfg["agent"]["rollouts"] = experiment_cfg["models"]["policy"]["params"]["sequence_length"]
            experiment_cfg["agent"]["mini_batches"] = 1
        experiment_cfg.setdefault("agent", {}).setdefault("experiment", {})["wandb"] = bool(args_cli.wandb)
        if args_cli.wandb:
            patch_skrl_summary_writer_for_wandb()

        log_dir = log_setup(experiment_cfg, env_cfg, args_cli.agent)

        if args_cli.trajectory_frames:
            if not args_cli.trajectory_dir:
                raise ValueError("--trajectory-frames needs --trajectory-dir")
            camera = getattr(env_cfg.scene, "tiled_camera", None)
            if camera is None:
                raise ValueError(f"Task '{args_cli.task}' has no onboard camera to record")
            # RGB is for viewing only; the policy's observation terms are unchanged.
            if "rgb" not in camera.data_types:
                camera.data_types = [*camera.data_types, "rgb"]

        # Create the environment
        if args_cli.stream_port:
            camera = getattr(env_cfg.scene, "tiled_camera", None)
            # RGB is for viewing only; the policy's observation terms are unchanged.
            if camera is not None and "rgb" not in camera.data_types:
                camera.data_types = [*camera.data_types, "rgb"]
        render_mode = "rgb_array" if args_cli.video else None
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
        if args_cli.scenario_file:
            import numpy as np
            import torch
            with np.load(args_cli.scenario_file) as scenarios:
                num_envs = env.unwrapped.num_envs
                ids = (np.array([int(x) for x in args_cli.scenario_indices.split(",")])
                       if args_cli.scenario_indices
                       else np.arange(len(scenarios["pairs"]) if args_cli.scenario_cycle else num_envs))
                if np.any(ids < 0) or np.any(ids >= len(scenarios["pairs"])):
                    raise ValueError("Scenario index out of range")
                if args_cli.scenario_cycle:
                    if len(ids) < num_envs:
                        raise ValueError("--scenario-cycle needs at least one scenario per rover")
                elif len(ids) != num_envs:
                    raise ValueError("Select exactly one valid scenario per rover")
                terrain = env.unwrapped.scene.terrain
                if terrain.obstacle_pairs is None:
                    raise ValueError("Fixed scenarios require an obstacle-pair task")
                device = env.unwrapped.device
                terrain.set_obstacle_pairs(scenarios["pairs"][ids])
                bank_yaws = torch.as_tensor(scenarios["yaws"][ids], device=device, dtype=torch.float32)
                bank_fractions = torch.as_tensor(scenarios["goal_heading_fractions"][ids], device=device, dtype=torch.float32)
            terrain.validation_pair_ids = torch.arange(num_envs, device=device)
            terrain.validation_yaws = bank_yaws[:num_envs].clone()
            terrain.validation_heading_fractions = bank_fractions[:num_envs].clone()
            terrain.validation_mode = True
            # Test-bank route number each rover is driving, for display only.
            terrain.display_scenario_ids = [int(x) for x in ids[:num_envs]]
            if args_cli.scenario_cycle:
                base_env = env.unwrapped
                original_reset_idx = base_env._reset_idx
                queue = {"next": 0, "started": False}

                def cycling_reset_idx(env_ids, *args, **kwargs):
                    # The first full reset starts rover k on queue entry k; afterwards each finishing
                    # rover takes the next unused entry, wrapping around at the end of the queue.
                    env_list = env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
                    if not queue["started"] and len(env_list) == num_envs:
                        queue["started"], queue["next"] = True, num_envs % len(ids)
                    else:
                        for e in env_list:
                            k = queue["next"]
                            queue["next"] = (k + 1) % len(ids)
                            terrain.validation_pair_ids[e] = k
                            terrain.validation_yaws[e] = bank_yaws[k]
                            terrain.validation_heading_fractions[e] = bank_fractions[k]
                            terrain.display_scenario_ids[e] = int(ids[k])
                            print(f"[INFO] Rover {e} -> scenario {int(ids[k])}")
                    return original_reset_idx(env_ids, *args, **kwargs)

                base_env._reset_idx = cycling_reset_idx
                print(f"[INFO] Cycling {num_envs} rovers through {len(ids)} scenarios")
        if args_cli.stream_port:
            env = LiveStream(env, args_cli.stream_port, args_cli.stream_env_id)
        # Check if video recording is enabled
        env = video_record(env, log_dir, args_cli.video, args_cli.video_length, args_cli.video_interval)
        if args_cli.camera_output_dir:
            env = OnboardCameraRecorder(env, args_cli.camera_output_dir, args_cli.camera_data_type)
        if args_cli.trajectory_dir:
            from rover_envs.utils.trajectory import TrajectoryRecorder, ParallelTrajectoryRecorder
            env = (ParallelTrajectoryRecorder(env, args_cli.trajectory_dir, frames=args_cli.trajectory_frames)
                   if args_cli.trajectory_all
                   else TrajectoryRecorder(env, args_cli.trajectory_dir, args_cli.trajectory_env_id,
                                           frames=args_cli.trajectory_frames))
            import json
            from pathlib import Path
            Path(args_cli.trajectory_dir, "metadata.json").write_text(json.dumps({
                "task": args_cli.task, "checkpoint": os.path.abspath(agent_policy_path),
                "agent": args_cli.agent, "env_id": "all" if args_cli.trajectory_all else args_cli.trajectory_env_id,
                "num_envs": env.unwrapped.num_envs,
                "step_dt": env.unwrapped.step_dt, "requested_steps": args_cli.steps,
                "seed": args_cli_seed,
                "scenario_file": args_cli.scenario_file, "scenario_indices": args_cli.scenario_indices,
                "stochastic_actions": args_cli.stochastic_evaluation, "legacy_inputs": legacy_inputs,
                "camera_frames": args_cli.trajectory_frames,
                "recording_type": "fresh checkpoint rollout; not a historical training recording",
            }, indent=2))
        from rover_envs.utils.episode_metrics import EpisodeMetrics
        env = EpisodeMetrics(env, log_dir, window=args_cli.metrics_window)
        # Wrap the environment
        env = SkrlVecEnvWrapper(env, ml_framework="torch")
        set_seed(args_cli_seed if args_cli_seed is not None else experiment_cfg["seed"])

        trainer_cfg = experiment_cfg["trainer"]
        trainer_cfg["timesteps"] = args_cli.steps
        trainer_cfg["stochastic_evaluation"] = args_cli.stochastic_evaluation

        agent: Agent = create_agent(args_cli.agent, env, experiment_cfg)
        agent.load(agent_policy_path)
        if args_cli.memory_ablation != "none":
            if not hasattr(agent, "memory_ablation"):
                raise ValueError("--memory-ablation needs a recurrent agent (PPO_LSTM*)")
            agent.memory_ablation = args_cli.memory_ablation
            print(f"[INFO] Memory ablation: {args_cli.memory_ablation}")

        trainer = SequentialTrainer(cfg=trainer_cfg, agents=agent, env=env)
        trainer.eval()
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
    sys.exit(main())
