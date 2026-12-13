"""Record trajectories with onboard camera frames for a training run's checkpoints.

For each checkpoint, rovers drive one full episode on selected routes:

- training routes from the run's training bank, with actions sampled from the policy as during training;
- validation routes from the run's ``validation_scenarios.npz``, with deterministic mean actions as in
  periodic validation.

Output goes into the run folder::

    <run>/trajectories/index.html                                  gallery of everything recorded
    <run>/trajectories/<checkpoint>/training/route_<pair>/         one folder per trajectory
    <run>/trajectories/<checkpoint>/validation/route_<index>/
        episode_000_summary.png   map + camera snapshots on one screen
        index.html                step-by-step replay (keep next to frames/)
        frames/, trajectory.csv, trajectory.json, episode_000.png, metadata.json

These are fresh rollouts of saved checkpoints, not the episodes that happened during training.

Example::

    /isaac-sim/python.sh examples/03_inference/record_trajectories.py \\
        --run-dir logs/skrl/rover_ppo_depth_obstacle_shaped_isolated/Oct14_18-44-01_PPO \\
        --checkpoints agent_10000.pt --training-routes 42 --validation-routes 3 --viz none
"""
import argparse
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--run-dir", required=True, help="Training run folder, e.g. logs/skrl/<experiment>/<run>.")
parser.add_argument("--checkpoints", default=None,
                    help="Comma-separated checkpoint file names in <run>/checkpoints; default: all agent_*.pt "
                         "plus best_validation_agent.pt.")
parser.add_argument("--task", default=None, help="Task id; inferred from the run's experiment folder if omitted.")
parser.add_argument("--agent", default="PPO")
parser.add_argument("--training-routes", default=None,
                    help="Comma-separated training pair ids (0-511); default: one picked with --seed.")
parser.add_argument("--validation-routes", default="0",
                    help="Comma-separated indices into validation_scenarios.npz; empty string for none.")
parser.add_argument("--seed", type=int, default=0, help="Seed for route choice, start yaw/goal heading and sampled actions.")
parser.add_argument("--snapshots", type=int, default=8, help="Camera snapshots in each summary image.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]]
simulation_app = AppLauncher(args_cli).app

import glob  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import rover_envs.envs.navigation.robots  # noqa: E402, F401
from rover_envs.learning.agents import create_agent  # noqa: E402
from rover_envs.utils.config import parse_skrl_cfg  # noqa: E402
from rover_envs.utils.trajectory import TrajectoryRecorder  # noqa: E402


def infer_task(run_dir, agent):
    """Each task's skrl config names its own experiment folder; match the run's parent folder to it."""
    experiment = Path(run_dir).resolve().parent.name
    matches = []
    for task_id, spec in gym.registry.items():
        path = (spec.kwargs or {}).get("skrl_cfgs", {}).get(agent.upper())
        if path and os.path.exists(path) and parse_skrl_cfg(path)["agent"]["experiment"]["directory"] == experiment:
            matches.append(task_id)
    if len(matches) != 1:
        raise ValueError(f"Cannot infer the task for experiment folder '{experiment}' (matches: {matches}); pass --task")
    return matches[0]


def parse_ids(text):
    return [int(x) for x in text.split(",") if x.strip()] if text else []


def write_gallery(root):
    """<run>/trajectories/index.html: every recorded trajectory, newest checkpoints first."""
    cards = []
    for meta_path in sorted(root.glob("*/*/route_*/metadata.json"), reverse=True):
        meta = json.loads(meta_path.read_text())
        folder = meta_path.parent
        summary = next(iter(sorted(folder.glob("episode_000_summary.png"))), None)
        rel = folder.relative_to(root).as_posix()
        image = f'<a href="{rel}/{summary.name}"><img src="{rel}/{summary.name}" alt="summary"></a>' if summary else ""
        cards.append(
            f'<section><h2>{html.escape(meta["checkpoint"])} · {html.escape(meta["mode"])} · route {meta["route"]}</h2>'
            f'<p>{html.escape(meta["outcome"])} · path {meta["path_length_m"]:.1f} m · {meta["duration_s"]:.1f} s · '
            f'{html.escape(meta["actions"])} · <a href="{rel}/index.html">step-by-step replay</a></p>{image}</section>')
    (root / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Run trajectories</title>'
        '<style>body{font:15px system-ui;background:#111923;color:#eef3f8;max-width:1400px;margin:24px auto;padding:0 20px}'
        'img{width:100%;border-radius:6px;background:#fff}a{color:#6bceff}section{margin:28px 0}h2{margin:0 0 4px;font-size:18px}'
        'p{margin:4px 0 10px;color:#cfd9e4}</style>'
        f'<h1>Trajectories · {html.escape(root.parent.name)}</h1>'
        '<p>Fresh rollouts of saved checkpoints, not the original training episodes. Training routes sample '
        'actions as during training; validation routes use deterministic mean actions as in periodic validation. '
        'Click a summary to enlarge it, or open the step-by-step replay (serve or open this folder locally so '
        'frames load).</p>' + "".join(cards) + "</html>")


def main():
    run_dir = Path(args_cli.run_dir)
    root = run_dir / "trajectories"
    task = args_cli.task or infer_task(run_dir, args_cli.agent)
    if args_cli.checkpoints:
        checkpoints = [c.strip() for c in args_cli.checkpoints.split(",") if c.strip()]
    else:
        names = [Path(p).name for p in glob.glob(str(run_dir / "checkpoints" / "agent_*.pt"))]
        checkpoints = sorted(names, key=lambda n: int(n.split("_")[1].split(".")[0]))
        checkpoints += ["best_validation_agent.pt"] if (run_dir / "checkpoints" / "best_validation_agent.pt").exists() else []
    for name in checkpoints:
        if not (run_dir / "checkpoints" / name).exists():
            raise FileNotFoundError(run_dir / "checkpoints" / name)

    rng = np.random.default_rng(args_cli.seed)
    training_routes = parse_ids(args_cli.training_routes) if args_cli.training_routes is not None else [int(rng.integers(512))]
    validation_routes = parse_ids(args_cli.validation_routes)
    scenarios = np.load(run_dir / "validation_scenarios.npz") if validation_routes else None
    n_train, n = len(training_routes), len(training_routes) + len(validation_routes)
    if n == 0:
        raise ValueError("Select at least one training or validation route")

    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=n)
    if not env_cfg.scene.terrain.require_obstacle_detour:
        raise ValueError(f"{task} is not an obstacle-detour task; routes are defined by its pair bank")
    camera = env_cfg.scene.tiled_camera
    if "rgb" not in camera.data_types:
        camera.data_types = [*camera.data_types, "rgb"]  # for viewing; the policy's inputs are unchanged
    env = gym.make(task, cfg=env_cfg)
    base = env.unwrapped
    terrain = base.scene.terrain
    if any(r >= terrain.training_pair_count for r in training_routes):
        raise ValueError(f"Training route ids must be below {terrain.training_pair_count}")

    # Fixed route, start yaw and goal heading per rover, replayed on every reset.
    pairs = [terrain.obstacle_pairs[r].cpu().numpy() for r in training_routes]
    yaws = list(rng.uniform(0, 2 * np.pi, n_train))
    fractions = list(rng.uniform(0, 1, n_train))
    for v in validation_routes:
        pairs.append(scenarios["pairs"][v]); yaws.append(scenarios["yaws"][v]); fractions.append(scenarios["goal_heading_fractions"][v])
    terrain.set_obstacle_pairs(np.stack(pairs))
    terrain.validation_pair_ids = torch.arange(n, device=base.device)
    terrain.validation_yaws = torch.as_tensor(np.array(yaws), device=base.device, dtype=torch.float32)
    terrain.validation_heading_fractions = torch.as_tensor(np.array(fractions), device=base.device, dtype=torch.float32)
    terrain.validation_mode = True
    stochastic = torch.tensor([i < n_train for i in range(n)], device=base.device)[:, None]

    experiment_cfg = parse_skrl_cfg(gym.spec(task).kwargs["skrl_cfgs"][args_cli.agent.upper()])
    experiment_cfg["agent"]["rollouts"] = 1
    if args_cli.agent.upper().startswith("PPO_LSTM"):
        # The recurrent agent checks its sampling layout even though recording never samples.
        experiment_cfg["agent"]["rollouts"] = experiment_cfg["models"]["policy"]["params"]["sequence_length"]
        experiment_cfg["agent"]["mini_batches"] = 1
    scratch = tempfile.mkdtemp(prefix="record_trajectories_")  # agent.init() wants a log folder; discarded
    experiment_cfg["agent"]["experiment"].update(directory=scratch, experiment_name="agent", write_interval=0,
                                                 checkpoint_interval=0, wandb=False)
    agent = None
    try:
        for name in checkpoints:
            stem = Path(name).stem
            recorders, wrapped = [], env
            for i in range(n):
                mode, route = ("training", training_routes[i]) if i < n_train else ("validation", validation_routes[i - n_train])
                folder = root / stem / mode / f"route_{route:04d}"
                if folder.exists():
                    shutil.rmtree(folder)  # re-recording replaces this script's own earlier output
                wrapped = TrajectoryRecorder(wrapped, folder, env_id=i, frames=True,
                                             title=f"{stem} · {mode} route {route}")
                recorders.append((wrapped, mode, route, folder))
            skrl_env = SkrlVecEnvWrapper(wrapped, ml_framework="torch")
            if agent is None:
                agent = create_agent(args_cli.agent, skrl_env, experiment_cfg)
                agent.init()
            agent.load(str(run_dir / "checkpoints" / name))
            agent.enable_training_mode(False)
            agent.enable_models_training_mode(False)

            # Same seed per checkpoint: sampled actions do not depend on which checkpoints were recorded before.
            torch.manual_seed(args_cli.seed)
            observations, _ = skrl_env.reset()
            states = skrl_env.state()
            recurrent = getattr(agent, "_rnn", False) is True
            if recurrent:  # start every checkpoint with blank memory
                for role in ("policy", "value"):
                    agent._rnn_initial_states[role] = [torch.zeros_like(s) for s in agent._rnn_initial_states[role]]
            steps = int(base.max_episode_length) + 5
            with torch.no_grad():
                for t in range(steps):
                    actions, outputs = agent.act(observations, states, timestep=t, timesteps=steps)
                    chosen = torch.where(stochastic, actions, outputs["mean_actions"])
                    observations, _, terminated, truncated, _ = skrl_env.step(chosen)
                    states = skrl_env.state()
                    if recurrent:  # carry memory to the next step; zero it for rovers whose episode ended
                        memory = [s.clone() for s in agent._rnn_final_states["policy"]]
                        for s in memory:
                            s[:, (terminated | truncated).view(-1)] = 0
                        agent._rnn_initial_states["policy"] = memory
                    if all(len(rec.episodes) >= 1 for rec, *_ in recorders):
                        break

            # Keep each rover's first complete episode; drop the start of the next one.
            for rec, mode, route, folder in reversed(recorders):
                rec.episodes = rec.episodes[:1]
                rec.current = None
                for extra in (folder / "frames").glob("e*_p*"):
                    if not extra.name.startswith("e000_"):
                        extra.unlink()
                rec.finish()
                episode = rec.episodes[0] if rec.episodes else None
                (folder / "metadata.json").write_text(json.dumps({
                    "run": str(run_dir), "task": task, "checkpoint": name, "mode": mode, "route": route,
                    "route_source": ("training pair bank" if mode == "training" else "validation_scenarios.npz"),
                    "actions": "sampled from the policy (as in training)" if mode == "training"
                               else "deterministic mean (as in validation)",
                    "seed": args_cli.seed,
                    "outcome": episode["outcome"] if episode else "incomplete",
                    "path_length_m": episode["path_length_m"] if episode else 0.0,
                    "duration_s": episode["points"][-1][0] if episode else 0.0,
                    "note": "fresh rollout of a saved checkpoint, not the original training episode",
                }, indent=2))
                print(f"[INFO] {stem} {mode} route {route}: {episode['outcome'] if episode else 'incomplete'} -> {folder}")
        write_gallery(root)
        print(f"[INFO] Gallery: {root / 'index.html'}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
