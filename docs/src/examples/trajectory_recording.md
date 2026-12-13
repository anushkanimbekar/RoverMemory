# Top-down rover trajectory recording

Record a trained navigation policy without the streaming client:

```bash
docker exec -it -w /workspace/rlroverlab rover-lab-base /isaac-sim/python.sh \
  examples/03_inference/eval.py --task AAURoverEnvDepth-v0 --num_envs 1 \
  --checkpoint logs/skrl/rover_ppo_depth/Oct07_20-31-46_PPO/checkpoints/best_agent.pt \
  --steps 800 --viz none --trajectory-dir outputs/my_rover_paths
```

Choose a fresh output directory each time. For several parallel rovers,
`--trajectory-env-id N` selects which rover to record (default 0).
Use the matching task/checkpoint for RGB or height-map policies.

Outputs:

- `index.html`: browser replay with episode selector, time slider, play speed and
  ←/→ stepping (self-contained unless camera frames are recorded, see below).
- `episode_000.png`, etc.: top-down path on terrain elevation and rock footprints.
- `trajectory.csv`: world XYZ, yaw, world goal position/heading, step/time, terminal flag,
  the action applied and reward received at that step, and whether the camera frame is stale.
- `trajectory.json`: separate episode traces, path lengths and termination reasons.
- `metadata.json`: task, checkpoint and recording settings.

Green marks the start, blue the path, red the endpoint/current heading, yellow the goal.
Axes are world coordinates in metres. The raster is a terrain-height/rock map,
not a camera render. Episodes ending at the recording limit are labelled
`evaluation_stopped`, not a success or failure. Initial/post-reset poses and final
pre-reset poses are included. Reset teleports never contribute to path length.

Open the HTML locally after downloading it through VS Code, or serve the output
folder with `python3 -m http.server 8010 --bind 127.0.0.1 --directory outputs/my_rover_paths`
on the remote host and forward port 8010. No external JavaScript/CDN is required.

This is an evaluation instrument, not a modification to policy observations or rewards.
It depends on Isaac Lab's `_reset_idx` hook and the rover terrain manager's private
height-map attributes. Recheck it when upgrading Isaac Lab or changing terrain types.

Tests: `docker exec -w /workspace/rlroverlab rover-lab-base /isaac-sim/python.sh tools/test_trajectory.py`.

## Camera frames next to the path

Add `--trajectory-frames` to also save, at every recorded step, what the rover's
onboard camera saw:

```bash
docker exec -it -w /workspace/rlroverlab rover-lab-base /isaac-sim/python.sh \
  examples/03_inference/eval.py --task AAURoverEnvDepthObstacle-v0 --num_envs 4 \
  --checkpoint <run>/checkpoints/agent_80000.pt --steps 500 --viz none --enable_cameras \
  --trajectory-dir outputs/NEW_DIRECTORY --trajectory-all --trajectory-frames
```

The replay then shows, beside the map, for the slider's step:

- **Depth: policy observation**: exactly the depth input the policy receives,
  computed with the task's own `depth` observation term (normalised 0–10 m, no hit
  = 10 m, own-body box blanked on the isolated tasks; the box is outlined). Colours:
  dark = near, bright = far. Tasks without a depth observation show the sensor
  depth over 0–10 m instead.
- **RGB**: the same onboard camera. Recording turns RGB rendering on for the camera;
  the policy's inputs are unchanged.
- The camera's horizontal field of view and 10 m depth range as a wedge on the map,
  plus position, heading, distance and heading error to the goal, the action
  applied and the reward at that step.

Frames are 64×64 PNGs in `frames/`, shown enlarged with square pixels. `index.html`
loads them by relative path, so keep it next to `frames/` (serve or download the whole
rover folder). Size: about 7–8 MB per rover per 500 steps; `--trajectory-all` with many
rovers multiplies that.

Point 0 of every episode is flagged **stale**: Isaac Lab does not re-render cameras
after a reset (`num_rerenders_on_reset = 0` in these tasks), so the first image of an
episode is the previous episode's final view, taken elsewhere on the map. It is
pixel-identical to the previous episode's terminal frame. The policy's first action of
each episode is chosen from that image. This is how the environment behaves, not a
recording artefact.

Goal debug markers are visible in RGB (a red sphere), though not in depth.

## Per-run trajectory folders for checkpoints

`examples/03_inference/record_trajectories.py` records, for a finished training run, one full
episode per selected route and checkpoint, with camera frames, into the run's own folder:

```text
logs/skrl/<experiment>/<run>/trajectories/
  index.html                               gallery of every recorded trajectory
  <checkpoint>/training/route_<pair>/      training route, actions sampled as in training
  <checkpoint>/validation/route_<index>/   validation route, deterministic as in validation
    episode_000_summary.png                map + depth/RGB snapshots on one screen
    index.html                             step-by-step replay (keep next to frames/)
    frames/, trajectory.csv, trajectory.json, episode_000.png, metadata.json
```

```bash
docker exec -it -w /workspace/rlroverlab rover-lab-base /isaac-sim/python.sh \
  examples/03_inference/record_trajectories.py \
  --run-dir logs/skrl/rover_ppo_depth_obstacle_shaped_isolated/Oct14_18-44-01_PPO \
  --checkpoints agent_5000.pt,agent_10000.pt,best_validation_agent.pt \
  --training-routes 42,435 --validation-routes 0,3 --viz none
```

- `--checkpoints` defaults to every `agent_*.pt` plus `best_validation_agent.pt`.
- Training routes are pair ids 0–511 from the run's training bank (regenerated identically);
  the default is one id chosen with `--seed`. Validation routes index the run's
  `validation_scenarios.npz` (the routes periodic validation uses).
- The task is inferred from the run's experiment folder; pass `--task` to override.
- Start yaw and goal heading are fixed per route (seeded for training routes, from the
  scenario file for validation routes), so checkpoints are compared on identical starts.
- Each rover's first complete episode is kept. All routes for one checkpoint run in one
  simulation; several checkpoints reuse it. Re-recording a route replaces its folder.

The summary image places numbered markers on the map (with the heading as an arrow) at
evenly spaced times, skipping the stale first frame and always including the last, and
shows the depth (policy input) and RGB frames taken at each marker, labelled with time and
distance to the goal. Snapshots are evenly spaced in time, so markers bunch up where the
rover stalls.

These are fresh rollouts of saved checkpoints, not the episodes that happened during
training; physics is not perfectly deterministic, so a rerun can differ slightly.

## Multiple parallel rovers

Add `--trajectory-all` and set `--num_envs 4` (or another desired count).
The output root contains `parallel_overview.png` and a gallery `index.html`.
Each `rover_NNN/` folder contains the usual CSV, JSON, per-episode plots and replay.
The overview draws each episode separately, so reset teleports are not connected.
It combines routes over time; it is not a synchronized instantaneous snapshot.

## Replaying reserved validation routes

Pass `--scenario-file <run>/validation_scenarios.npz` and optionally
`--scenario-indices 0,8,16,24,32,40,48,56` with `--num_envs 8`.
The NPZ contains `pairs`, `yaws`, and `goal_heading_fractions`. Each rover
restarts on its selected scenario. Use the matching obstacle task and terrain.
Default evaluation uses deterministic mean actions, as in periodic validation.
`--stochastic-evaluation` samples policy actions as during training, with
learning still disabled. Metadata records the scenario selection and action mode.

These are fresh checkpoint rollouts. Episode statistics alone cannot reconstruct
historical trajectories; exact historical paths require recording during training.
