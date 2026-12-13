"""World-coordinate trajectory recording for navigation evaluation."""
import base64
import csv
import io
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np


def as_numpy(value):
    value = getattr(value, "torch", value)
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def path_length(points):
    xy = np.array([[p[1], p[2]] for p in points])
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


class TrajectoryRecorder(gym.Wrapper):
    """Record one selected rover, including its terminal pose before automatic reset.

    With ``frames=True`` it also saves, at every recorded point, the depth image exactly as the policy
    receives it (the task's own ``depth`` observation term, including any own-body mask) and the RGB
    image of the same onboard camera, plus the action and reward. Frames are PNGs under ``frames/``.
    """

    def __init__(self, env, output_dir, env_id=0, frames=False, title=None):
        super().__init__(env)
        if not 0 <= env_id < env.unwrapped.num_envs:
            raise ValueError("trajectory env id is outside the simulated environment range")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if (self.output_dir / "trajectory.csv").exists():
            raise FileExistsError("Choose a new trajectory output directory to preserve previous recordings")
        self.env_id = env_id
        self.episodes = []
        self.current = None
        self.step_index = 0
        self.in_step = False
        self.closed = False
        self.action = None
        self.base = env.unwrapped
        self.frames = frames
        self.title = title
        self.camera = self._camera_info() if frames else None
        self.csv_file = (self.output_dir / "trajectory.csv").open("w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["episode", "step", "episode_time_s", "x_m", "y_m", "z_m", "yaw_rad", "goal_x_m", "goal_y_m",
                              "goal_yaw_rad", "terminal", "action_0", "action_1", "reward", "frame_stale"])
        self.original_reset = self.base._reset_idx
        # Isaac Lab resets inside step(), before returning observations. Capture first.
        self.base._reset_idx = self._before_reset

    def _camera_info(self):
        """Where frames come from, and what the viewer needs to draw the camera on the map."""
        sensors = getattr(self.base.scene, "sensors", {})
        if "tiled_camera" not in sensors:
            raise ValueError("Frame recording needs an onboard 'tiled_camera'; this task has none")
        self.sensor = sensors["tiled_camera"]
        self.depth_term = None
        manager = getattr(self.base, "observation_manager", None)
        if manager is not None and "depth" in manager._group_obs_term_names.get("policy", []):
            names = manager._group_obs_term_names["policy"]
            self.depth_term = manager._group_obs_term_cfgs["policy"][names.index("depth")]
        camera_cfg = self.base.cfg.scene.tiled_camera
        hfov = 2 * float(np.arctan(camera_cfg.spawn.horizontal_aperture / 2 / camera_cfg.spawn.focal_length))
        mask = (self.depth_term.params.get("own_body_mask") if self.depth_term is not None else None)
        output = self.sensor.data.output
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.depth_lut = (plt.get_cmap("magma")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        (self.output_dir / "frames").mkdir(exist_ok=True)
        return dict(
            hfov_rad=hfov, depth_range_m=10.0, own_body_mask=list(mask) if mask else None,
            depth_source="policy observation" if self.depth_term is not None else "sensor depth, 0-10 m",
            has_rgb="rgb" in output, resolution=[int(v) for v in as_numpy(output["depth"]).shape[1:3]],
            stale_after_reset=getattr(self.base.cfg, "num_rerenders_on_reset", 0) == 0,
        )

    def _depth_image(self):
        """Depth in [0, 1] (0 near, 1 = 10 m or no hit) as the policy sees it, shape (H, W)."""
        raw = as_numpy(self.sensor.data.output["depth"])[self.env_id]
        height, width = raw.shape[:2]
        if self.depth_term is not None:
            value = self.depth_term.func(self.base, **self.depth_term.params)
            if self.depth_term.scale is not None:
                value = value * self.depth_term.scale
            return as_numpy(value)[self.env_id].reshape(height, width)
        raw = np.nan_to_num(raw.reshape(height, width), nan=10.0, posinf=10.0, neginf=0.0)
        return np.clip(raw, 0.0, 10.0) / 10.0

    def _save_frames(self, stem):
        from PIL import Image
        depth = self._depth_image()
        Image.fromarray(self.depth_lut[np.clip(depth * 255, 0, 255).astype(int)]).save(self.output_dir / "frames" / f"{stem}_depth.png")
        if self.camera["has_rgb"]:
            rgb = as_numpy(self.sensor.data.output["rgb"])[self.env_id][..., :3]
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(self.output_dir / "frames" / f"{stem}_rgb.png")
        return stem

    def _before_reset(self, env_ids, *args, **kwargs):
        if self.in_step and self.current is not None and self.env_id in as_numpy(env_ids):
            self._sample(terminal=True)
            manager = self.base.termination_manager
            reasons = [name for name in manager.active_terms
                       if bool(as_numpy(manager.get_term(name))[self.env_id])]
            self._finish(", ".join(reasons) or "reset")
        return self.original_reset(env_ids, *args, **kwargs)

    def reset(self, **kwargs):
        if self.current is not None:
            self._finish("external_reset")
        result = self.env.reset(**kwargs)
        self._sample()
        return result

    def _sample(self, terminal=False):
        robot = self.base.scene["robot"]
        pos = as_numpy(robot.data.root_link_pos_w)[self.env_id]
        yaw = float(as_numpy(robot.data.heading_w)[self.env_id])
        command = self.base.command_manager.get_term("target_pose")
        goal = as_numpy(command.pos_command_w)[self.env_id]
        goal_yaw = float(as_numpy(command.heading_command_w)[self.env_id])
        episode_start = self.current is None
        if episode_start:
            self.current = {"episode": len(self.episodes), "start_step": self.step_index,
                            "points": [], "info": [], "frames": [], "outcome": "incomplete"}
        t = (self.step_index - self.current["start_step"]) * self.base.step_dt
        point = [float(t), float(pos[0]), float(pos[1]), float(yaw),
                 float(goal[0]), float(goal[1]), goal_yaw]
        self.current["points"].append(point)
        # The first point of an episode has no action yet; the others carry this step's action and reward.
        action = None if episode_start or self.action is None else [float(a) for a in self.action[self.env_id]]
        reward_buf = getattr(self.base, "reward_buf", None)
        reward = None if episode_start or reward_buf is None else float(as_numpy(reward_buf)[self.env_id])
        stale = bool(episode_start and self.camera and self.camera["stale_after_reset"])
        self.current["info"].append({"action": action, "reward": reward, "terminal": terminal, "stale": stale})
        if self.frames:
            index = len(self.current["points"]) - 1
            self.current["frames"].append(self._save_frames(f"e{self.current['episode']:03d}_p{index:05d}"))
        self.writer.writerow([self.current["episode"], self.step_index, t, *pos.tolist(), yaw,
                              float(goal[0]), float(goal[1]), goal_yaw, int(terminal),
                              *(action if action else ["", ""]), "" if reward is None else reward, int(stale)])
        self.csv_file.flush()

    def _finish(self, outcome):
        self.current["outcome"] = outcome
        self.current["path_length_m"] = path_length(self.current["points"])
        self.episodes.append(self.current)
        self.current = None

    def step(self, action):
        self.step_index += 1
        self.action = None if action is None else np.asarray(as_numpy(action), dtype=float).reshape(self.base.num_envs, -1)
        self.in_step = True
        try:
            result = self.env.step(action)
        finally:
            self.in_step = False
        self._sample()
        return result

    def finish(self):
        """Unhook from the environment and export everything, leaving the simulation running."""
        if self.closed:
            return
        self.closed = True
        self.base._reset_idx = self.original_reset
        if self.current is not None:
            self._finish("evaluation_stopped")
        self.csv_file.close()
        terrain = self.base.scene.terrain._terrainManager
        hm = terrain._heightmap_manager
        export_trajectories(self.output_dir, self.episodes, hm.heightmap,
                            terrain.rock_mask, hm.min_x, hm.min_y, hm.resolution_in_m,
                            camera=self.camera, step_dt=self.base.step_dt, title=self.title)

    def close(self):
        if getattr(self, "env_closed", False):
            return
        self.env_closed = True
        try:
            self.finish()
        finally:
            self.env.close()


def episode_map(points, heights, rocks, min_x, min_y, resolution):
    """Terrain crop around an episode: RGBA image, its world extent, and square view bounds (low, high)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    pts = np.asarray(points)
    coords = np.concatenate([pts[:, 1:3], pts[:, 4:6]])
    low, high = coords.min(axis=0) - 3, coords.max(axis=0) + 3
    side = max(float(np.max(high - low)), 10.0)
    center = (low + high) / 2
    low, high = center - side / 2, center + side / 2
    x0, y0 = np.floor((low - [min_x, min_y]) / resolution).astype(int)
    x1, y1 = np.ceil((high - [min_x, min_y]) / resolution).astype(int) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(heights.shape[1], x1), min(heights.shape[0], y1)
    if x1 > x0 and y1 > y0:
        crop = np.asarray(heights[y0:y1, x0:x1])
        mask = np.asarray(rocks[y0:y1, x0:x1])
        extent = [min_x + x0 * resolution, min_x + x1 * resolution,
                  min_y + y0 * resolution, min_y + y1 * resolution]
    else:
        # Episode entirely off the terrain map: plot it on a blank background.
        crop, mask = np.full((1, 1), np.nan), np.zeros((1, 1))
        extent = [low[0], high[0], low[1], high[1]]
    valid = crop[np.isfinite(crop)]
    norm = Normalize(float(valid.min()), float(valid.max()) + 1e-6) if valid.size else Normalize(0, 1)
    rgba = plt.get_cmap("gist_earth")(norm(np.nan_to_num(crop)))
    rgba[~np.isfinite(crop)] = [0.9, 0.9, 0.9, 1]
    rgba[mask > 0] = [0.2, 0.2, 0.2, 1]
    return rgba, extent, low, high


def export_snapshot_summary(output_dir, episode, rgba, extent, low, high, camera, snapshots=8, title=None):
    """One-screen figure: map with numbered positions, and the depth/RGB frames seen at those positions.

    Snapshots are evenly spaced over the episode, skipping a stale first frame and always including the
    final frame. Returns the saved path, or None if the episode has no frames.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    output_dir = Path(output_dir)
    frames = episode.get("frames") or []
    pts = np.asarray(episode["points"])
    if not frames or len(frames) != len(pts):
        return None
    info = episode.get("info") or [{}] * len(pts)
    first = 1 if len(pts) > 1 and info[0].get("stale") else 0
    picks = sorted(set(np.linspace(first, len(pts) - 1, min(snapshots, len(pts) - first)).round().astype(int).tolist()))
    has_rgb = bool(camera and camera.get("has_rgb"))
    columns = 4
    blocks = math.ceil(len(picks) / columns)
    rows_per_block = 2 if has_rgb else 1
    fig = plt.figure(figsize=(22, 4.4 * blocks * rows_per_block / 2 + 3.2), facecolor="white")
    grid = fig.add_gridspec(blocks * rows_per_block, 2 + columns, width_ratios=[1.6, 1.6] + [1] * columns,
                            wspace=.08, hspace=.28)
    ax = fig.add_subplot(grid[:, :2])
    ax.imshow(rgba, origin="lower", extent=extent)
    ax.plot(pts[:, 1], pts[:, 2], color="#00bfff", lw=2.2, zorder=3)
    ax.scatter(*pts[0, 1:3], c="#00aa44", s=90, zorder=5, label="Start")
    ax.scatter(*pts[0, 4:6], c="#ffcc00", edgecolors="black", marker="*", s=260, zorder=5, label="Goal")
    for n, k in enumerate(picks, start=1):
        x, y, yaw = pts[k, 1], pts[k, 2], pts[k, 3]
        ax.annotate("", xy=(x + .9 * math.cos(yaw), y + .9 * math.sin(yaw)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color="#ef4939", lw=1.6), zorder=6)
        ax.scatter(x, y, s=210, c="white", edgecolors="#111", zorder=7)
        ax.text(x, y, str(n), ha="center", va="center", fontsize=9, fontweight="bold", zorder=8)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel="World X (m)", ylabel="World Y (m)")
    ax.set_aspect("equal"); ax.grid(alpha=.15); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Numbered circles: where each camera snapshot was taken (arrow = heading)", fontsize=10)
    for n, k in enumerate(picks, start=1):
        block, col = divmod(n - 1, columns)
        dist = math.hypot(pts[k, 1] - pts[k, 4], pts[k, 2] - pts[k, 5])
        kinds = [("depth", "Depth (policy input)")] + ([("rgb", "RGB")] if has_rgb else [])
        for r, (kind, label) in enumerate(kinds):
            tile = fig.add_subplot(grid[block * rows_per_block + r, 2 + col])
            image = np.asarray(Image.open(output_dir / "frames" / f"{frames[k]}_{kind}.png"))
            tile.imshow(image, interpolation="nearest")
            if kind == "depth" and camera and camera.get("own_body_mask"):
                r0, r1, c0, c1 = camera["own_body_mask"]
                tile.add_patch(Rectangle((c0 - .5, r0 - .5), c1 - c0, r1 - r0, fill=False, ec="#39d0ff", ls="--", lw=1))
            tile.set_xticks([]); tile.set_yticks([])
            end = " · END" if info[k].get("terminal") else ""
            tile.set_title(f"#{n}  t={pts[k, 0]:.1f} s  goal {dist:.1f} m{end}\n{label}" if r == 0 else label,
                           fontsize=9, loc="left")
    heading = title or f"Episode {episode['episode']}"
    fig.suptitle(f"{heading} — {episode['outcome']} · path {episode['path_length_m']:.1f} m · {pts[-1, 0]:.1f} s"
                 f"\nDepth colours: dark = near, bright = 10 m or no hit" +
                 (" · dashed box = blanked own-body region" if camera and camera.get("own_body_mask") else ""),
                 fontsize=13, y=.995)
    path = output_dir / f"episode_{episode['episode']:03d}_summary.png"
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
    return path


def export_trajectories(output_dir, episodes, heights, rocks, min_x, min_y, resolution, camera=None, step_dt=0.2,
                        title=None):
    """Export plots and a browser viewer. Grid rows are world Y.

    With camera frames, ``index.html`` loads them from ``frames/`` next to it; keep the folder together.
    Episodes with frames also get a one-screen ``episode_NNN_summary.png``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    (output_dir / "trajectory.json").write_text(json.dumps(episodes, indent=2))
    views = []
    for episode in episodes:
        pts = np.asarray(episode["points"])
        if not len(pts):
            continue
        rgba, extent, low, high = episode_map(pts, heights, rocks, min_x, min_y, resolution)
        buffer = io.BytesIO()
        plt.imsave(buffer, np.flipud(rgba), format="png")
        view = dict(episode, extent=extent, bounds=[*low.tolist(), *high.tolist()],
                    image="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
        views.append(view)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(rgba, origin="lower", extent=extent)
        ax.plot(pts[:, 1], pts[:, 2], color="#00bfff", lw=2, label="Rover path")
        ax.scatter(*pts[0, 1:3], c="#00aa44", s=85, label="Start", zorder=4)
        ax.scatter(*pts[-1, 1:3], c="#ed4b35", marker="X", s=90, label="End", zorder=4)
        ax.scatter(*pts[0, 4:6], c="#ffcc00", edgecolors="black", marker="*", s=220, label="Goal", zorder=4)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel="World X (m)", ylabel="World Y (m)",
               title=f"Episode {episode['episode']} — {episode['outcome']}\nPath {episode['path_length_m']:.2f} m • {pts[-1, 0]:.1f} s")
        ax.set_aspect("equal"); ax.legend(loc="upper right"); ax.grid(alpha=.15)
        fig.tight_layout(); fig.savefig(output_dir / f"episode_{episode['episode']:03d}.png", dpi=150); plt.close(fig)
        export_snapshot_summary(output_dir, episode, rgba, extent, low, high, camera, title=title)
    template = Path(__file__).with_name("trajectory_viewer.html").read_text()
    (output_dir / "index.html").write_text(template.replace("__TRAJECTORY_DATA__", json.dumps(views))
                                           .replace("__CAMERA_DATA__", json.dumps(camera))
                                           .replace("__STEP_DT__", json.dumps(step_dt)))
    print(f"[INFO] Saved top-down trajectories to {output_dir / 'index.html'}")


class ParallelTrajectoryRecorder(gym.Wrapper):
    """Record every parallel rover with separate reset-safe traces and a shared map."""

    def __init__(self, env, output_dir, frames=False):
        self.output_dir = Path(output_dir)
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError("Choose an empty parallel trajectory output directory")
        self.recorders = []
        for env_id in range(env.unwrapped.num_envs):
            env = TrajectoryRecorder(env, self.output_dir / f"rover_{env_id:03d}", env_id, frames=frames)
            self.recorders.append(env)
        super().__init__(env)
        self.closed = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        terrain = self.env.unwrapped.scene.terrain._terrainManager
        hm = terrain._heightmap_manager
        # CPU arrays remain valid after simulator shutdown.
        heights, rocks = hm.heightmap, terrain.rock_mask
        min_x, min_y, resolution = hm.min_x, hm.min_y, hm.resolution_in_m
        self.env.close()
        export_parallel_overview(self.output_dir, self.recorders, heights, rocks, min_x, min_y, resolution)


def export_parallel_overview(output_dir, recorders, heights, rocks, min_x, min_y, resolution):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output_dir = Path(output_dir)
    valid = heights[np.isfinite(heights)]
    rgba = plt.get_cmap("gist_earth")(Normalize(valid.min(), valid.max())(np.nan_to_num(heights)))
    rgba[~np.isfinite(heights)] = [.9, .9, .9, 1]
    rgba[rocks > 0] = [.2, .2, .2, 1]
    extent = [min_x, min_x + heights.shape[1] * resolution,
              min_y, min_y + heights.shape[0] * resolution]
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(rgba, origin="lower", extent=extent)
    colors = plt.get_cmap("tab10")
    for i, recorder in enumerate(recorders):
        color = colors(i % 10)
        for j, episode in enumerate(recorder.episodes):
            p = np.asarray(episode["points"])
            if not len(p):
                continue
            ax.plot(p[:, 1], p[:, 2], color=color, lw=2.5, label=f"Rover {i}" if j == 0 else None)
            ax.scatter(*p[0, 1:3], color=color, edgecolor="white", s=50, zorder=5)
            ax.scatter(*p[0, 4:6], color=color, edgecolor="black", marker="*", s=120, zorder=5)
            if j == 0:
                ax.annotate(f"R{i}", p[0, 1:3], xytext=(5, 6), textcoords="offset points",
                            color="black", bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
    ax.set(xlabel="World X (m)", ylabel="World Y (m)",
           title=f"{len(recorders)} parallel rovers on the shared terrain\nDots: episode starts • Stars: goals • Lines: recorded routes (resets separated)")
    ax.set_aspect("equal"); ax.legend(); fig.tight_layout()
    fig.savefig(output_dir / "parallel_overview.png", dpi=150); plt.close(fig)
    cards = "".join(f'<section><h2>Rover {i}</h2><a href="rover_{i:03d}/index.html">Open episode replay</a>'
                    f'<img src="rover_{i:03d}/episode_000.png" alt="Rover {i}, first episode"></section>'
                    for i in range(len(recorders)))
    (output_dir / "index.html").write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Parallel rover paths</title><style>body{font:16px system-ui;background:#111923;color:#eef3f8;max-width:1300px;margin:30px auto;padding:20px}img{width:100%;border-radius:8px}a{color:#6bceff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:20px}</style>
<h1>Parallel rover paths</h1><p>All rovers ran simultaneously on the same fixed terrain. Each rover has its own start, goal, and episode resets. This overview combines routes across the recording; it is not a single-time snapshot.</p>
<img src="parallel_overview.png" alt="All rover paths on the shared terrain">
<h2>Local views — first episode for each rover</h2><div class="grid">''' + cards + '</div></html>')
