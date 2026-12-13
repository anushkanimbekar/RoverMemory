"""Completed-episode navigation metrics, independent of reward magnitudes."""
import csv
import json
import math
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
from scipy.ndimage import distance_transform_edt

from rover_envs.utils.trajectory import as_numpy

OUTCOMES = ("success", "collision", "timeout", "far_from_target")
# Detour ratio = shortest path around rocks / straight-line start-goal distance.
DETOUR_BINS = (("low", 0.0, 1.2), ("mid", 1.2, 1.5), ("high", 1.5, math.inf))
NEAR_MISS_M = 0.10
STUCK_SPEED_MPS = 0.05
REVERSE_SPEED_MPS = 0.05
# Action index 0 is the commanded linear velocity (AckermannAction).
COMMANDED_SPEED_MPS = 0.1


def outcome_code(row):
    """One-letter outcome: S(uccess), C(ollision), F(ar from target), T(imeout), ? otherwise."""
    for key, code in (("success", "S"), ("collision", "C"), ("far_from_target", "F"), ("timeout", "T")):
        if row.get(key):
            return code
    return "?"


def detour_bin(ratio):
    for name, low, high in DETOUR_BINS:
        if low <= ratio < high:
            return name
    return None


def _mean(rows, key, where=lambda r: True):
    values = [r[key] for r in rows if r.get(key) is not None and where(r)]
    return float(np.mean(values)) if values else None


def summarize(episodes):
    if not episodes:
        return {}
    rows = list(episodes)
    result = {"Window_episodes": len(rows)}

    def put(name, value):
        if value is not None:
            result[name] = value

    for key in OUTCOMES:
        result[key.capitalize() + "_rate_pct"] = 100 * np.mean([r[key] for r in rows])
    put("Episode_duration_s_mean", _mean(rows, "duration_s"))
    put("Path_length_m_mean", _mean(rows, "path_length_m"))
    failed = lambda r: not r["success"]
    success = lambda r: r["success"]

    # Goal approach: separates "never got there" from "got there but could not align".
    if all("reached_goal_position" in r for r in rows):
        reached = [r["reached_goal_position"] for r in rows]
        result["Reached_goal_position_rate_pct"] = 100 * np.mean(reached)
        result["Timeout_at_goal_misaligned_pct"] = 100 * np.mean([r["timeout"] and r["reached_goal_position"] for r in rows])
        result["Timeout_never_reached_goal_pct"] = 100 * np.mean([r["timeout"] and not r["reached_goal_position"] for r in rows])
        put("Failed_min_goal_distance_m_mean", _mean(rows, "min_goal_distance_m", failed))
        put("Failed_final_goal_distance_m_mean", _mean(rows, "final_goal_distance_m", failed))
        # Only failures: successes often pass closest to the goal before turning to align.
        # Best heading reached inside the radius shows how close a failed alignment came.
        errors = [r["best_heading_error_in_radius_rad"] for r in rows if r["reached_goal_position"] and not r["success"]]
        if errors:
            result["Reached_but_failed_heading_error_deg_mean"] = float(np.degrees(np.mean(errors)))
        alignment = [r["duration_s"] - r["first_reached_goal_s"] for r in rows
                     if r["success"] and r.get("first_reached_goal_s") is not None]
        if alignment:
            result["Success_alignment_time_s_mean"] = float(np.mean(alignment))

    # Efficiency relative to the shortest path around rocks, not the straight line.
    put("SPL_mean", _mean(rows, "spl"))
    put("Progress_ratio_mean", _mean(rows, "progress_ratio"))
    put("Failed_progress_ratio_mean", _mean(rows, "progress_ratio", failed))
    put("Success_time_to_goal_s_mean", _mean(rows, "duration_s", success))
    extra = [max(0.0, r["path_length_m"] - r["shortest_path_m"]) for r in rows if r["success"] and r.get("shortest_path_m")]
    if extra:
        result["Success_extra_path_vs_shortest_m_mean"] = float(np.mean(extra))

    # Clearance from the rock map.
    put("Min_rock_distance_m_mean", _mean(rows, "min_rock_distance_m"))
    clearance = [r["min_footprint_clearance_m"] for r in rows if r.get("min_footprint_clearance_m") is not None]
    if clearance:
        result["Min_footprint_clearance_m_mean"] = float(np.mean(clearance))
        result["Min_footprint_clearance_m_worst"] = float(min(clearance))
        result["Near_miss_rate_pct"] = 100 * np.mean([
            not r["collision"] and r["min_footprint_clearance_m"] < NEAR_MISS_M
            for r in rows if r.get("min_footprint_clearance_m") is not None])

    # Difficulty breakdown.
    for name, _, _ in DETOUR_BINS:
        group = [r for r in rows if r.get("detour_ratio") is not None and detour_bin(r["detour_ratio"]) == name]
        if group:
            result[f"Detour_{name}/Episodes"] = len(group)
            result[f"Detour_{name}/Success_rate_pct"] = 100 * np.mean([r["success"] for r in group])

    # Behaviour.
    put("Stuck_time_pct_mean", _mean(rows, "stuck_time_pct"))
    put("Blocked_time_pct_mean", _mean(rows, "blocked_time_pct"))
    put("Reversing_time_pct_mean", _mean(rows, "reversing_time_pct"))
    put("Action_jitter_mean", _mean(rows, "action_jitter"))

    # Reward composition: each term's share of the summed absolute episode reward.
    terms = [r["reward_terms"] for r in rows if r.get("reward_terms")]
    if terms:
        totals = {name: float(np.sum([t.get(name, 0.0) for t in terms])) for name in terms[0]}
        scale = sum(abs(v) for v in totals.values())
        for name, total in totals.items():
            result[f"Reward_share/{name}_pct"] = 100 * total / scale if scale else 0.0
        result["Episode_return_mean"] = float(np.mean([sum(t.values()) for t in terms]))
    return result


class EpisodeMetrics(gym.Wrapper):
    """Log completed episodes, measuring terminal poses before Isaac Lab auto-reset.

    ``footprint`` is the (x_min, x_max, y_min, y_max) box in the root frame, x forward. The default
    is the AAU rover's wheel envelope measured from the simulated model: wheel centres span
    x -0.400..+0.443 m and y +-0.389 m, plus the 0.1 m wheel radius and ~0.05 m half wheel width.
    """

    def __init__(self, env, log_dir, window=100, footprint=(-0.50, 0.54, -0.44, 0.44), pair_stats_interval=200):
        super().__init__(env)
        if window < 1:
            raise ValueError("metrics window must be positive")
        from torch.utils.tensorboard import SummaryWriter
        self.base = env.unwrapped
        self.log_dir = Path(log_dir)
        self.window = deque(maxlen=window)
        self.writer = SummaryWriter(str(log_dir), filename_suffix=".navigation", flush_secs=10)
        self.records = (self.log_dir / "navigation_episodes.jsonl").open("w")
        n = self.base.num_envs
        self.prev = np.zeros((n, 2)); self.prev_heading = np.zeros(n)
        self.length = np.zeros(n); self.steps = np.zeros(n, dtype=int)
        self.min_rock = np.full(n, np.inf); self.min_footprint = np.full(n, np.inf)
        self.initial_distance = np.zeros(n); self.shortest = np.zeros(n); self.geodesic_source = np.zeros(n, dtype=bool)
        self.pair_ids = np.full(n, -1)
        self.min_goal = np.full(n, np.inf); self.first_reach = np.full(n, -1); self.best_heading = np.full(n, np.inf)
        self.stuck = np.zeros(n, dtype=int); self.reversing = np.zeros(n, dtype=int); self.blocked = np.zeros(n, dtype=int)
        self.jitter = np.zeros(n); self.jitter_steps = np.zeros(n, dtype=int)
        self.prev_action = None; self.has_prev_action = np.zeros(n, dtype=bool); self.action = None
        self.ready = np.zeros(n, dtype=bool)
        self.reset_ids = set(); self.in_step = False; self.global_step = 0; self.total = 0; self.closed = False
        self.validation_rows = None
        self.validation_seen = set()
        self.pair_stats = {}
        self.pair_stats_interval = pair_stats_interval
        self.success_threshold = self._success_threshold()
        terrain = self.base.scene.terrain._terrainManager
        hm = terrain._heightmap_manager
        self.resolution = hm.resolution_in_m
        self.offset = np.array([hm.min_x, hm.min_y])
        self.distance = (distance_transform_edt(~terrain.rock_mask.astype(bool)) * self.resolution
                         if np.any(terrain.rock_mask) else None)
        # Footprint perimeter in the root frame (x forward), sampled every <= 0.1 m.
        x0, x1, y0, y1 = footprint
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        self.footprint = np.concatenate([
            a + np.linspace(0, 1, math.ceil(np.linalg.norm(b - a) / .1), endpoint=False)[:, None] * (b - a)
            for a, b in zip(corners[:-1], corners[1:])])
        self.original_reset = self.base._reset_idx
        self.base._reset_idx = self._before_reset
        self.writer.add_text("Navigation/Definitions", (
            f"Window: last {window} completed episodes; rates in percent; simultaneous outcomes may overlap. "
            f"Reached goal position: within the {self.success_threshold} m success radius at any control step "
            "(success additionally needs heading alignment). Timeout_at_goal_misaligned + Timeout_never_reached_goal = Timeout. "
            "Reached_but_failed_heading_error: smallest heading error achieved inside the radius, for episodes that "
            "reached it but failed. Success_alignment_time: duration minus time of first entering the radius. "
            "Shortest path: geodesic around rocks on the conservative planning grid for obstacle-pair tasks, "
            "else the straight line. SPL = success x shortest / max(path, shortest). Progress ratio = "
            "(shortest-path distance at start - at end) / at start. Detour ratio bins: "
            + ", ".join(f"{name} [{low}, {high})" for name, low, high in DETOUR_BINS) + ". "
            f"Footprint clearance: box x {x0}..{x1}, y {y0}..{y1} m (root frame) to the rock map, minus half a "
            f"grid cell (unbiased, about +-one cell accurate); near miss: clearance < {NEAR_MISS_M} m without collision. Stuck: speed < "
            f"{STUCK_SPEED_MPS} m/s; blocked: stuck while commanding > {COMMANDED_SPEED_MPS} m/s; reversing: backward speed > {REVERSE_SPEED_MPS} m/s. Action jitter: mean "
            "L1 change between consecutive actions. Reward_share: term's episode sum / sum of |all term sums|."), 0)

    def _success_threshold(self):
        try:
            return float(self.base.termination_manager.get_term_cfg("is_success").params["threshold"])
        except (AttributeError, KeyError, ValueError):
            return 0.18

    def _lookup(self, grid, xy):
        """Grid value at world XY; NaN off the map."""
        cell = np.floor((xy - self.offset) / self.resolution).astype(int)
        valid = (cell >= 0).all(axis=-1) & (cell[..., 0] < grid.shape[1]) & (cell[..., 1] < grid.shape[0])
        result = np.full(xy.shape[:-1], np.nan)
        result[valid] = grid[cell[valid][:, 1], cell[valid][:, 0]]
        return result

    def _measure(self):
        """Current pose, goal error, and rock distances for every environment."""
        robot = self.base.scene["robot"]
        xy = as_numpy(robot.data.root_link_pos_w)[:, :2].astype(float)
        heading = as_numpy(robot.data.heading_w).astype(float)
        command = self.base.command_manager.get_term("target_pose")
        goal = as_numpy(command.pos_command_w)[:, :2]
        heading_error = (as_numpy(command.heading_command_w) - heading + np.pi) % (2 * np.pi) - np.pi
        m = dict(xy=xy, heading=heading, goal=goal, goal_distance=np.linalg.norm(goal - xy, axis=1),
                 heading_error=heading_error, rock=np.full(len(xy), np.nan), footprint=np.full(len(xy), np.nan))
        if self.distance is not None:
            m["rock"] = self._lookup(self.distance, xy)
            c, s = np.cos(heading)[:, None], np.sin(heading)[:, None]
            points = xy[:, None] + np.stack([c * self.footprint[:, 0] - s * self.footprint[:, 1],
                                             s * self.footprint[:, 0] + c * self.footprint[:, 1]], axis=-1)
            with np.errstate(all="ignore"):
                # Pixel-centre distances; subtracting half a cell makes the estimate unbiased.
                m["footprint"] = np.nanmin(self._lookup(self.distance, points), axis=1) - self.resolution / 2
        return m

    def _geodesic(self, ids, xy):
        """Shortest path around rocks to each env's goal, or None if the task has no geodesic fields."""
        terrain = self.base.scene.terrain
        fields = getattr(terrain, "geodesic_fields", None)
        if fields is None:
            return None
        import torch
        from rover_envs.utils.obstacle_pairs import lookup_geodesic
        pairs = terrain.obstacle_pair_indices[torch.as_tensor(ids, device=fields.device)]
        value = lookup_geodesic(fields, terrain.geodesic_origins, terrain.geodesic_resolution,
                                torch.as_tensor(xy, device=fields.device, dtype=torch.float32), pairs)
        return as_numpy(value).astype(float), as_numpy(pairs).astype(int)

    def _track_extremes(self, ids, m):
        self.min_goal[ids] = np.fmin(self.min_goal[ids], m["goal_distance"][ids])
        inside = m["goal_distance"][ids] < self.success_threshold
        self.first_reach[ids] = np.where(inside & (self.first_reach[ids] < 0), self.steps[ids], self.first_reach[ids])
        self.best_heading[ids] = np.where(inside, np.fmin(self.best_heading[ids], np.abs(m["heading_error"][ids])),
                                          self.best_heading[ids])
        for attr, key in (("min_rock", "rock"), ("min_footprint", "footprint")):
            current = getattr(self, attr)
            current[ids] = np.fmin(current[ids], m[key][ids])

    def _initialize(self, ids, m):
        if len(ids) == 0:
            return
        xy = m["xy"][ids]
        self.prev[ids] = xy; self.prev_heading[ids] = m["heading"][ids]
        self.length[ids] = 0.; self.steps[ids] = 0
        self.min_rock[ids] = np.inf; self.min_footprint[ids] = np.inf; self.min_goal[ids] = np.inf
        self.first_reach[ids] = -1; self.best_heading[ids] = np.inf
        self.stuck[ids] = 0; self.reversing[ids] = 0; self.blocked[ids] = 0; self.jitter[ids] = 0.; self.jitter_steps[ids] = 0
        self.has_prev_action[ids] = False
        straight = m["goal_distance"][ids]
        self.initial_distance[ids] = straight
        geodesic = self._geodesic(ids, xy)
        if geodesic is None:
            self.shortest[ids] = straight; self.geodesic_source[ids] = False; self.pair_ids[ids] = -1
        else:
            value, pairs = geodesic
            self.shortest[ids] = np.where(np.isnan(value), straight, np.fmax(value, straight))
            self.geodesic_source[ids] = ~np.isnan(value); self.pair_ids[ids] = pairs
        self._track_extremes(ids, m)
        self.ready[ids] = True

    def _advance(self, ids, m):
        if len(ids) == 0:
            return
        xy = m["xy"][ids]
        step = xy - self.prev[ids]
        dt = self.base.step_dt
        forward = (step * np.stack([np.cos(self.prev_heading[ids]), np.sin(self.prev_heading[ids])], axis=1)).sum(axis=1)
        self.length[ids] += np.linalg.norm(step, axis=1)
        self.steps[ids] += 1
        stuck = np.linalg.norm(step, axis=1) / dt < STUCK_SPEED_MPS
        self.stuck[ids] += stuck
        self.reversing[ids] += forward / dt < -REVERSE_SPEED_MPS
        if self.action is not None:
            self.blocked[ids] += stuck & (np.abs(self.action[ids, 0]) > COMMANDED_SPEED_MPS)
            if self.prev_action is None:
                self.prev_action = np.zeros_like(self.action)
            with_prev = ids[self.has_prev_action[ids]]
            self.jitter[with_prev] += np.abs(self.action[with_prev] - self.prev_action[with_prev]).sum(axis=1)
            self.jitter_steps[with_prev] += 1
            self.prev_action[ids] = self.action[ids]
            self.has_prev_action[ids] = True
        self._track_extremes(ids, m)
        self.prev[ids] = xy; self.prev_heading[ids] = m["heading"][ids]

    def _row(self, i, terms, m, end_geodesic, reward_terms):
        outcome = lambda name: bool(terms[name][i]) if name in terms else False
        steps = max(1, self.steps[i])
        shortest = float(self.shortest[i])
        if end_geodesic is not None and not np.isnan(end_geodesic):
            remaining = max(float(end_geodesic), float(m["goal_distance"][i]))
        else:
            remaining = float(m["goal_distance"][i])
        finite = lambda x: float(x) if np.isfinite(x) else None
        row = dict(
            env_id=int(i), step=self.global_step,
            success=outcome("is_success"), collision=outcome("collision"),
            timeout=outcome("time_limit"), far_from_target=outcome("far_from_target"),
            duration_s=float(self.steps[i] * self.base.step_dt), path_length_m=float(self.length[i]),
            initial_goal_distance_m=float(self.initial_distance[i]),
            pair_id=int(self.pair_ids[i]) if self.pair_ids[i] >= 0 else None,
            shortest_path_m=shortest, shortest_path_source="geodesic" if self.geodesic_source[i] else "straight_line",
            detour_ratio=shortest / float(self.initial_distance[i]) if self.initial_distance[i] > 0 else None,
            min_goal_distance_m=float(self.min_goal[i]), final_goal_distance_m=float(m["goal_distance"][i]),
            reached_goal_position=bool(self.min_goal[i] < self.success_threshold),
            first_reached_goal_s=float(self.first_reach[i] * self.base.step_dt) if self.first_reach[i] >= 0 else None,
            best_heading_error_in_radius_rad=finite(self.best_heading[i]),
            final_heading_error_rad=float(m["heading_error"][i]),
            progress_ratio=(shortest - remaining) / shortest if shortest > 0 else None,
            min_rock_distance_m=finite(self.min_rock[i]), min_footprint_clearance_m=finite(self.min_footprint[i]),
            stuck_time_pct=100 * float(self.stuck[i]) / steps,
            blocked_time_pct=100 * float(self.blocked[i]) / steps if self.action is not None else None, reversing_time_pct=100 * float(self.reversing[i]) / steps,
            action_jitter=float(self.jitter[i] / self.jitter_steps[i]) if self.jitter_steps[i] else None,
        )
        row["spl"] = (shortest / max(row["path_length_m"], shortest)) if row["success"] and shortest > 0 else 0.0
        if reward_terms is not None:
            row["reward_terms"] = {name: float(values[i]) for name, values in reward_terms.items()}
        return row

    def _before_reset(self, ids, *args, **kwargs):
        indices = np.asarray(as_numpy(ids), dtype=int).reshape(-1)
        if self.in_step:
            tracked = indices[self.ready[indices]]
            m = self._measure()
            self._advance(tracked, m)
            manager = self.base.termination_manager
            terms = {name: as_numpy(manager.get_term(name)) for name in manager.active_terms}
            end = self._geodesic(tracked, m["xy"][tracked]) if len(tracked) else None
            end_by_env = dict(zip(tracked.tolist(), end[0])) if end is not None else {}
            sums = getattr(getattr(self.base, "reward_manager", None), "_episode_sums", None)
            reward_terms = {name: as_numpy(value) for name, value in sums.items()} if sums else None
            for i in tracked:
                row = self._row(i, terms, m, end_by_env.get(int(i)), reward_terms)
                if self.validation_rows is not None:
                    if int(i) not in self.validation_seen:
                        self.validation_rows.append(row)
                        self.validation_seen.add(int(i))
                else:
                    self.window.append(row); self.records.write(json.dumps(row) + "\n"); self.total += 1
                    self._count_pair(row)
            self.reset_ids.update(indices.tolist())
        self.ready[indices] = False
        return self.original_reset(ids, *args, **kwargs)

    def _count_pair(self, row):
        if row["pair_id"] is None:
            return
        stats = self.pair_stats.setdefault(row["pair_id"], dict(detour_ratio=row["detour_ratio"], attempts=0, successes=0, outcomes=""))
        stats["attempts"] += 1; stats["successes"] += int(row["success"])
        stats["outcomes"] = (stats["outcomes"] + outcome_code(row))[-20:]
        if self.total % self.pair_stats_interval == 0:
            self.write_pair_stats()

    def write_pair_stats(self):
        """Per-pair training outcomes; outcomes holds the last 20 as S/C/F/T letters."""
        if not self.pair_stats:
            return
        with (self.log_dir / "pair_stats.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair_id", "detour_ratio", "attempts", "successes", "success_rate_pct", "recent_outcomes"])
            for pair, s in sorted(self.pair_stats.items()):
                writer.writerow([pair, f"{s['detour_ratio']:.3f}" if s["detour_ratio"] else "", s["attempts"],
                                 s["successes"], f"{100 * s['successes'] / s['attempts']:.1f}", s["outcomes"]])

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._initialize(np.arange(self.base.num_envs), self._measure())
        return result

    def step(self, action):
        if self.validation_rows is None:
            self.global_step += 1
        self.action = None if action is None else np.asarray(as_numpy(action), dtype=float).reshape(self.base.num_envs, -1)
        self.reset_ids.clear(); self.in_step = True
        try:
            result = self.env.step(action)
        finally:
            self.in_step = False
        m = self._measure()
        others = np.array([i for i in range(self.base.num_envs) if i not in self.reset_ids and self.ready[i]], dtype=int)
        self._advance(others, m)
        if self.reset_ids:
            self._initialize(np.array(sorted(self.reset_ids), dtype=int), m)
            for key, value in (summarize(self.window) if self.validation_rows is None else {}).items():
                self.writer.add_scalar("Navigation/" + key, value, self.global_step)
            if self.validation_rows is None:
                self.writer.add_scalar("Navigation/Completed_episodes", self.total, self.global_step)
            self.writer.flush(); self.records.flush()
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.base._reset_idx = self.original_reset
        try:
            self.write_pair_stats()
            self.records.close(); self.writer.close()
        finally:
            self.env.close()
