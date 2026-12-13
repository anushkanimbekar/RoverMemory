# Navigation metrics in TensorBoard

Training and evaluation write `Navigation/*` scalars to the same run directory as
SKRL's own logs. `--metrics-window 100` sets the rolling window size. The full
definitions are also stored in the run as the `Navigation/Definitions` text entry.

Only naturally completed episodes enter the window. A reset requested by the caller,
or stopping mid-episode, does not count as a failure. Terminal poses are sampled
before automatic reset; teleport distances are excluded. Simultaneous completions are
added in environment-ID order. Multiple termination flags can occur together, so
outcome rates need not sum to 100%.

## Outcomes

| Tag | Definition |
| --- | --- |
| Success / Collision / Timeout / Far_from_target `_rate_pct` | Episodes with that termination ÷ completed episodes × 100 |
| Completed_episodes, Window_episodes | Cumulative count; number in the current window |
| Episode_duration_s_mean, Path_length_m_mean | Simulated duration; sampled XY travel |

## Goal approach: why episodes fail

Success requires being inside the success radius (0.18 m, read from the `is_success`
term) **and** within 0.1 rad of the goal heading. These tags separate the two.

| Tag | Definition |
| --- | --- |
| Reached_goal_position_rate_pct | Inside the success radius at any control step |
| Timeout_at_goal_misaligned_pct | Timed out after reaching the radius (alignment problem) |
| Timeout_never_reached_goal_pct | Timed out without reaching it (navigation problem). The two sum to Timeout_rate_pct |
| Failed_min/final_goal_distance_m_mean | Closest and final goal distance of failed episodes |
| Reached_but_failed_heading_error_deg_mean | Smallest heading error achieved inside the radius, for episodes that reached it but failed |
| Success_alignment_time_s_mean | Successful episodes: duration − time of first entering the radius. The rover cannot turn on the spot, so it usually passes the goal and loops back to align |

## Efficiency against the shortest feasible path

On obstacle-pair tasks the reference is the **geodesic**: the shortest path around
rocks on the same conservative 0.25 m grid that validated the pair (8-connected, so
open-ground distances can be overestimated by up to about 8%). On other tasks it is the
straight line. Each record stores which one was used in `shortest_path_source`.

| Tag | Definition |
| --- | --- |
| SPL_mean | Success weighted by path length: success × shortest ÷ max(path, shortest) (Anderson et al., 2018) |
| Progress_ratio_mean, Failed_progress_ratio_mean | (shortest-path distance at start − at end) ÷ at start; 1 = at goal, 0 = no progress, negative = farther |
| Success_time_to_goal_s_mean | Duration of successful episodes |
| Success_extra_path_vs_shortest_m_mean | max(0, path − shortest), successes only |

## Clearance

Computed from the terrain's rock mask (0.05 m grid) at every control step.

| Tag | Definition |
| --- | --- |
| Min_rock_distance_m_mean | Closest approach of the rover origin to a rock pixel |
| Min_footprint_clearance_m_mean / _worst | Closest approach of the footprint box to a rock pixel |
| Near_miss_rate_pct | Episodes without collision whose footprint clearance fell below 0.10 m |

The footprint box is x −0.50 … +0.54 m, y ±0.44 m in the root frame (x forward): the
wheel centres measured from the simulated AAU rover (x −0.400 … +0.443, y ±0.389) plus
the 0.1 m wheel radius and an assumed 0.05 m half wheel width. Pass `footprint=` to
`EpisodeMetrics` for another robot. Pixel-centre distances are corrected by half a cell,
so the estimate is unbiased but only accurate to about ±0.05 m; small negative values
mean "touching within map accuracy", not necessarily overlap. The rock mask comes from
projected rock meshes and is not the physics collision geometry.

## Difficulty

Detour ratio = shortest path ÷ straight-line start-goal distance. On the default Mars
bank the training pairs have quartiles of about 1.17 / 1.22 / 1.47 (range 1.08–2.76).

| Tag | Definition |
| --- | --- |
| Detour_low/, Detour_mid/, Detour_high/ `Success_rate_pct`, `Episodes` | Success within ratio bins [1, 1.2), [1.2, 1.5), [1.5, ∞) |

`pair_stats.csv` in the run directory lists each training pair's detour ratio,
attempts, successes and last 20 outcomes (S/C/F/T), rewritten every 200 completed
episodes and on exit.

## Behaviour

| Tag | Definition |
| --- | --- |
| Stuck_time_pct_mean | Share of control steps with speed < 0.05 m/s |
| Blocked_time_pct_mean | Stuck while commanding > 0.1 m/s (action index 0): physically blocked rather than choosing to stop |
| Reversing_time_pct_mean | Share of steps moving backward faster than 0.05 m/s |
| Action_jitter_mean | Mean L1 change between consecutive policy actions |

## Reward composition

Isaac Lab's `Episode_Reward/*` divides episode sums by the episode length in seconds,
on top of the reward functions' own normalization, which makes the values tiny. These
tags use the per-episode term sums the agent actually received.

| Tag | Definition |
| --- | --- |
| Reward_share/&lt;term&gt;_pct | Term's summed episode reward ÷ sum of absolute term sums × 100 (signed) |
| Episode_return_mean | Mean undiscounted episode return |

## Files and caveats

`navigation_episodes.jsonl` holds every completed episode with all fields above;
TensorBoard events carry the `.navigation` suffix. The X axis counts steps since this
process started; on checkpoint resume, windows, counters and the X axis restart.

These are training statistics when running `train.py`, not held-out evaluation rates.
Use `eval.py` with `--scenario-file` (see [Periodic validation](periodic_validation.md))
for policy comparisons.

Tests: `python tools/test_episode_metrics.py` (use the simulator Python).
