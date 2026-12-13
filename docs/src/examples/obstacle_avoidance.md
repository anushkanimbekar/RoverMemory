# Depth obstacle-avoidance task

Task: `AAURoverEnvDepthObstacle-v0`. Existing task IDs are unchanged.

At scene creation a deterministic bank of 512 start/goal pairs is validated:

- Starts are chosen from the existing safe spawn pool.
- Goal XY is exactly 9 metres from start, with random candidate bearing.
- An actual rock footprint must intersect the middle 60% of the direct centerline.
- Start and goal must be free on a conservative traversability map. Goals are at
  least 7 metres inside the terrain boundary.
- Rocks are expanded by 0.8 m; the existing steep-slope safety mask and missing
  terrain are blocked. Additional coarse-cell-diagonal padding makes the 0.25 m
  planning grid conservative relative to the source raster.
- Four-connected A* must find a route at most 27 metres long. The route must stay
  within 11.5 metres of the goal (the episode's far-from-goal limit is 12 m).
- No valid bank means startup fails; there is no fallback to unobstructed episodes.

Each reset randomly selects a pair. Start and desired goal headings are still random.
The terrain and rock geometry are fixed. Sampling uses seed 12345; the same scene
produces the same bank across runs. This is a finite training distribution, not a
held-out evaluation set. Use separate seeds/maps for a generalization study.

The validation route is never provided to the policy or used as an action/reward.
It is a geometric reachability check, not proof of traversability under the rover's
full dynamics or turning radius. The 0.8 m clearance is an explicit approximate
circular footprint and should be calibrated against the physical robot envelope.

## Training

```bash
python examples/02_training/train.py --task AAURoverEnvDepthObstacle-v0 \
  --num_envs 64 --steps 100000 --checkpoint-interval 5000 --seed 42 --viz none
```

PPO, depth CNN, 64x64 depth input, navigation inputs and reward functions match
`AAURoverEnvDepth-v0`. Logs go to `logs/skrl/rover_ppo_depth_obstacle`.
Initialization saves the bank and sample route diagrams to `outputs/obstacle_pairs_<timestamp>`.

Use `--trajectory-all --trajectory-dir outputs/NEW_DIRECTORY` with evaluation to
inspect actual paths and outcomes. Existing depth checkpoints can be evaluated on
this harder task, but that does not make them trained on obstacle-constrained pairs.

## Shaped variant: `AAURoverEnvDepthObstacleShaped-v0`

Identical to `AAURoverEnvDepthObstacle-v0` (same pairs, observations, PPO config)
except for two reward terms:

- `distance_to_target` uses the **geodesic** distance to the goal (shortest path
  around rocks on the same conservative 0.25 m grid that validated the pairs)
  instead of the straight-line distance, with the same `1 / (1 + 0.11 d^2)` form and
  weight. Driving around a rock now increases this reward instead of decreasing it.
  The value is never below the straight-line distance; 8-connected grid paths can
  overestimate open-ground distances by up to about 8%.
- `rock_proximity` (weight -2, normalized by episode length) ramps linearly from 0 at
  1.1 m to 1 at 0.8 m between the rover origin and the nearest rock pixel.

Both use the terrain rock map, which is privileged information; it enters the reward
only, never the policy observations. Fields are precomputed per pair at startup for
every obstacle-detour task (about 1 s, 25 MB for 576 pairs; the metrics use them too) and rebuilt when `eval.py --scenario-file` replaces
the bank. Logs go to `logs/skrl/rover_ppo_depth_obstacle_shaped`. Compare against the
unshaped task with the same seeds before attributing differences to the reward.

## Isolated variants: no other rovers in the camera

`AAURoverEnvDepthObstacleIsolated-v0` and `AAURoverEnvDepthObstacleShapedIsolated-v0`
are identical to their base tasks except that rovers are hidden from rendering.

Why: all rovers share one terrain. Collisions between rovers are filtered, so they
drive through each other, but every depth camera still renders the other rovers. In
a 64-rover run of a trained policy, another rover was within the 10 m depth range 70%
of the time and inside the camera's view up to 30% of the time (ignoring rock
occlusion). These are "ghost" obstacles with no collision, and they are absent on a
real rover.

How: every robot's meshes are made invisible (physics, contacts and collisions with
rocks are unchanged). Isaac Lab cannot hide robots per camera, so each rover's own
body disappears from its camera too. In simulation the body occupies 7–9 pixels per
frame at the bottom centre of the 64×64 image (rows 56–63, columns 22–32, depending
on steering and suspension). The fixed box rows 55–63, columns 21–33
(`OWN_BODY_MASK_64`, 117 pixels, 2.9%) is set to 0 in the observation. **Apply the same
box to the real camera's 64×64 depth image** so the policy never sees the body in
either domain. The box is only valid for the upright mast camera at 64×64.

Side effects: rovers are invisible in the GUI viewport and recorded videos; use the
trajectory tools to inspect paths. Goal debug markers are not rendered into the depth
image (measured: no change beyond noise), so they stay on.

Policies trained on the non-isolated tasks saw other rovers and their own body, so
compare variants by training each from scratch.

## Easier held-out variant: `AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0`

`ShapedIsolatedHeldout` made easier in three ways:

| | Heldout | SmallNoLowRocks |
|---|---|---|
| Goal distance | 9 m | 6 m (`scene.terrain.goal_distance`; far-from-target cutoff 9 m) |
| Training area | x 0–110 m, 1400 routes | x 0–60 m, 280 routes |
| Validation + test area | x 150–200 m | x 90–200 m |
| Rocks | `mars`, 2000 rocks | `mars_nolowrocks`: the 494 rocks ≤ 25 cm tall removed |

Rocks ≤ 25 cm can be straddled but still ended episodes on contact. Remaining rocks keep their size and place.
The edited rock file is not in git. Rebuild it once per checkout, inside the container:

```bash
T=rover_envs/assets/terrains/mars/terrain1
/isaac-sim/python.sh tools/edit_rocks.py --remove-below 0.25 $T/rocks_merged.usd $T/terrain_only.usd $T/rocks_no_low.usd
```

A rock's height is its top minus the terrain under its centre. The tool drops the mesh's cached PhysX
collision data (`physxCookedData`) so collisions are rebuilt from the edited mesh. Collisions, the
route/reward rock map and the depth image all come from that one mesh. `--scale` can also resize rocks.

Configs exist for `PPO`, `PPO_LSTM`, `PPO_LSTM_MATCHED` and `PPO_LSTM_GATED` (all with entropy 0.005 except `PPO_LSTM`).
The held-out test bank differs from Heldout's, so compare models within this task, not against Heldout numbers.

## Pair counts

`scene.terrain.obstacle_pair_count` (default 512) sets the training bank size and
`scene.terrain.validation_pair_count` reserves extra pairs after it. The generator
continues one deterministic sequence, so the training bank is identical with or
without validation pairs. Both settings, together with `require_obstacle_detour`,
survive `--terrain`. Each launch writes the bank, with each pair's detour ratio
(shortest path around rocks / straight line), to a fresh
`outputs/obstacle_pairs_<timestamp>_<suffix>/` directory and prints the ratio's
quartiles (Mars terrain: 1.08 / 1.17 / 1.22 / 1.47 / 2.76 min to max).

Tests: `python tools/test_obstacle_pairs.py` and `python tools/test_shaped_rewards.py`.
