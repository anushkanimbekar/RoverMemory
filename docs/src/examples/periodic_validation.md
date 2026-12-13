# Periodic obstacle-navigation validation

Enable it for obstacle-detour PPO training (`AAURoverEnvDepthObstacle-v0` or
`AAURoverEnvDepthObstacleShaped-v0`):

```bash
./isaaclab.sh -p examples/02_training/train.py \
  --task AAURoverEnvDepthObstacle-v0 --agent PPO --num_envs 64 \
  --validation-interval 100 --viz none
```

Use the Python launcher installed in your environment (the container uses
`/isaac-sim/python.sh`). The default interval is 0, which disables validation.

## Schedule and metrics

After at least 100 additional training episodes finish across all rovers,
validation starts at the next PPO rollout/update boundary (60 control steps).
The counter restarts after each check, so the actual interval can exceed 100.
Every check evaluates one complete episode per rover: 64 scenarios with 64 rovers.
The same scenarios, initial yaw angles, and random seed are reused each time.
Actions are the policy's deterministic means. No validation transitions enter
PPO memory, and no optimizer updates are performed during validation.

TensorBoard `Validation/` contains success, collision, timeout, and out-of-range
percentages, episode duration, path length, estimated minimum rock clearance,
and successful time to goal / extra path length when successes occur.
Each point summarizes the entire validation batch, not a rolling window.
With 64 rovers a single check is only 64 episodes, so it is noisy: a 50% success
rate has a 95% interval of roughly 38-62%. `Validation/Success_rate_ci95_low_pct` and
`_high_pct` give the Wilson interval for each check, and `Validation_smoothed/`
averages the rate metrics over the last 5 checks. Once 5 checks exist, the policy with
the best smoothed success is saved as `checkpoints/best_validation_agent.pt`
(skrl's own `best_agent.pt` tracks training reward instead).
`Validation/Training_episodes` records the cumulative training episode count.
The horizontal axis is training control steps, excluding validation steps.
Detailed episode records are in `validation_episodes.jsonl`; fixed scenarios
are in `validation_scenarios.npz` in the run directory.
All [navigation metrics](episode_metrics.md) are reported per check under
`Validation/`, including the goal-approach, SPL, clearance, difficulty and behaviour
tags. `validation_pairs.csv` lists every reserved pair's detour ratio and full outcome
history (S/C/F/T per check); `Validation/Pairs_never_solved_recent` and
`Pairs_always_solved_recent` count pairs with no success, or only successes, over the
last 5 checks.

## Scenario split

The deterministically generated training pairs (`obstacle_pair_count`, default
512) remain the training bank. The generator continues its sequence to produce an
additional pair for each validation rover (`validation_pair_count = num_envs`). These pairs have distinct spawn locations and are never
sampled during training. They are reserved routes on the same terrain; nearby
routes can overlap. This does not measure generalization to unseen terrain.
A final test set should remain separate from validation used to choose models.

## Sharing the simulator

Validation reuses the existing simulation to stay within GPU memory limits.
At the update boundary, unfinished training transitions are marked truncated
(actual terminal conditions are preserved). PPO completes its update, then all
rovers reset onto the validation routes. Unfinished training episodes are not
counted as successes, collisions, or timeouts in `Navigation/`; the cumulative
number is logged as `Navigation/Interrupted_episodes`.

After all validation episodes finish, rovers reset to training routes. Training
random-number-generator states are restored, but simulator trajectories are
not preserved across the reset. Frequent validation adds runtime and interrupts
long training episodes; increase the interval if that becomes disruptive.
Validation does not consume the requested training-step budget.

This trainer currently supports feedforward PPO on obstacle-detour tasks only.
A future recurrent policy needs explicit hidden-state resets/isolation.

## Verification

`tools/test_validation.py` checks deterministic action selection, exclusion from
training records/updates, random-state restoration, one result per rover, the
smoothed best-checkpoint rule, and the confidence interval.
A short simulator run with `--episode-length-s 2 --steps 120 --num_envs 2
--validation-interval 4` exercises two validation passes between PPO updates.
Do not compare metrics from this short diagnostic to full-length episodes.
