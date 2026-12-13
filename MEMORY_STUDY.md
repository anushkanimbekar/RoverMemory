# Does a Depth-Only Rover Need Memory?

Code for the course project *Learning Depth-Based Obstacle Avoidance for Planetary Rovers: Feedforward vs.
Recurrent Policies* (Anushka Nimbekar, Virginia Tech, Robot Perception, Fall 2026). It extends RLRoverLab with a
depth-only rock-detour task and compares three PPO policies that differ only in their memory path.

**Result.** On 256 held-out test routes, the feedforward policy beat both memory policies on the original task and on
an easier task. Resetting the matched LSTM's hidden state to zero at every step did not change its score.

| Test success (%) | Feedforward PPO | Matched LSTM | Gated memory |
|---|---|---|---|
| Original task (9 m goals, 200k steps) | **76.6** | 65.2 | 71.9 |
| Easier task (6 m goals, small rocks removed, 400k steps) | **88.7** | 76.2 | 83.6 |
| Easier task, hidden state reset every step | — | 76.2 | 72.7 |

## What this branch adds to RLRoverLab

| Area | Files |
|---|---|
| Depth-only rock-detour task: routes validated so a rock blocks the straight line and a detour exists; geodesic progress reward; rock-proximity penalty; training and held-out map regions; easier variant | `rover_envs/utils/obstacle_pairs.py`, `rover_envs/envs/navigation/utils/terrains/terrain_importer*.py`, `rover_envs/envs/navigation/mdp/{rewards,observations,randomizations}.py`, `rover_envs/envs/navigation/robots/aau_rover/{__init__,env_cfg}.py`, `rover_envs/envs/navigation/rover_env*_cfg.py` |
| Input fixes: the encoder observation slice and the upside-down mast camera (a flag keeps old checkpoints runnable) | `rover_envs/envs/navigation/learning/skrl/models.py`, `rover_envs/envs/navigation/rover_env_camera_cfg.py`, `examples/03_inference/eval.py` |
| Policies: depth CNN with feedforward head, matched LSTM, gated memory | `rover_envs/envs/navigation/learning/skrl/models.py`, `rover_envs/envs/navigation/learning/skrl/configs/rover_ppo*_depth*.yaml` |
| Recurrent PPO that also evaluates with separate policy and value networks (skrl 2.1 fix), and the memory-ablation hook | `rover_envs/learning/agents/skrl.py` |
| Periodic validation on fixed held-out routes with best-checkpoint selection | `rover_envs/learning/validation.py`, `examples/02_training/train.py` |
| Per-episode navigation metrics, trajectory recording and replay viewer | `rover_envs/utils/{episode_metrics,trajectory}.py`, `rover_envs/utils/trajectory_viewer.html`, `examples/03_inference/record_trajectories.py` |
| Fixed-route testing and memory ablation in evaluation | `examples/03_inference/eval.py` (`--scenario-file`, `--scenario-indices`, `--memory-ablation`) |
| Experiment scripts, test banks, scoring, figures | `experiments/`, `tools/score_heldout_test.py`, `tools/score_memory_ablation.py` |
| Unit tests | `tools/test_*.py` |
| Teaser video | `teaser_video/` |

Feature documentation: [obstacle avoidance task](docs/src/examples/obstacle_avoidance.md),
[depth training](docs/src/examples/depth_training.md), [periodic validation](docs/src/examples/periodic_validation.md),
[episode metrics](docs/src/examples/episode_metrics.md), [trajectory recording](docs/src/examples/trajectory_recording.md).

## Tasks and agents

| | Task ID | Agents |
|---|---|---|
| Original task | `AAURoverEnvDepthObstacleShapedIsolatedHeldout-v0` | `PPO`, `PPO_LSTM_MATCHED`, `PPO_LSTM_GATED`, `PPO_LSTM` (earlier unmatched LSTM) |
| Easier task | `AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0` | `PPO`, `PPO_LSTM_MATCHED`, `PPO_LSTM_GATED` |

## Setup

Install RLRoverLab with Docker as described in the [installation guide](https://abmorobotics.github.io/RLRoverLab/installation/installation.html)
(Isaac Sim 6.0.1, Isaac Lab 3.0). All commands below run from the repository root inside the container, where the
simulator's Python is `/isaac-sim/python.sh`. The scripts use that path by default; set `ISAAC_PYTHON` to change it.

The easier task uses a copy of the Mars rocks without rocks of 25 cm or less. Like all USD assets it is not stored in
git; create it once (about 200 MB):

```bash
T=rover_envs/assets/terrains/mars/terrain1
/isaac-sim/python.sh tools/edit_rocks.py --remove-below 0.25 $T/rocks_merged.usd $T/terrain_only.usd $T/rocks_no_low.usd
```

## Reproducing the results

The experiments used one RTX 5090. Training takes about 19 hours per 200k steps; each 256-route test takes about
12 minutes. Every run uses seed 42.

**1. Train** (results in `logs/skrl/`, linked by name in `logs/tb/`):

```bash
bash experiments/train.sh original        # Table II: feedforward, matched LSTM, gated memory (200k steps each)
bash experiments/train.sh original-lstm   # Table II reference row: earlier unmatched LSTM, no entropy bonus
bash experiments/train.sh easier          # Table III: the same three policies on the easier task (400k steps each)
```

**2. Test** each best-validation and final checkpoint on the fixed 256-route test bank of its task:

```bash
# Table II
bash experiments/test_heldout.sh original logs/heldout_test_original \
  "ppo_best PPO logs/tb/ppo_entropy_seed42 best_validation_agent.pt" \
  "ppo_final PPO logs/tb/ppo_entropy_seed42 agent_200000.pt" \
  "lstm_matched_best PPO_LSTM_MATCHED logs/tb/lstm_matched_entropy_seed42 best_validation_agent.pt" \
  "lstm_matched_final PPO_LSTM_MATCHED logs/tb/lstm_matched_entropy_seed42 agent_200000.pt" \
  "lstm_gated_best PPO_LSTM_GATED logs/tb/lstm_gated_entropy_seed42 best_validation_agent.pt" \
  "lstm_gated_final PPO_LSTM_GATED logs/tb/lstm_gated_entropy_seed42 agent_200000.pt" \
  "lstm_orig_best PPO_LSTM logs/tb/lstm_orig_seed42 best_validation_agent.pt" \
  "lstm_orig_final PPO_LSTM logs/tb/lstm_orig_seed42 agent_200000.pt"
python3 tools/score_heldout_test.py logs/heldout_test_original

# Table III
bash experiments/test_heldout.sh easier logs/heldout_test_easier \
  "ppo_best PPO logs/tb/ppo_entropy_small_nolow_seed42 best_validation_agent.pt" \
  "ppo_final PPO logs/tb/ppo_entropy_small_nolow_seed42 agent_400000.pt" \
  "lstm_matched_best PPO_LSTM_MATCHED logs/tb/lstm_matched_entropy_small_nolow_seed42 best_validation_agent.pt" \
  "lstm_matched_final PPO_LSTM_MATCHED logs/tb/lstm_matched_entropy_small_nolow_seed42 agent_400000.pt" \
  "lstm_gated_best PPO_LSTM_GATED logs/tb/lstm_gated_entropy_small_nolow_seed42 best_validation_agent.pt" \
  "lstm_gated_final PPO_LSTM_GATED logs/tb/lstm_gated_entropy_small_nolow_seed42 agent_400000.pt"
python3 tools/score_heldout_test.py logs/heldout_test_easier
```

The scorer prints success, collision and timeout rates per checkpoint and exact McNemar tests between the best
checkpoints. Only the first episode of each rover is scored, because a rover replays its route after finishing.

**3. Memory ablation** (Table IV), after the Table III tests:

```bash
bash experiments/memory_ablation.sh logs/memory_ablation_easier
python3 tools/score_memory_ablation.py --base logs/heldout_test_easier --ablation logs/memory_ablation_easier
```

**4. Figures.** `experiments/figures/tb_scalars.json` is a snapshot of the TensorBoard scalars of the paper's runs.
`python3 experiments/figures/make_figures.py` redraws the architecture, entropy, validation-curve and gate figures
from it. `fetch_tensorboard.py` refreshes the snapshot from a running TensorBoard.

**5. Trajectories and video.** `examples/03_inference/record_trajectories.py` records paths and onboard camera
frames for a run's checkpoints on chosen routes. `teaser_video/` builds the project video from those recordings;
see [teaser_video/narration_script.md](teaser_video/narration_script.md).

### Test banks

`experiments/test_banks/` holds the two 256-route test sets (start and goal positions, start yaw and goal heading
per route). They come from parts of the map never used for training or checkpoint selection:
x ≥ 150 m for the original task and 90 ≤ x ≤ 200 m for the easier task. MD5: `ae773a45…` (original) and `19580638…`
(easier).

### Determinism

Testing is deterministic for a given checkpoint: rerunning a 64-route batch with `experiments/test_heldout.sh`
reproduced the recorded outcome of every route, with and without the memory ablation. Training was run once per
model and was not checked for run-to-run determinism.

## Tests

```bash
for f in tools/test_*.py; do /isaac-sim/python.sh "$f"; done
```

The 35 unit tests cover:
- route validation
- shaped rewards
- the depth mask and encoder input slice
- feedforward and recurrent policy shapes, and state resets at episode boundaries
- validation, episode metrics and trajectory recording

They run in a few seconds and do not launch the simulator.

## Limitations

- One training seed per model.
- Results depend on validation-based checkpoint selection.
- The PPO settings came from the feedforward configuration.
- Depth images are noise-free.
- Simulation only.

The paper discusses each of these.

## Acknowledgments

Built on [RLRoverLab](https://github.com/abmoRobotics/RLRoverLab) by A. B. Mortensen and S. Bøgh (Apache License
2.0), with Isaac Sim, Isaac Lab, skrl and PyTorch. Claude (Anthropic) was used as an AI assistant for writing and
debugging code and documentation; all code and results were reviewed by the author.
