#!/bin/bash
# Train the policies compared in the paper, one after another (seed 42, 64 envs, validation every 100 episodes).
#
#   experiments/train.sh original        feedforward, matched LSTM, gated memory; 9 m goals, 200k steps each
#   experiments/train.sh easier          the same three policies on the easier task; 6 m goals, 400k steps each
#   experiments/train.sh original-lstm   the earlier, unmatched LSTM (Table II reference row; no entropy bonus)
#
# Each run is saved in logs/skrl/<experiment>/<date>_<agent>/ and linked as logs/tb/<name> for TensorBoard and
# for experiments/test_heldout.sh. About 19 h per 200k steps on one RTX 5090.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${ISAAC_PYTHON:-/isaac-sim/python.sh}
COMMON="--num_envs 64 --checkpoint-interval 5000 --seed 42 --validation-interval 100 --viz none"

train() {  # agent task steps name [extra args]
  local agent=$1 task=$2 steps=$3 name=$4; shift 4
  echo "[train] $name ($agent, $task, $steps steps) start $(date -u)"
  $PY examples/02_training/train.py --agent "$agent" --task "$task" --steps "$steps" --tb-name "$name" $COMMON "$@"
  echo "[train] $name done $(date -u)"
}

ORIGINAL=AAURoverEnvDepthObstacleShapedIsolatedHeldout-v0
EASIER=AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0
case "${1:-}" in
  original)
    train PPO              $ORIGINAL 200000 ppo_entropy_seed42          --entropy-loss-scale 0.005
    train PPO_LSTM_MATCHED $ORIGINAL 200000 lstm_matched_entropy_seed42 --entropy-loss-scale 0.005
    train PPO_LSTM_GATED   $ORIGINAL 200000 lstm_gated_entropy_seed42   --entropy-loss-scale 0.005 ;;
  easier)
    train PPO              $EASIER 400000 ppo_entropy_small_nolow_seed42          --entropy-loss-scale 0.005
    train PPO_LSTM_MATCHED $EASIER 400000 lstm_matched_entropy_small_nolow_seed42 --entropy-loss-scale 0.005
    train PPO_LSTM_GATED   $EASIER 400000 lstm_gated_entropy_small_nolow_seed42   --entropy-loss-scale 0.005 ;;
  original-lstm)
    train PPO_LSTM $ORIGINAL 200000 lstm_orig_seed42 ;;
  *)
    sed -n '2,10p' "$0"; exit 1 ;;
esac
