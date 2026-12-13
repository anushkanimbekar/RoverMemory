#!/bin/bash
# Memory ablation (Table IV): rerun the easier task's best recurrent checkpoints on the same 256 test routes with
# the policy's hidden state reset to zero, or replaced by another rover's state, at every step.
#
#   experiments/memory_ablation.sh [results dir]          default results dir: logs/memory_ablation_easier
#
# Then score against the unablated test results:
#   python tools/score_memory_ablation.py --base logs/heldout_test_easier --ablation logs/memory_ablation_easier
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-logs/memory_ablation_easier}
M=logs/tb/lstm_matched_entropy_small_nolow_seed42
G=logs/tb/lstm_gated_entropy_small_nolow_seed42
for cond in reset shuffle; do
  MEMORY_ABLATION=$cond bash experiments/test_heldout.sh easier "$OUT" \
    "lstm_matched_best_$cond PPO_LSTM_MATCHED $M best_validation_agent.pt" \
    "lstm_gated_best_$cond PPO_LSTM_GATED $G best_validation_agent.pt"
done
