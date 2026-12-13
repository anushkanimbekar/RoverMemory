#!/bin/bash
# Test checkpoints on a task's fixed 256-route held-out test bank (experiments/test_banks/), in 4 batches of 64.
#
#   experiments/test_heldout.sh <original|easier> <results dir> "<name> <agent> <run dir> <checkpoint>" ...
#
# Example (Table III):
#   experiments/test_heldout.sh easier logs/heldout_test_easier \
#     "ppo_best PPO logs/tb/ppo_entropy_small_nolow_seed42 best_validation_agent.pt" \
#     "ppo_final PPO logs/tb/ppo_entropy_small_nolow_seed42 agent_400000.pt"
#
# Results: <results dir>/<name>/batch{0..3}/navigation_episodes.jsonl; score with tools/score_heldout_test.py.
# Deterministic policy actions, seed 0. Set BATCHES="0" to run only the first batch (about 3 minutes).
# Set MEMORY_ABLATION=reset|shuffle to modify the recurrent policy's hidden state at every step.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${ISAAC_PYTHON:-/isaac-sim/python.sh}
case "${1:-}" in
  original) TASK=AAURoverEnvDepthObstacleShapedIsolatedHeldout-v0; BANK=experiments/test_banks/original_task_test256.npz ;;
  easier)   TASK=AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0; BANK=experiments/test_banks/easier_task_test256.npz ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
OUT=$2; shift 2
EXTRA=()
[ -n "${MEMORY_ABLATION:-}" ] && EXTRA=(--memory-ablation "$MEMORY_ABLATION")
mkdir -p "$OUT"
for spec in "$@"; do
  read -r name agent run ckpt <<< "$spec"
  run=$(readlink -f "$run")
  exp=$(dirname "$run")        # eval.py writes a new run folder next to the trained one
  for b in ${BATCHES:-0 1 2 3}; do
    dest=$OUT/$name/batch$b
    if [ -f "$dest/navigation_episodes.jsonl" ]; then echo "[test] $name batch$b already done"; continue; fi
    ids=$(seq -s, $((b * 64)) $((b * 64 + 63)))
    before=$(ls "$exp")
    echo "[test] $name batch$b start $(date -u)"
    code=0
    $PY examples/03_inference/eval.py --task "$TASK" --agent "$agent" --checkpoint "$run/checkpoints/$ckpt" \
      --num_envs 64 --seed 0 --steps 760 --scenario-file "$BANK" --scenario-indices "$ids" --viz none \
      "${EXTRA[@]}" > "$OUT/${name}_batch$b.log" 2>&1 || code=$?
    new=$(comm -13 <(echo "$before") <(ls "$exp") | head -1)
    mkdir -p "$(dirname "$dest")"
    [ -n "$new" ] && mv "$exp/$new" "$dest"
    echo "[test] $name batch$b exit $code -> $dest"
  done
done
