"""Score the SmallNoLowRocks memory-ablation test against the unablated baseline.

First episode per env_id only (each env replays its route after finishing); route = batch*64 + env_id.
Paired exact McNemar test vs the same checkpoint without ablation.
Usage: python tools/score_memory_ablation.py [--base DIR] [--ablation DIR]
"""

import argparse
import json
from pathlib import Path

from score_heldout_test import load, mcnemar, rates  # same folder; run as python tools/score_memory_ablation.py

MODELS = ["lstm_matched_best", "lstm_gated_best"]
CONDITIONS = ["reset", "shuffle"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, default=Path("logs/heldout_test_small_nolow"),
                        help="Held-out test results of the unablated checkpoints.")
    parser.add_argument("--ablation", type=Path, default=Path("logs/memory_ablation_small_nolow"),
                        help="Results of experiments/memory_ablation.sh; summary.json is written here.")
    args = parser.parse_args()
    BASE, ABL = args.base, args.ablation
    rows = []
    print(f"{'model':20s} {'condition':9s} {'n':>4s} {'success':>8s} {'collide':>8s} {'timeout':>8s} "
          f"{'lost':>5s} {'gained':>6s} {'p':>8s}")
    for m in MODELS:
        base = load(BASE / m)
        r, n = rates(base)
        print(f"{m:20s} {'none':9s} {n:4d} {r['success']:8.1f} {r['collision']:8.1f} {r['timeout']:8.1f}")
        rows.append({"model": m, "condition": "none", "n": n, **r})
        for c in CONDITIONS:
            abl = load(ABL / f"{m}_{c}")
            if abl is None:
                print(f"{m:20s} {c:9s}  (not finished)")
                continue
            r, n = rates(abl)
            lost, gained, p = mcnemar(base, abl)
            print(f"{m:20s} {c:9s} {n:4d} {r['success']:8.1f} {r['collision']:8.1f} {r['timeout']:8.1f} "
                  f"{lost:5d} {gained:6d} {p:8.2g}")
            rows.append({"model": m, "condition": c, "n": n, **r, "lost": lost, "gained": gained, "p": p})
    ABL.mkdir(parents=True, exist_ok=True)
    (ABL / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
