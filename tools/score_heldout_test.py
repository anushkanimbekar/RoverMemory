"""Score held-out test runs: success, collision and timeout rates, and paired McNemar tests between runs.

Expects the layout written by experiments/test_heldout.sh: <results>/<name>/batch{0..3}/navigation_episodes.jsonl,
one 64-route batch per folder. Each rover replays its route after finishing, so only the first episode per env_id
is scored; route = batch * 64 + env_id.

Usage:
    python tools/score_heldout_test.py logs/heldout_test_easier
    python tools/score_heldout_test.py logs/heldout_test_easier --compare ff_best,lstm_matched_best
"""

import argparse
import itertools
import json
from math import comb
from pathlib import Path


def load(run_dir: Path, batches=4):
    """Return {route: first episode} for a run, or None if any batch is missing."""
    out = {}
    for b in range(batches):
        f = Path(run_dir) / f"batch{b}" / "navigation_episodes.jsonl"
        if not f.exists():
            return None
        for line in f.read_text().splitlines():
            ep = json.loads(line)
            route = b * 64 + ep["env_id"]
            if route not in out or ep["step"] < out[route]["step"]:
                out[route] = ep
    return out


def rates(eps):
    """Percentages of routes ending in success, collision and timeout, and the number of routes."""
    n = len(eps)
    return {k: 100 * sum(bool(e[k]) for e in eps.values()) / n for k in ("success", "collision", "timeout")}, n


def mcnemar(a, b):
    """Routes solved only by a, only by b, and the two-sided exact McNemar p-value on those discordant routes."""
    routes = a.keys() & b.keys()
    only_a = sum(a[r]["success"] and not b[r]["success"] for r in routes)
    only_b = sum(b[r]["success"] and not a[r]["success"] for r in routes)
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path, help="Folder holding one subfolder per tested checkpoint.")
    parser.add_argument("--compare", action="append", default=None,
                        help="Pair of run names 'a,b' to test; repeatable. Default: every pair of *_best runs.")
    args = parser.parse_args()

    runs = {d.name: load(d) for d in sorted(args.results.iterdir()) if d.is_dir()}
    print(f"{'run':28s} {'routes':>6s} {'success':>8s} {'collision':>9s} {'timeout':>8s}")
    for name, eps in runs.items():
        if eps is None:
            print(f"{name:28s}  (incomplete)")
            continue
        r, n = rates(eps)
        print(f"{name:28s} {n:6d} {r['success']:8.1f} {r['collision']:9.1f} {r['timeout']:8.1f}")

    complete = [n for n, e in runs.items() if e is not None]
    pairs = ([tuple(c.split(",")) for c in args.compare] if args.compare
             else list(itertools.combinations([n for n in complete if n.endswith("_best")], 2)))
    if pairs:
        print(f"\n{'a':28s} {'b':28s} {'only a':>6s} {'only b':>6s} {'p':>8s}")
    for a, b in pairs:
        only_a, only_b, p = mcnemar(runs[a], runs[b])
        print(f"{a:28s} {b:28s} {only_a:6d} {only_b:6d} {p:8.3g}")


if __name__ == "__main__":
    main()
