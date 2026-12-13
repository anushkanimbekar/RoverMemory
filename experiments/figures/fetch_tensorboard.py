"""Save TensorBoard scalars of the paper's runs to tb_scalars.json (input of make_figures.py).

Needs a running TensorBoard over logs/tb, e.g. inside the container:
    /isaac-sim/python.sh -m tensorboard.main --logdir logs/tb --port 6011 --bind_all
Then:
    python3 experiments/figures/fetch_tensorboard.py [--url http://localhost:6011]
Uses TensorBoard's HTTP API, which is much faster than reading the event files directly.
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

RUNS = ["ppo_seed42", "ppo_seed43", "ppo_entropy_seed42", "lstm_seed42", "lstm_matched_entropy_seed42",
        "lstm_gated_entropy_seed42", "ppo_entropy_small_nolow_seed42", "lstm_matched_entropy_small_nolow_seed42",
        "lstm_gated_entropy_small_nolow_seed42"]
TAGS = ["Validation/Success_rate_pct", "Validation_smoothed/Success_rate_pct", "Memory / Gate mean (policy)",
        "Navigation/Success_rate_pct"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://localhost:6011")
    args = parser.parse_args()
    out = {}
    for run in RUNS:
        for tag in TAGS:
            query = urllib.parse.urlencode({"run": run, "tag": tag})
            try:
                data = json.load(urllib.request.urlopen(f"{args.url}/data/plugin/scalars/scalars?{query}", timeout=60))
            except Exception:
                continue  # not every run logs every tag (only gated runs log the gate mean)
            out.setdefault(run, {})[tag] = [[step, value] for _, step, value in data]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tb_scalars.json")
    with open(path, "w") as f:
        json.dump(out, f)
    for run, tags in out.items():
        print(run, {t: len(v) for t, v in tags.items()})


if __name__ == "__main__":
    main()
