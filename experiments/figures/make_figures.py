"""Make the paper's figures (architecture, entropy fix, validation curves, gate mean) from TensorBoard scalars.

Reads tb_scalars.json next to this script (a snapshot of the runs used in the paper, made with
fetch_tensorboard.py) and writes fig_*.eps and fig_*.png into the same folder.

    python3 experiments/figures/make_figures.py
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

d = json.load(open("tb_scalars.json"))
INK, INK2, GRID, AXIS = "#1f1f1e", "#55544f", "#e3e2dc", "#9a998f"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f8e87"
LIGHT = {BLUE: "#bdd5f3", ORANGE: "#f8cdb9", AQUA: "#b4e6d3", YELLOW: "#f9e0a6"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman"], "ps.useafm": True, "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "ps.fonttype": 42, "lines.linewidth": 1.2})
W = 3.45


def save(fig, name, **kwargs):
    fig.savefig(f"{name}.eps", **kwargs)
    fig.savefig(f"{name}.png", dpi=300, **kwargs)


V, VS = "Validation/Success_rate_pct", "Validation_smoothed/Success_rate_pct"
def xy(run, tag):
    v = d[run][tag]; return [s / 1000 for s, _ in v], [x for _, x in v]

# Fig 1: architecture, top-down
fig, ax = plt.subplots(figsize=(W, 2.35)); ax.set_xlim(0, 3.45); ax.set_ylim(0, 2.35); ax.axis("off")
def box(x, y, w, h, name, line, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=AXIS, lw=0.8))
    lines = line if isinstance(line, list) else [line]
    top = y + h - 0.11
    ax.text(x + w / 2, top, name, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, top - 0.14 - 0.11 * i, l, ha="center", va="center", fontsize=6.6, color=INK2)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
box(0.15, 1.95, 1.45, 0.36, "Inputs", r"$64\times64$ depth, goal, last cmd")
box(1.85, 1.95, 1.45, 0.36, "CNN encoder", "3 conv layers, 60 features")
arrow(1.6, 2.13, 1.85, 2.13)
bw, gap = 1.03, 0.08; xs = [0.08, 0.08 + bw + gap, 0.08 + 2 * (bw + gap)]
box(xs[0], 1.0, bw, 0.46, "Feedforward", ["head sees f", "(no memory)"])
box(xs[1], 1.0, bw, 0.46, "Matched LSTM", ["head sees LSTM(f)", "128 units"])
box(xs[2], 1.0, bw, 0.46, "Gated memory", ["g LSTM(f) +", "(1-g) Linear(f)"])
for x in xs:
    arrow(2.575, 1.95, x + bw / 2, 1.46)
box(1.0, 0.12, 1.45, 0.42, "MLP head", "256-160-128, speed and turn")
for x in xs:
    arrow(x + bw / 2, 1.0, 1.725, 0.54)
save(fig, "fig_arch", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# Fig 2: entropy
fig, ax = plt.subplots(figsize=(W, 2.0))
for run, lab, c, ls in [("ppo_seed42", "PPO, no bonus (seed 42)", GREY, "-"), ("ppo_seed43", "PPO, no bonus (seed 43)", GREY, "--"),
                        ("lstm_seed42", "Original LSTM, no bonus", YELLOW, "-"), ("ppo_entropy_seed42", "PPO, entropy bonus 0.005", BLUE, "-")]:
    x, y = xy(run, VS); ax.plot(x, y, color=c, ls=ls, label=lab, lw=1.3 if c == BLUE else 1.0)
ax.set_xlim(0, 200); ax.set_ylim(0, 100); ax.set_xlabel("Training steps (thousands)"); ax.set_ylabel("Validation success (%)")
ax.legend(loc="upper left", ncol=1, handlelength=1.8)
fig.tight_layout(pad=0.3); save(fig, "fig_entropy"); plt.close(fig)

# Fig 3: validation curves, stacked panels
fig, axes = plt.subplots(2, 1, figsize=(W, 3.5), sharey=True)
for ax, (t, suf, xmax) in zip(axes, [("(a) Original task, 9 m goals", "_seed42", 200), ("(b) Easier task, 6 m goals, no low rocks", "_small_nolow_seed42", 400)]):
    for m, lab, c in [("ppo_entropy", "Feedforward PPO", BLUE), ("lstm_matched_entropy", "Matched LSTM", ORANGE), ("lstm_gated_entropy", "Gated memory", AQUA)]:
        x, y = xy(m + suf, V); ax.plot(x, y, color=LIGHT[c], lw=0.5)
    for m, lab, c in [("ppo_entropy", "Feedforward PPO", BLUE), ("lstm_matched_entropy", "Matched LSTM", ORANGE), ("lstm_gated_entropy", "Gated memory", AQUA)]:
        x, y = xy(m + suf, VS); ax.plot(x, y, color=c, lw=1.1, label=lab)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 100); ax.set_title(t, loc="left", color=INK); ax.set_ylabel("Validation success (%)")
axes[1].set_xlabel("Training steps (thousands)"); axes[1].legend(loc="lower right", handlelength=1.8)
fig.tight_layout(pad=0.3, h_pad=0.6); save(fig, "fig_validation"); plt.close(fig)

# Fig 4: gate mean
fig, ax = plt.subplots(figsize=(W, 1.75))
G = "Memory / Gate mean (policy)"
x, y = xy("lstm_gated_entropy_seed42", G); ax.plot(x, y, color="#7fd0b3", lw=1.0, label="Original task (200k steps)")
x, y = xy("lstm_gated_entropy_small_nolow_seed42", G); ax.plot(x, y, color=AQUA, lw=1.1, label="Easier task (400k steps)")
ax.axhline(0.5, color=AXIS, lw=0.7, ls="--")
ax.set_xlim(0, 400); ax.set_ylim(0, 1); ax.set_xlabel("Training steps (thousands)"); ax.set_ylabel(r"Mean gate $g$ (policy)")
ax.legend(loc="upper right", handlelength=1.8)
fig.tight_layout(pad=0.3); save(fig, "fig_gate"); plt.close(fig)
print("ok")
