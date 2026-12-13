"""Render the frames of the ~3-minute teaser video into teaser_video/build/.

Each segment is either a still image shown for a fixed time or a folder of animation frames.
segments.json lists them in order; assemble.sh (run where ffmpeg exists) turns them into teaser.mp4.

Rover footage comes from fresh rollouts already recorded by examples/03_inference/record_trajectories.py
(best checkpoints, easier task, held-out validation routes). The terrain map was exported once from the
simulator into terrain_map.npz by export_terrain_map.py (heightmap + rock mask).

    python3 teaser_video/build_frames.py
"""
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BUILD = HERE / "build"
W, H, FPS = 1920, 1080, 30

# Dark theme and fixed model colors (reference palette, dark mode, categorical slots 1-3).
BG, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#3a3a3a"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
MODELS = [
    ("ff", "Feedforward PPO", "#338ced",
     "logs/skrl/rover_ppo_depth_obstacle_shaped_isolated_heldout_small_nolowrocks/Nov08_18-03-47_PPO"),
    ("lstm", "Matched LSTM", "#e76624",
     "logs/skrl/rover_ppo_lstm_matched_depth_obstacle_shaped_isolated_heldout_small_nolowrocks/Nov10_16-24-48_PPO_LSTM_MATCHED"),
    ("gated", "Gated memory", "#00a888",
     "logs/skrl/rover_ppo_lstm_gated_depth_obstacle_shaped_isolated_heldout_small_nolowrocks/Nov13_00-50-58_PPO_LSTM_GATED"),
]
COLOR = {k: c for k, _, c, _ in MODELS}
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
FONT_B = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})

segments = []


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_B if bold else FONT), size)


# ---------------------------------------------------------------- slides (matplotlib)

def new_slide(title=None, kicker=None):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    if kicker:
        fig.text(0.06, 0.915, kicker, fontsize=22, color=INK2)
    if title:
        fig.text(0.06, 0.845, title, fontsize=46, weight="bold", color=INK)
    return fig


def bullets(fig, items, x=0.06, y=0.70, size=28, gap=None, width=None):
    """Bulleted paragraphs; y is the top of the first line. Returns the y below the last item."""
    line = size * 1.32 / 72 * 100 / H          # one text line in figure fractions
    for item in items:
        fig.text(x, y, "\u2022", fontsize=size, color=INK2, va="top")
        fig.text(x + 0.022, y, item, fontsize=size, color=INK, va="top", linespacing=1.25)
        y -= line * (item.count("\n") + 1) + line * 0.75
    return y


def save_still(fig, name, seconds):
    path = BUILD / f"{len(segments):02d}_{name}.png"
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)
    segments.append({"name": path.stem, "still": path.name, "seconds": seconds})


def eps_png(eps, dpi=300):
    out = BUILD / "cache" / (Path(eps).stem + ".png")
    if not out.exists():
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=png16m",
                        f"-r{dpi}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={out}", str(eps)],
                       check=True)
    return np.asarray(Image.open(out).convert("RGB"))


def card(fig, image, rect):
    """White card holding a print figure, at rect = [left, bottom, width, height] in figure fractions."""
    ax = fig.add_axes(rect)
    ax.imshow(image)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def frame_png(model, route, step, kind):
    return REPO / MODELS[[m[0] for m in MODELS].index(model)][3] / \
        f"trajectories/best_validation_agent/validation/route_{route}/frames/e000_p{step:05d}_{kind}.png"


def bar_chart(ax, labels, values, colors, ymax=100, ref=None):
    x = np.arange(len(values))
    ax.set_facecolor(BG)
    ax.bar(x, values, width=0.55, color=colors, zorder=3)
    for xi, v in zip(x, values):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=24, color=INK, weight="bold")
    ax.set_xticks(x, labels, fontsize=20, color=INK)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=16, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Test success (%)", fontsize=18)
    if ref is not None:
        ax.axhline(ref[0], color=INK2, linestyle=(0, (6, 4)), linewidth=2, zorder=4)
        ax.text(len(values) - 0.45, ref[0] + 1.2, ref[1], ha="right", va="bottom", fontsize=17, color=INK2)


# ---------------------------------------------------------------- map helpers

TERRAIN = np.load(HERE / "terrain_map.npz")
HEIGHTS, ROCKS = TERRAIN["heights"], TERRAIN["rocks"]
MIN_X, MIN_Y, RES = float(TERRAIN["min_x"]), float(TERRAIN["min_y"]), float(TERRAIN["resolution"])


def terrain_rgb(x0, x1, y0, y1, step=1):
    """RGB of the terrain in world box [x0,x1]x[y0,y1]; row 0 = highest y (image orientation)."""
    i0, i1 = int((x0 - MIN_X) / RES), int(np.ceil((x1 - MIN_X) / RES))
    j0, j1 = int((y0 - MIN_Y) / RES), int(np.ceil((y1 - MIN_Y) / RES))
    i0, j0 = max(i0, 0), max(j0, 0)
    crop = HEIGHTS[j0:j1:step, i0:i1:step]
    rocks = ROCKS[j0:j1:step, i0:i1:step] > 0
    valid = crop[np.isfinite(crop)]
    rgba = plt.get_cmap("gist_earth")(Normalize(valid.min(), valid.max() + 1e-6)(np.nan_to_num(crop)))
    rgba[rocks] = [0.16, 0.15, 0.15, 1]
    extent = (MIN_X + i0 * RES, MIN_X + (i0 + crop.shape[1] * step) * RES,
              MIN_Y + j0 * RES, MIN_Y + (j0 + crop.shape[0] * step) * RES)
    return (rgba[::-1, :, :3] * 255).astype(np.uint8), extent


def load_route(model, route):
    run = REPO / MODELS[[m[0] for m in MODELS].index(model)][3]
    folder = run / f"trajectories/best_validation_agent/validation/route_{route}"
    meta = json.loads((folder / "metadata.json").read_text())
    rows = [r for r in csv.DictReader(open(folder / "trajectory.csv")) if r["episode"] == "0"]
    n = len(list((folder / "frames").glob("e000_p*_rgb.png")))
    rows = rows[:n]
    xy = np.array([[float(r["x_m"]), float(r["y_m"])] for r in rows])
    yaw = np.array([float(r["yaw_rad"]) for r in rows])
    goal = (float(rows[0]["goal_x_m"]), float(rows[0]["goal_y_m"]), float(rows[0]["goal_yaw_rad"]))
    return {"model": model, "folder": folder, "xy": xy, "yaw": yaw, "goal": goal, "n": n,
            "outcome": meta["outcome"], "duration": meta["duration_s"]}


# ---------------------------------------------------------------- rover comparison clip (PIL)

def rover_clip(route, speed, title, subtitle, hold=3.0):
    runs = [load_route(m[0], route) for m in MODELS]
    pts = np.concatenate([r["xy"] for r in runs] + [np.array([r["goal"][:2]]) for r in runs])
    center = (pts.min(0) + pts.max(0)) / 2
    side = max(float(np.max(pts.max(0) - pts.min(0))) + 5.0, 10.0)
    x0, x1 = center[0] - side / 2, center[0] + side / 2
    y0, y1 = center[1] - side / 2, center[1] + side / 2
    rgb, ext = terrain_rgb(x0, x1, y0, y1)
    MAP = 540
    base_map = Image.fromarray(rgb).resize((MAP, MAP), Image.BILINEAR)

    def to_px(x, y):
        return ((x - ext[0]) / (ext[1] - ext[0]) * MAP, (ext[3] - y) / (ext[3] - ext[2]) * MAP)

    PW, GAP = 600, 30
    left0 = (W - 3 * PW - 2 * GAP) // 2
    top_map = 190
    cam = (PW - 20) // 2
    f_title, f_sub, f_name, f_small, f_badge = font(40, True), font(24), font(28, True), font(20), font(24, True)
    steps_per_frame = 5.0 * speed / FPS          # policy runs at 5 Hz
    total = max(r["n"] for r in runs)
    n_frames = int(np.ceil(total / steps_per_frame)) + int(hold * FPS)
    out = BUILD / f"{len(segments):02d}_route{route}"
    out.mkdir(parents=True, exist_ok=True)
    cache = {}

    def camera(model, step, kind):
        key = (model, step, kind)
        if key not in cache:
            cache.clear() if len(cache) > 64 else None
            cache[key] = Image.open(frame_png(model, route, step, kind)).convert("RGB").resize((cam, cam), Image.NEAREST)
        return cache[key]

    for f in range(n_frames):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((left0, 40), title, font=f_title, fill=INK)
        d.text((left0, 98), subtitle, font=f_sub, fill=INK2)
        sim_t = min(f * steps_per_frame, total - 1) / 5.0
        d.text((W - left0, 98), f"t = {sim_t:4.1f} s   ({speed:g}× speed)", font=f_sub, fill=INK2, anchor="ra")
        for i, r in enumerate(runs):
            k = min(int(f * steps_per_frame), r["n"] - 1)
            done = f * steps_per_frame >= r["n"] - 1
            lx = left0 + i * (PW + GAP)
            color = COLOR[r["model"]]
            # name row: color chip + name
            d.rounded_rectangle((lx, 145, lx + 26, 171), 6, fill=color)
            d.text((lx + 38, 143), MODELS[i][1], font=f_name, fill=INK)
            # map with path
            m = base_map.copy()
            md = ImageDraw.Draw(m)
            gx, gy = to_px(*r["goal"][:2])
            md.ellipse((gx - 14, gy - 14, gx + 14, gy + 14), outline="#ffd23f", width=4)
            ga = r["goal"][2]
            md.line((gx, gy, gx + 26 * np.cos(ga), gy - 26 * np.sin(ga)), fill="#ffd23f", width=4)
            sx, sy = to_px(*r["xy"][0])
            md.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), fill=INK, outline=BG, width=2)
            path = [to_px(*p) for p in r["xy"][:k + 1]]
            if len(path) > 1:
                md.line(path, fill=BG, width=9, joint="curve")
                md.line(path, fill=color, width=5, joint="curve")
            px, py = path[-1]
            a = r["yaw"][k]
            tri = [(px + 16 * np.cos(a), py - 16 * np.sin(a)),
                   (px + 10 * np.cos(a + 2.5), py - 10 * np.sin(a + 2.5)),
                   (px + 10 * np.cos(a - 2.5), py - 10 * np.sin(a - 2.5))]
            md.polygon(tri, fill=INK, outline=BG)
            ox = lx + (PW - MAP) // 2
            img.paste(m, (ox, top_map))
            d.rectangle((ox - 1, top_map - 1, ox + MAP, top_map + MAP), outline=GRID)
            # cameras
            cy = top_map + MAP + 34
            img.paste(camera(r["model"], k, "depth"), (lx, cy))
            img.paste(camera(r["model"], k, "rgb"), (lx + cam + 20, cy))
            d.text((lx, cy - 28), "Depth (policy input)", font=f_small, fill=INK2)
            d.text((lx + cam + 20, cy - 28), "RGB (not used by policy)", font=f_small, fill=INK2)
            if done:
                ok = r["outcome"] == "is_success"
                label = f"✓ Reached goal · {r['duration']:.1f} s" if ok else \
                    f"✗ Collision · {r['duration']:.1f} s"
                bw = d.textlength(label, font=f_badge) + 36
                bx, by = ox + (MAP - bw) / 2, top_map + MAP - 62
                d.rounded_rectangle((bx, by, bx + bw, by + 46), 23, fill=BG, outline=GOOD if ok else CRITICAL, width=4)
                d.text((bx + bw / 2, by + 23), label, font=f_badge, fill=INK, anchor="mm")
        d.text((W - left0, H - 30), "Map: dark = rocks · white dot = start · yellow ring = goal and heading",
               font=f_small, fill=INK2, anchor="rs")
        img.save(out / f"{f:05d}.png", compress_level=1)
    segments.append({"name": out.name, "frames": out.name, "seconds": n_frames / FPS})


# ---------------------------------------------------------------- the video

def build():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "cache").mkdir(parents=True)
    figs = REPO / "report_ieee"

    # 1. Title
    fig = new_slide()
    fig.text(0.06, 0.60, "Does a Depth-Only Rover\nNeed Memory?", fontsize=72, weight="bold", va="center")
    fig.text(0.06, 0.40, "Feedforward vs. recurrent policies for rock avoidance on unseen terrain",
             fontsize=30, color=INK2)
    fig.text(0.06, 0.20, "Anushka Nimbekar  ·  Virginia Tech  ·  Robot Perception, Fall 2026",
             fontsize=24, color=INK2)
    for i, (_, name, c, _) in enumerate(MODELS):
        fig.patches.append(plt.Rectangle((0.06 + i * 0.05, 0.30), 0.035, 0.012, color=c, transform=fig.transFigure))
    save_still(fig, "title", 7)

    # 2. Motivation
    fig = new_slide("A depth camera loses sight of rocks", "Motivation")
    y = bullets(fig, ["The rover sees a 64×64 depth image,\nabout 10 m ahead, in a fixed field of view.",
                      "To drive around a rock it must turn,\nand the rock can leave the image.",
                      "A policy that sees only the current frame\nmight forget the rock is there."], y=0.74, size=27)
    fig.text(0.06, 0.16, "Question: does a policy with memory (an LSTM)\navoid rocks better than one without?",
             fontsize=30, weight="bold", color=INK)
    for j, kind in enumerate(["depth", "rgb"]):
        ax = fig.add_axes([0.57 + j * 0.205, 0.36, 0.19, 0.19 * W / H])
        ax.imshow(Image.open(frame_png("ff", "0010", 32, kind)), interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(["Depth: what the policy sees", "RGB: for reference only"][j], color=INK2, fontsize=18)
    fig.text(0.57, 0.31, "Onboard camera, 64×64 pixels. Dark = near.\nBlack box = rover body, masked. A rock is on the left.",
             fontsize=16, color=INK2, va="top")
    save_still(fig, "motivation", 16)

    # 3. Task: full map with regions
    fig = new_slide("Task: drive around a rock on unseen terrain", "Setup")
    rgb, ext = terrain_rgb(MIN_X, MIN_X + HEIGHTS.shape[1] * RES, MIN_Y, MIN_Y + HEIGHTS.shape[0] * RES, step=4)
    ax = fig.add_axes([0.57, 0.08, 0.38, 0.38 * W / H])
    ax.imshow(rgb, extent=ext)
    ax.axvspan(0, 60, color="#338ced", alpha=0.28)
    ax.axvspan(90, 200, color="#f2a600", alpha=0.22)
    ax.text(30, 192, "Training\nx ≤ 60 m", ha="center", va="top", fontsize=17, color="white", weight="bold")
    ax.text(145, 192, "Held-out test region\n90 ≤ x ≤ 200 m", ha="center", va="top", fontsize=17,
            color="white", weight="bold")
    ax.set_xlabel("x (m)", fontsize=15), ax.set_ylabel("y (m)", fontsize=15)
    ax.tick_params(labelsize=13)
    bullets(fig, ["RLRoverLab (Isaac Sim), AAU Mars rover,\nAckermann steering.",
                  "Every route has a rock blocking the straight line\nfrom start to goal.",
                  "Inputs: depth image, goal distance and bearing,\nheading error, previous action. No map.",
                  "Reward: progress along the shortest path\naround rocks, minus a rock-proximity penalty.",
                  "Tested on 256 fixed routes from a part\nof the map never seen in training."],
            y=0.74, size=24)
    save_still(fig, "task", 19)

    # 4. Policies
    fig = new_slide("Three policies, identical except for memory", "Method")
    arch = eps_png(figs / "fig_arch.eps", dpi=330)
    h_frac = 0.56
    w_frac = h_frac * arch.shape[1] / arch.shape[0] * H / W
    card(fig, arch, [0.06, 0.12, w_frac, h_frac])
    bullets(fig, ["Feedforward PPO: acts on the\ncurrent frame only.",
                  "Matched LSTM: 128-unit memory\nbetween encoder and head.",
                  "Gated memory: learns a per-unit\nmix of LSTM output and a\nmemoryless path.",
                  "Same encoder, head, reward, seed,\nentropy bonus and training budget."],
            x=0.06 + w_frac + 0.05, y=0.72, size=25)
    save_still(fig, "policies", 16)

    # 5-6. Rover behavior
    rover_clip("0014", 2.0, "System behavior: one held-out route, three policies",
               "Same start, goal, rock and seed. The matched LSTM drives into the rock; the other two go around it.")
    rover_clip("0000", 3.0, "System behavior: a second held-out route",
               "Feedforward and gated policies detour and stop at the goal heading; the matched LSTM collides.")

    # 7. Step 1
    fig = new_slide("Step 1: memory did not help", "Results · original task, 9 m goals")
    ax = fig.add_axes([0.08, 0.13, 0.40, 0.60])
    bar_chart(ax, ["Feedforward", "Matched LSTM"], [76.6, 65.2], [COLOR["ff"], COLOR["lstm"]])
    bullets(fig, ["Feedforward beats the LSTM on 256 test\nroutes (p = 0.006, exact McNemar test).",
                  "Most failures are collisions.",
                  "Fix along the way: without an entropy\nbonus, the first PPO runs learned to\nstand still. That made memory look\n"
                  "essential; it was an exploration failure."],
            x=0.55, y=0.72, size=24)
    save_still(fig, "step1", 17)

    # 8. Step 2
    fig = new_slide("Step 2: let the policy choose its memory", "Results · original task, 9 m goals")
    ax = fig.add_axes([0.08, 0.13, 0.46, 0.60])
    bar_chart(ax, ["Feedforward", "Matched LSTM", "Gated memory"], [76.6, 65.2, 71.9],
              [COLOR["ff"], COLOR["lstm"], COLOR["gated"]])
    bullets(fig, ["Gated lands in between, but is not\nsignificantly different from either:\np = 0.11 vs. LSTM,\np = 0.088 vs. feedforward.",
                  "Its gate stayed near a 50/50 mix\nof memory and memoryless path."],
            x=0.60, y=0.72, size=24)
    save_still(fig, "step2", 13)

    # 9. Step 3
    fig = new_slide("Step 3: an easier task, same order", "Results · easier task, 6 m goals, small rocks removed")
    ax = fig.add_axes([0.08, 0.13, 0.46, 0.60])
    bar_chart(ax, ["Feedforward", "Matched LSTM", "Gated memory"], [88.7, 76.2, 83.6],
              [COLOR["ff"], COLOR["lstm"], COLOR["gated"]])
    bullets(fig, ["Every policy improved,\nbut the feedforward policy still leads.",
                  "Memory policies learn faster early,\nthen become unstable late in training:\n"
                  "final checkpoints fall to 44–46%,\nfeedforward stays at 88%."],
            x=0.60, y=0.72, size=24)
    save_still(fig, "step3", 15)

    # 10. Training curves
    fig = new_slide("Training curves on held-out validation routes", "Results")
    val = eps_png(figs / "fig_validation.eps", dpi=330)
    h_frac = 0.78
    w_frac = h_frac * val.shape[1] / val.shape[0] * H / W
    card(fig, val, [0.06, 0.03, w_frac, h_frac])
    bullets(fig, ["Top: original task. Bottom: easier task.",
                  "Memory policies pass 50% validation\nsuccess first.",
                  "Feedforward catches up and\nstays higher and steadier."],
            x=0.06 + w_frac + 0.05, y=0.72, size=26)
    save_still(fig, "curves", 12)

    # 11. Step 4: memory ablation
    fig = new_slide("Step 4: do they use their memory at all?", "Results · memory ablation, easier task")
    for i, (key, name, vals) in enumerate([("lstm", "Matched LSTM", [76.2, 76.2, 28.1]),
                                           ("gated", "Gated memory", [83.6, 72.7, 77.3])]):
        ax = fig.add_axes([0.07 + i * 0.30, 0.13, 0.25, 0.55])
        bar_chart(ax, ["Intact", "Reset", "Shuffle"], vals, [COLOR[key]] * 3, ref=(88.7, "Feedforward 88.7%"))
        ax.set_title(name, fontsize=24, color=INK, pad=14)
        if i:
            ax.set_ylabel("")
    bullets(fig, ["Reset: hidden state set to\nzero at every step.\nShuffle: another rover's\nhidden state.",
                  "Matched LSTM: no change\nwith reset (19 routes lost,\n19 gained). Its memory\nadds nothing.",
                  "Gated: reset costs 11 points\n(p < 0.001), so it uses its\nmemory, but it still trails\nthe feedforward policy."],
            x=0.68, y=0.72, size=21)
    save_still(fig, "ablation", 19)

    # 12. Conclusion
    fig = new_slide("Conclusion", "Takeaways")
    bullets(fig, ["For a single rock with the goal direction given every step,\n"
                  "the current depth frame is enough: memory did not help.",
                  "A fair memory comparison must match everything else;\nan exploration bug first suggested the opposite.",
                  "Resetting the hidden state at test time is a cheap check\nof whether a policy uses its memory."],
            y=0.74, size=28)
    fig.text(0.06, 0.20, "Next: tasks that need memory (several rocks, narrower view),\n"
             "multiple seeds, stable recurrent training, then the real rover.", fontsize=24, color=INK2)
    save_still(fig, "conclusion", 15)

    # 13. End card
    fig = new_slide()
    fig.text(0.5, 0.58, "Thank you", fontsize=64, weight="bold", ha="center")
    fig.text(0.5, 0.44, "Built on RLRoverLab, Isaac Sim / Isaac Lab, skrl and PyTorch", fontsize=24,
             color=INK2, ha="center")
    fig.text(0.5, 0.38, "Anushka Nimbekar · Virginia Tech", fontsize=24, color=INK2, ha="center")
    save_still(fig, "end", 5)

    (BUILD / "segments.json").write_text(json.dumps({"fps": FPS, "segments": segments}, indent=2))
    total = sum(s["seconds"] for s in segments)
    print(f"{len(segments)} segments, {total:.1f} s")
    for s in segments:
        print(f"  {s['name']:<22} {s['seconds']:5.1f} s")


if __name__ == "__main__":
    build()
