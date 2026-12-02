"""Extra paper figures: training curves, CI forest, data montage,
token sequence schematic, paired-seed slopes."""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import scienceplots  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
C = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73",
     "orange": "#E69F00", "purple": "#CC79A7", "sky": "#56B4E9",
     "gray": "#999999"}
plt.style.use(["science", "ieee"])
plt.rcParams.update({"font.size": 9})


def parse_loss(path):
    steps, losses = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"step:(\d+K?) .*?loss:([0-9.]+)", line)
        if not m:
            continue
        s = m.group(1)
        step = int(s[:-1]) * 1000 if s.endswith("K") else int(s)
        steps.append(step)
        losses.append(float(m.group(2)))
    return np.array(steps), np.array(losses)


# ---------- 1) training curves ----------
fig, ax = plt.subplots(figsize=(3.3, 2.7))
for label, fname, col in [
        ("baseline", "dodeca_sim_baseline.log", C["verm"]),
        ("TagVLA-full", "dodeca_sim_full.log", C["blue"])]:
    p = Path(f"C:/tagvla_ckpts/{fname}")
    if not p.is_file():
        p = Path.home() / "tagvla_ckpts" / fname
    st, ls = parse_loss(p)
    ema, a = [], 0.08
    for v in ls:
        ema.append(v if not ema else a * v + (1 - a) * ema[-1])
    ax.plot(st, ema, color=col, lw=1.6, label=label)
ax.set_xlabel("training step")
ax.set_ylabel("flow-matching loss (EMA)")
ax.set_xlim(0, 15000)
ax.legend(frameon=False, fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_train.pdf")
print("fig_train ok")

# ---------- 2) forest plot ----------
stats = json.load(open(OUT / "stats.json", encoding="utf-8"))
order = ["base_clean", "full_clean", "E1", "E2", "E3", "E4", "E5"]
names = {
    "base_clean": "baseline, clean",
    "full_clean": "TagVLA-full, clean",
    "E1": "full + zero, clean",
    "E2": "full + wrong, clean",
    "E3": "baseline, degraded",
    "E4": "full + tag, degraded",
    "E5": "full + zero, degraded",
}
cols = {
    "base_clean": C["verm"], "full_clean": C["blue"], "E1": C["orange"],
    "E2": C["purple"], "E3": C["verm"], "E4": C["blue"], "E5": C["gray"],
}
fig, ax = plt.subplots(figsize=(3.6, 3.0))
ys = np.arange(len(order))[::-1]
for y, k in zip(ys, order):
    r = stats[k]
    ax.plot([r["lo"], r["hi"]], [y, y], color=cols[k], lw=2.2,
            solid_capstyle="round")
    ax.plot(r["rate"], y, "o", color=cols[k], ms=6,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.text(78, y, f"{r['rate']:.0f}%", va="center", fontsize=8,
            fontweight="bold")
ax.axvline(62, color="gray", lw=0.6, ls="--")
ax.set_yticks(ys)
ax.set_yticklabels([names[k] for k in order], fontsize=8)
ax.set_xlabel("success rate, Wilson 95% CI (%)")
ax.set_xlim(20, 88)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_forest.pdf")
print("fig_forest ok")

# ---------- 3) data montage (top/wrist x 3 objects) ----------
sys.path.insert(0, str(ROOT / "scripts"))
import cv2  # noqa: E402
import eval_dodeca_sim as E  # noqa: E402
from collect_dodeca_demos import (  # noqa: E402
    CYL_H_RANGE, CYL_R_RANGE, COLOR_NAMES, POOL,
    _sample_box, _sample_desktop,
)

sim, renderer = E._make_sim_renderer()
panels = []
rng = np.random.default_rng(11)
for obj in ["box", "cyl", "prism"]:
    color = COLOR_NAMES[int(rng.integers(len(COLOR_NAMES)))]
    if obj == "box":
        h = 0.018
        sim.activate(obj, box_half=(h, h, h), color=color)
    elif obj == "cyl":
        sim.activate(obj, cyl_r=float(rng.uniform(*CYL_R_RANGE)),
                     cyl_h=float(rng.uniform(*CYL_H_RANGE)), color=color)
    else:
        sim.activate(obj, color=color)
    box_xy = _sample_box(rng)
    sim.set_box(*box_xy, yaw=float(rng.uniform(-np.pi, np.pi)))
    x, y, yaw = _sample_desktop(rng, box_xy)
    sim.place(x, y, yaw)
    top, wrist = E._render_policy(renderer, sim.data)
    panels.append((obj, color, top, wrist))
renderer.close()


def lab(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 28), (245, 245, 245), -1)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (20, 20, 20), 2, cv2.LINE_AA)
    return out


rows = []
for obj, color, top, wrist in panels:
    rows.append(np.hstack([
        lab(top, f"{obj} / {color} (top)"),
        lab(wrist, f"{obj} / {color} (wrist)"),
    ]))
montage = np.vstack(rows)
cv2.imwrite(str(OUT / "fig_data.png"),
            cv2.cvtColor(montage, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 3])
print("fig_data ok", montage.shape)

# ---------- 4) token sequence schematic ----------
fig, ax = plt.subplots(figsize=(6.3, 1.5))
segs = [
    ("visual patches", 44, "#BBD7EE"),
    ("language", 14, "#CDE8D5"),
    ("state", 6, "#F5E6C8"),
    ("pos", 5, "#F8C6C6"),
    ("rot", 5, "#F8C6C6"),
    ("vis", 4, "#F8C6C6"),
]
x = 0
for name, w, col in segs:
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, 0.25), w - 0.6, 0.5,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=col, edgecolor="#333333", lw=0.8))
    ax.text(x + (w - 0.6) / 2, 0.5, name, ha="center", va="center",
            fontsize=8)
    x += w
ax.annotate("", xy=(x + 1.5, 0.5), xytext=(x - 0.2, 0.5),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4))
ax.text(x + 2.2, 0.5, "Transformer\n(VLM + expert)", fontsize=8, va="center")
mx0 = sum(w for _, w, _ in segs[:3])
mw = sum(w for _, w, _ in segs[3:])
ax.plot([mx0 + 0.2, mx0 + mw - 0.2], [0.16, 0.16], color=C["verm"], lw=1.2)
ax.text(mx0 + mw / 2, 0.02, "metric tokens (ours)", ha="center",
        fontsize=7.5, color=C["verm"], fontweight="bold")
ax.set_xlim(-1, x + 14)
ax.set_ylim(0, 1.05)
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "fig_sequence.pdf")
print("fig_sequence ok")

# ---------- 5) paired-seed slopes ----------
def trials(*paths):
    out = {}
    for p in paths:
        d = json.load(open(ROOT / p, encoding="utf-8"))
        for t in d["trial_results"]:
            if t["seed"] < 50:
                out[t["seed"]] = int(t["success"])
    return out


E = "outputs/eval_ablate"
base = trials("outputs/eval_r1/baseline/results.json",
              "outputs/eval_r2/baseline/results.json")
full = trials("outputs/eval_r1/pose/results.json",
              "outputs/eval_r2/pose/results.json")
e3 = trials(f"{E}/baseline_hard/results.json")
e4 = trials(f"{E}/pose_correct_hard/results.json")

fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.8), sharey=True)
combos = [
    (base, e3, "baseline\nclean", "degraded", C["verm"]),
    (full, e4, "full+tag\nclean", "degraded", C["blue"]),
]
for ax, (a, b, t1, t2, col) in zip(axes, combos):
    seeds = sorted(set(a) & set(b))
    flip_up = flip_dn = stay1 = stay0 = 0
    for s in seeds:
        y0, y1 = a[s], b[s]
        jitter = ((s * 37) % 100) / 100 * 0.12 - 0.06
        ax.plot([0 + jitter, 1 + jitter], [y0, y1],
                color=("#BBBBBB" if y0 == y1 else col),
                lw=0.7, alpha=0.55 if y0 == y1 else 0.9)
        if y0 == 0 and y1 == 1:
            flip_up += 1
        if y0 == 1 and y1 == 0:
            flip_dn += 1
        if y0 == y1 == 1:
            stay1 += 1
        if y0 == y1 == 0:
            stay0 += 1
    ax.set_xticks([0, 1])
    ax.set_xticklabels([t1, t2], fontsize=7.5)
    ax.set_xlim(-0.25, 1.25)
    ax.set_title(f"lose {flip_dn} / gain {flip_up}\n"
                 f"(both ok {stay1}, both fail {stay0})", fontsize=7)
axes[0].set_ylabel("success (0/1)")
axes[0].set_ylim(-0.15, 1.15)
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_paired.pdf")
print("fig_paired ok")
