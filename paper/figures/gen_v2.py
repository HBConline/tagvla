"""TagVLA paper figure suite v2 — unified high-quality design system.

Design rules:
- STIX/Times serif to match elsarticle body text
- Okabe-Ito colorblind-safe palette, single source of truth
- direct labeling over legends where possible; values on marks
- Wilson CI error bars wherever a rate is shown
- light y-grid only, no chartjunk, bbox_inches=tight, vector PDF
- panel letters (a)(b)... for multi-panel figures
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import scienceplots  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# ---------------- design system ----------------
C = {
    "blue":   "#0072B2",   # TagVLA / primary
    "verm":   "#D55E00",   # baseline / warning
    "green":  "#009E73",   # success stages
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky":    "#56B4E9",
    "gray":   "#7A7A7A",
    "lgray":  "#DDDDDD",
    "ink":    "#1A1A1A",
}

plt.style.use(["science", "ieee"])
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.labelcolor": C["ink"],
    "axes.edgecolor": C["ink"],
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.grid": True,
    "grid.color": "#E8E8E8",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,   # editable text in PDF
})

def finish(fig, name):
    for ax in fig.axes:
        ax.xaxis.grid(False)          # y-grid only
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)
    print(name, "ok")

def panel_letter(ax, letter, dx=-0.14, dy=1.02):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left")

# ---------------- data ----------------
stats = json.load(open(OUT / "stats.json", encoding="utf-8"))

def trials(*paths):
    out = {}
    for p in paths:
        d = json.load(open(ROOT / p, encoding="utf-8"))
        for t in d["trial_results"]:
            out[t["seed"]] = t
    return out

E = "outputs/eval_ablate"
base_c = trials("outputs/eval_r1/baseline/results.json",
                "outputs/eval_r2/baseline/results.json")
full_c = trials("outputs/eval_r1/pose/results.json",
                "outputs/eval_r2/pose/results.json")
e1 = trials(f"{E}/pose_zero/results.json")
e2 = trials(f"{E}/pose_box/results.json")
e3 = trials(f"{E}/baseline_hard/results.json")
e4 = trials(f"{E}/pose_correct_hard/results.json")
e5 = trials(f"{E}/pose_zero_hard/results.json")

# =========================================================
# 1) buffering slope with CI whiskers  (paper money figure)
# =========================================================
fig, ax = plt.subplots(figsize=(3.3, 2.9))
series = [
    ("Pure vision",        "base_clean", "E3", C["verm"]),
    ("TagVLA-full",        "full_clean", "E4", C["blue"]),
    ("Full, pose = 0",     "E1",         "E5", C["gray"]),
]
for label, k0, k1, col in series:
    y0, y1 = stats[k0]["rate"], stats[k1]["rate"]
    lo0, hi0 = stats[k0]["lo"], stats[k0]["hi"]
    lo1, hi1 = stats[k1]["lo"], stats[k1]["hi"]
    ax.plot([0, 1], [y0, y1], "-o", color=col, lw=2.2, ms=6,
            markeredgecolor="white", markeredgewidth=1.0, label=label,
            zorder=3)
    ax.errorbar([0], [y0], yerr=[[y0 - lo0], [hi0 - y0]], fmt="none",
                ecolor=col, elinewidth=1.2, capsize=3, zorder=2)
    ax.errorbar([1], [y1], yerr=[[y1 - lo1], [hi1 - y1]], fmt="none",
                ecolor=col, elinewidth=1.2, capsize=3, zorder=2)
    ax.annotate(f"{y0:.0f}", (0, hi0 + 1.2), ha="center", fontsize=8.5,
                color=col, fontweight="bold")
    ax.annotate(f"{y1:.1f}", (1, hi1 + 1.2), ha="center", fontsize=8.5,
                color=col, fontweight="bold")

# delta annotations
ax.annotate("", xy=(0.78, 56), xytext=(0.78, 63),
            arrowprops=dict(arrowstyle="-|>", color=C["blue"], lw=1.4))
ax.text(0.74, 59.2, "$-7$ pp", color=C["blue"], fontsize=8.5,
        ha="right", va="center", fontweight="bold")
ax.annotate("", xy=(0.22, 46), xytext=(0.22, 62),
            arrowprops=dict(arrowstyle="-|>", color=C["verm"], lw=1.4))
ax.text(0.26, 54, "$-16$ pp", color=C["verm"], fontsize=8.5,
        ha="left", va="center", fontweight="bold")

ax.set_xticks([0, 1])
ax.set_xticklabels(["clean domain", "degraded domain"], fontsize=8.5)
ax.set_xlim(-0.32, 1.45)
ax.set_ylim(22, 78)
ax.set_ylabel("success rate (%)")
ax.legend(frameon=False, loc="lower right", fontsize=7.8,
          handlelength=1.6, borderaxespad=0.2)
panel_letter(ax, "a", dx=-0.16)
finish(fig, "fig_buffering")

# =========================================================
# 2) matrix bars with CI + significance bracket
# =========================================================
order = ["base_clean", "full_clean", "E1", "E2", "E3", "E4", "E5"]
labels = ["vision\nclean", "full\nclean", "zero\nclean", "wrong\nclean",
          "vision\ndegraded", "full\ndegraded", "zero\ndegraded"]
colors = [C["verm"], C["blue"], C["orange"], C["purple"],
          C["verm"], C["blue"], C["gray"]]
fig, ax = plt.subplots(figsize=(6.5, 2.9))
x = np.arange(len(order))
for i, k in enumerate(order):
    r = stats[k]
    ax.bar(x[i], r["rate"], yerr=[[r["rate"] - r["lo"]], [r["hi"] - r["rate"]]],
           color=colors[i], edgecolor=C["ink"], linewidth=0.7, width=0.66,
           error_kw=dict(capsize=3, elinewidth=1.1, capthick=1.1))
    ax.text(x[i], r["hi"] + 1.6, f"{r['rate']:.0f}", ha="center",
            fontsize=8.5, fontweight="bold", color=colors[i])

# significance bracket E4-E5
y = 72
ax.plot([4.7, 4.7, 6.3, 6.3], [y - 2, y, y, y - 2], color=C["ink"], lw=0.9)
ax.text(5.5, y + 0.8, "$p = 0.041$", ha="center", fontsize=8)
ax.axhline(62, color=C["verm"], lw=0.7, ls=(0, (4, 3)), zorder=0)
ax.text(0.02, 62.8, "vision baseline (clean)", fontsize=7, color=C["verm"])

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.8)
ax.set_ylabel("success rate (%)")
ax.set_ylim(0, 80)
panel_letter(ax, "a", dx=-0.09)
finish(fig, "fig_matrix")

# =========================================================
# 3) stage funnel (reaches per stage)
# =========================================================
fig, ax = plt.subplots(figsize=(6.5, 2.7))
labels7 = ["vision\nclean", "full\nclean", "zero\nclean", "wrong\nclean",
           "vision\ndegraded", "full\ndegraded", "zero\ndegraded"]
data7 = [base_c, full_c, e1, e2, e3, e4, e5]
stages = [
    ("place",  "reached box (place)", C["green"]),
    ("grasp",  "grasped",             C["orange"]),
    ("approach", "approached",        C["sky"]),
    ("start",  "never left start",    C["lgray"]),
]
x = np.arange(len(data7))
bottom = np.zeros(len(data7))
for st, lbl, col in stages:
    vals = []
    for d in data7:
        order_s = ["start", "approach", "grasp", "lift", "place"]
        idx = order_s.index(st)
        cnt = sum(1 for t in d.values()
                  if order_s.index(t["stage"]) >= idx) / len(d) * 100
        vals.append(cnt)
    vals = np.array(vals)
    ax.bar(x, vals, bottom=bottom, color=col, edgecolor="white", lw=0.8,
           width=0.68, label=lbl)
    for i, v in enumerate(vals):
        if v >= 8:
            ax.text(x[i], bottom[i] + v / 2, f"{v:.0f}", ha="center",
                    va="center", fontsize=7,
                    color="white" if col in (C["green"], C["orange"]) else C["ink"])
    bottom += vals
for i, k in enumerate(order):
    ax.text(i, 104, f"{stats[k]['rate']:.0f}%", ha="center", fontsize=8.5,
            fontweight="bold", color=colors[i])
ax.set_xticks(x)
ax.set_xticklabels(labels7, fontsize=7.6)
ax.set_ylabel("trials reaching stage (%)")
ax.set_ylim(0, 112)
ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="lower center",
          bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handlelength=1.2)
panel_letter(ax, "a", dx=-0.075)
finish(fig, "fig_funnel")

# =========================================================
# 4) placement-error ECDF
# =========================================================
fig, ax = plt.subplots(figsize=(3.3, 2.9))
cells = [
    ("vision degraded", e3, C["verm"]),
    ("full degraded",   e4, C["blue"]),
    ("zero degraded",   e5, C["gray"]),
    ("zero clean",      e1, C["orange"]),
]
for name, d, col in cells:
    xs = sorted(t["drop_err_mm"] for t in d.values())
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys * 100, where="post", color=col, lw=1.9, label=name)
    med = xs[len(xs) // 2]
    ax.plot([med], [50], "o", color=col, ms=4.5, markeredgecolor="white",
            markeredgewidth=0.8, zorder=4)
ax.axvline(25, color=C["green"], lw=0.8, ls=(0, (4, 3)))
ax.text(26, 8, "25 mm gate", fontsize=7, color=C["green"], rotation=90,
        va="bottom")
ax.set_xlabel("final placement error (mm)")
ax.set_ylabel("ECDF (%)")
ax.set_xlim(0, 240)
ax.set_ylim(0, 102)
ax.legend(frameon=False, fontsize=7.6, loc="lower right")
panel_letter(ax, "a", dx=-0.18)
finish(fig, "fig_ecdf")

# =========================================================
# 5) forest plot with CI
# =========================================================
names = {
    "base_clean": "Vision, clean",
    "full_clean": "TagVLA-full, clean",
    "E1": "Full + zero pose, clean",
    "E2": "Full + wrong pose, clean",
    "E3": "Vision, degraded",
    "E4": "Full + tag, degraded",
    "E5": "Full + zero pose, degraded",
}
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ys = np.arange(len(order))[::-1]
for y, k in zip(ys, order):
    r = stats[k]
    col = colors[order.index(k)]
    ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.4,
            solid_capstyle="round", zorder=2)
    ax.plot(r["rate"], y, "o", color=col, ms=6.5,
            markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    ax.text(r["hi"] + 2.5, y, f"{r['rate']:.0f}  [{r['lo']:.0f}, {r['hi']:.0f}]",
            va="center", fontsize=7.6, color=C["ink"])
ax.axvline(62, color=C["verm"], lw=0.7, ls=(0, (4, 3)), zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels([names[k] for k in order], fontsize=8)
ax.set_xlabel("success rate, Wilson 95% CI (%)")
ax.set_xlim(18, 100)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.xaxis.grid(True)
ax.yaxis.grid(False)
panel_letter(ax, "a", dx=-0.42)
finish(fig, "fig_forest")

# =========================================================
# 6) training curves (log scale)
# =========================================================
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

fig, ax = plt.subplots(figsize=(3.3, 2.7))
for label, fname, col in [
        ("Vision baseline", "dodeca_sim_baseline.log", C["verm"]),
        ("TagVLA-full", "dodeca_sim_full.log", C["blue"])]:
    p = Path(f"C:/tagvla_ckpts/{fname}")
    if not p.is_file():
        p = Path.home() / "tagvla_ckpts" / fname
    st, ls = parse_loss(p)
    ema, a = [], 0.06
    for v in ls:
        ema.append(v if not ema else a * v + (1 - a) * ema[-1])
    ax.plot(st, ema, color=col, lw=1.8, label=label)
    ax.annotate(f"{ema[-1]:.3f}", (st[-1], ema[-1]),
                textcoords="offset points", xytext=(-24, 5),
                fontsize=8, color=col, fontweight="bold")
ax.set_yscale("log")
ax.set_xlabel("training step")
ax.set_ylabel("flow-matching loss (EMA)")
ax.set_xlim(0, 15800)
ax.legend(frameon=False, loc="upper right")
panel_letter(ax, "a", dx=-0.2)
finish(fig, "fig_train")

# =========================================================
# 7) paired-seed slopes (two panels)
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.9), sharey=True)
combos = [
    (base_c, e3, "Vision", C["verm"], "a"),
    (full_c, e4, "TagVLA-full", C["blue"], "b"),
]
for ax, (a, b, title, col, letter) in zip(axes, combos):
    seeds = sorted(set(a) & set(b))
    flip_up = flip_dn = stay1 = stay0 = 0
    for s in seeds:
        y0, y1 = int(a[s]["success"]), int(b[s]["success"])
        jitter = ((s * 37) % 100) / 100 * 0.10 - 0.05
        dim = (y0 == y1)
        ax.plot([0 + jitter, 1 + jitter], [y0, y1],
                color=(C["lgray"] if dim else col),
                lw=0.8, alpha=0.5 if dim else 0.95,
                solid_capstyle="round", zorder=1 if dim else 2)
        flip_up += y0 == 0 and y1 == 1
        flip_dn += y0 == 1 and y1 == 0
        stay1 += y0 == y1 == 1
        stay0 += y0 == y1 == 0
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["clean", "degraded"], fontsize=8)
    ax.set_xlim(-0.2, 1.2)
    ax.set_title(f"{title}\n$\\downarrow${flip_dn} lost, "
                 f"$\\uparrow${flip_up} gained; both ok {stay1}",
                 fontsize=8)
    panel_letter(ax, letter, dx=-0.18, dy=1.06)
axes[0].set_ylabel("trial outcome (0 = fail, 1 = success)")
axes[0].set_ylim(-0.15, 1.15)
axes[0].set_yticks([0, 1])
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig_paired.pdf")
fig.savefig(OUT / "fig_paired.png", dpi=600)
plt.close(fig)
print("fig_paired ok")

# =========================================================
# 8) token sequence schematic
# =========================================================
fig, ax = plt.subplots(figsize=(6.4, 1.35))
segs = [
    ("visual patches", 40, "#CFE3F4"),
    ("language", 13, "#D8F0E4"),
    ("state", 6, "#F7ECD2"),
    ("pos", 5, "#F9D4D4"),
    ("rot", 5, "#F9D4D4"),
    ("vis", 4, "#F9D4D4"),
]
x = 0
for name, w, col in segs:
    edge = C["blue"] if name in ("pos", "rot", "vis") else "#555555"
    lw = 1.3 if name in ("pos", "rot", "vis") else 0.7
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, 0.30), w - 0.7, 0.48,
        boxstyle="round,pad=0.015,rounding_size=0.10",
        facecolor=col, edgecolor=edge, lw=lw))
    ax.text(x + (w - 0.7) / 2, 0.54, name, ha="center", va="center",
            fontsize=8.5, color=C["ink"])
    x += w
ax.annotate("", xy=(x + 1.8, 0.54), xytext=(x - 0.2, 0.54),
            arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=1.6))
ax.text(x + 2.6, 0.54, "Transformer\nVLM + action expert", fontsize=8.5,
        va="center", linespacing=1.2)
mx0 = sum(w for _, w, _ in segs[:3])
mw = sum(w for _, w, _ in segs[3:])
ax.plot([mx0 + 0.3, mx0 + mw - 0.4], [0.20, 0.20], color=C["blue"], lw=1.4)
ax.plot([mx0 + 0.3, mx0 + 0.3], [0.20, 0.27], color=C["blue"], lw=1.4)
ax.plot([mx0 + mw - 0.4, mx0 + mw - 0.4], [0.20, 0.27], color=C["blue"], lw=1.4)
ax.text(mx0 + mw / 2, 0.05, "metric tokens (this work)", ha="center",
        fontsize=8.5, color=C["blue"], fontweight="bold")
ax.set_xlim(-1, x + 16)
ax.set_ylim(0, 1.0)
ax.axis("off")
fig.savefig(OUT / "fig_sequence.pdf")
fig.savefig(OUT / "fig_sequence.png", dpi=600)
plt.close(fig)
print("fig_sequence ok")
