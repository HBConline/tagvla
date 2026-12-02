"""Nature-grade figure suite + paired statistics for the TagVLA paper."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  registers styles

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Okabe-Ito colorblind-safe palette
C = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73",
     "orange": "#E69F00", "purple": "#CC79A7", "sky": "#56B4E9", "gray": "#999999"}

plt.style.use(["science", "ieee"])
plt.rcParams.update({"font.size": 9, "axes.labelcolor": "#222222",
                     "text.color": "#222222", "xtick.color": "#444444"})

def load(*ps):
    return json.load(open(ROOT / ps[0], encoding="utf-8")) if len(ps) == 1 else \
        [json.load(open(ROOT / p, encoding="utf-8")) for p in ps]

def trials(*paths):
    out = []
    for p in paths:
        d = json.load(open(ROOT / p, encoding="utf-8"))
        out.extend(d["trial_results"])
    return {t["seed"]: t for t in out}

# ---------------- data ----------------
base_c = trials("outputs/eval_r1/baseline/results.json",
                "outputs/eval_r2/baseline/results.json")
full_c = trials("outputs/eval_r1/pose/results.json",
                "outputs/eval_r2/pose/results.json")
E = "outputs/eval_ablate"
e1 = trials(f"{E}/pose_zero/results.json")
e2 = trials(f"{E}/pose_box/results.json")
e3 = trials(f"{E}/baseline_hard/results.json")
e4 = trials(f"{E}/pose_correct_hard/results.json")
e5 = trials(f"{E}/pose_zero_hard/results.json")

# ---------------- statistics ----------------
def mcnemar(a: dict, b: dict):
    """Exact McNemar/binomial test on discordant pairs (paired seeds)."""
    from math import comb
    common = sorted(set(a) & set(b))
    b01 = sum(1 for s in common if not a[s]["success"] and b[s]["success"])
    b10 = sum(1 for s in common if a[s]["success"] and not b[s]["success"])
    n = b01 + b10
    if n == 0:
        return dict(n01=b01, n10=b10, p=1.0)
    k = max(b01, b10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n)
    return dict(n01=b01, n10=b10, p=float(p), n=len(common))

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    den = 1 + z * z / n
    ctr = (ph + z * z / (2 * n)) / den
    rad = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (100 * (ctr - rad), 100 * (ctr + rad))

def rate(d):
    s = sum(t["success"] for t in d.values())
    lo, hi = wilson(s, len(d))
    return 100 * s / len(d), lo, hi, s, len(d)

cells = {"base_clean": base_c, "full_clean": full_c, "E1": e1, "E2": e2,
         "E3": e3, "E4": e4, "E5": e5}
stats = {}
for k, d in cells.items():
    r, lo, hi, s, n = rate(d)
    stats[k] = dict(rate=r, lo=lo, hi=hi, succ=s, n=n)

pairs = {
    "full_clean vs base_clean": (base_c, full_c),
    "E3 vs base_clean(seeds0-49)": ({s: v for s, v in base_c.items() if s < 50}, e3),
    "E4 vs full_clean(seeds0-49)": ({s: v for s, v in full_c.items() if s < 50}, e4),
    "E4 vs E3": (e3, e4),
    "E4 vs E5": (e5, e4),
    "E1 vs E2": (e2, e1),
    "E2 vs E1": (e1, e2),
}
mc = {}
for name, (a, b) in pairs.items():
    mc[name] = mcnemar(a, b)

stats["mcnemar"] = mc
(OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("== rates ==")
for k in cells:
    s = stats[k]
    print(f"{k:12s} {s['rate']:5.1f}%  CI[{s['lo']:.1f},{s['hi']:.1f}]")
print("== mcnemar ==")
for k, v in mc.items():
    print(f"{k:34s} n01={v['n01']} n10={v['n10']} p={v['p']:.4f}")

# ---------------- Fig: buffering slope ----------------
fig, ax = plt.subplots(figsize=(3.3, 2.7))
series = [
    ("baseline", stats["base_clean"]["rate"], stats["E3"]["rate"], C["verm"]),
    ("TagVLA-full", stats["full_clean"]["rate"], stats["E4"]["rate"], C["blue"]),
    ("full, pose=0", stats["E1"]["rate"], stats["E5"]["rate"], C["gray"]),
]
for name, y0, y1, col in series:
    ax.plot([0, 1], [y0, y1], "-o", color=col, lw=2, ms=5, label=name)
    ax.annotate(f"{y0:.0f}", (0, y0), textcoords="offset points",
                xytext=(-14, -3), fontsize=8, color=col, fontweight="bold")
    ax.annotate(f"{y1:.0f}", (1, y1), textcoords="offset points",
                xytext=(6, -3), fontsize=8, color=col, fontweight="bold")
ax.annotate("$-16$ pp", (0.5, (62 + 46) / 2), fontsize=8.5,
            color=C["verm"], ha="center",
            xytext=(0, -12), textcoords="offset points")
ax.annotate("$-7$ pp", (0.5, (63 + 56) / 2), fontsize=8.5,
            color=C["blue"], ha="center",
            xytext=(0, 8), textcoords="offset points")
ax.set_xticks([0, 1])
ax.set_xticklabels(["clean", "degraded"])
ax.set_xlim(-0.25, 1.35)
ax.set_ylim(30, 70)
ax.set_ylabel("success rate (%)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_buffering.pdf")
print("fig_buffering ok")

# ---------------- Fig: stage funnel ----------------
fig, ax = plt.subplots(figsize=(6.3, 2.5))
labels = ["base\nclean", "full\nclean", "E1\nzero", "E2\nwrong",
          "E3\nbase+deg", "E4\nfull+deg", "E5\nzero+deg"]
data = [base_c, full_c, e1, e2, e3, e4, e5]
stages = ["place", "grasp", "approach", "start"]
stage_lbl = ["reached place", "grasped", "approached", "never left start"]
colors = [C["green"], C["orange"], C["sky"], C["gray"]]
x = np.arange(len(data))
bottom = np.zeros(len(data))
for si, (st, lbl, col) in enumerate(zip(stages, stage_lbl, colors)):
    vals = []
    for d in data:
        n = len(d)
        # cumulative-ish: stage reached = anything at this stage or later
        later = ["start", "approach", "grasp", "lift", "place"]
        idx = later.index(st) if st in later else 4
        cnt = sum(1 for t in d.values() if later.index(t["stage"]) >= idx) / n * 100
        vals.append(cnt)
    vals = np.array(vals)
    ax.bar(x, vals, bottom=bottom, color=col, edgecolor="white", lw=0.5,
           width=0.7, label=lbl)
    bottom += vals
for i, d in enumerate(data):
    sr = stats[["base_clean", "full_clean", "E1", "E2", "E3", "E4", "E5"][i]]["rate"]
    ax.text(i, 103, f"{sr:.0f}%", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("trials reaching stage (%)")
ax.set_ylim(0, 112)
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center",
          bbox_to_anchor=(0.5, -0.02))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_funnel.pdf")
print("fig_funnel ok")

# ---------------- Fig: placement error ECDF ----------------
fig, ax = plt.subplots(figsize=(3.3, 2.7))
ecells = [("E3 baseline+deg", e3, C["verm"]),
          ("E4 full+deg", e4, C["blue"]),
          ("E5 zero+deg", e5, C["gray"]),
          ("E1 zero clean", e1, C["orange"])]
for name, d, col in ecells:
    xs = sorted(t["drop_err_mm"] for t in d.values())
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys, where="post", color=col, lw=1.8, label=name)
ax.set_xlabel("final placement error (mm)")
ax.set_ylabel("ECDF")
ax.set_xlim(0, 250)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_drop_ecdf.pdf")
print("fig_drop_ecdf ok")
