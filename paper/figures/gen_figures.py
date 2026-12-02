"""Generate paper figures for the TagVLA draft (SciencePlots IEEE style)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # registers style library
import numpy as np

plt.style.use(["science", "ieee", "notebook"])
plt.rcParams.update({"font.size": 9})

cells = [
    ("baseline\nclean", 62.0, "clean"),
    ("full+tag\nclean", 63.0, "clean"),
    ("full zero\nclean", 50.0, "clean"),
    ("full wrong\nclean", 52.0, "clean"),
    ("baseline\ndegraded", 46.0, "deg"),
    ("full+tag\ndegraded", 56.0, "deg"),
    ("full zero\ndegraded", 36.0, "deg"),
]
labels = [c[0] for c in cells]
vals = [c[1] for c in cells]
colors = ["#4C72B0" if c[2] == "clean" else "#C44E52" for c in cells]

fig, ax = plt.subplots(figsize=(6.3, 2.6))
bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.6, width=0.68)
for i, v in enumerate(vals):
    ax.text(i, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 75)
ax.axhline(62.0, color="gray", lw=0.6, ls="--", zorder=0)
ax.text(6.45, 62.6, "baseline", fontsize=6.5, color="gray", ha="right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(r"D:\sim2sim-soarm101\paper\figures\fig_matrix.pdf")
fig.savefig(r"D:\sim2sim-soarm101\paper\figures\fig_matrix.png", dpi=300)
print("fig_matrix written")
