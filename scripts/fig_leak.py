"""Figure 2: the leak. Novel-subclass AUROC (kNN score) of every ResNet trained on our labels, before and
after re-training the feature extractor in every round without the hidden classes.

usage: python scripts/fig_leak.py FIXED_RESULTS_CSV LEAKY_RESULTS_CSV
  FIXED_RESULTS_CSV  runs/final/novelty/results.csv        (novelty.py with runs/<run>_round<r>/ present)
  LEAKY_RESULTS_CSV  runs/final/novelty_leaky/results.csv  (novelty.py on the shared features only)
Every run that appears in both files is drawn. Writes fig_leak.pdf (and .png for checking).
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

fixed, leaky = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
COL = "auroc_hidden_subclass_only"
NAMES = {"r18_finetune": "ResNet-18\nfine-tuned", "r18_lpft": "ResNet-18\nLP-FT",
         "r18_scratch": "ResNet-18\nfrom scratch", "r18_scratch_augbasic": "ResNet-18 scratch,\nbasic aug.",
         "r18_scratch_augnone": "ResNet-18 scratch,\nno aug."}
get = lambda df, run: float(df[(df.run == run) & (df.score == "knn")][COL].iloc[0])
runs = [r for r in NAMES if r in set(leaky.run) and r in set(fixed.run)]
dino_best = float(fixed[fixed.run == "dinov2_b14"][COL].max())

INK, INK2, BEFORE, AFTER = "#191919", "#666666", "#e07b39", "#3a78d6"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
fig, ax = plt.subplots(figsize=(4.4, 0.55 * len(runs) + 0.9))
for i, run in enumerate(runs):
    yv = len(runs) - 1 - i
    b, a = get(leaky, run), get(fixed, run)
    ax.annotate("", xy=(a, yv), xytext=(b, yv), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    ax.scatter([b], [yv], s=28, facecolors="white", edgecolors=BEFORE, linewidths=1.6, zorder=3)
    ax.scatter([a], [yv], s=22, color=AFTER, zorder=3)
    ax.text(b, yv + 0.22, f"{b:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.text(a, yv + 0.22, f"{a:.3f}", ha="center", fontsize=6.5, color=INK)
ax.axvline(dino_best, color=INK2, ls="--", lw=0.8)
ax.text(dino_best, len(runs) - 0.45, f"DINOv2 (frozen, best score) {dino_best:.3f}", ha="right", fontsize=6.3, color=INK2)
ax.set_yticks(range(len(runs))); ax.set_yticklabels([NAMES[r] for r in runs][::-1])
ax.set_ylim(-0.5, len(runs) - 0.3); ax.set_xlim(0.83, 1.0)
ax.set_xlabel("Novel-subclass AUROC (kNN score)")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=28, facecolors="white", edgecolors=BEFORE, linewidths=1.6, label="before (leaky)")
ax.scatter([], [], s=22, color=AFTER, label="after per-round re-training")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32 / max(1, len(runs) / 2)), ncol=2, frameon=False, fontsize=6.5)
fig.savefig("fig_leak.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_leak.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
print("wrote fig_leak.pdf for", ", ".join(runs))
