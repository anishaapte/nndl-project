"""Figure 1: the pipeline, used unchanged for every feature extractor.
Run: python scripts/fig_pipeline.py  ->  fig_pipeline.pdf (and .png for checking)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, LINE = "#191919", "#666666", "#9a9a9a"
FILL, ACCENT_FILL, ACCENT = "#f3f3f3", "#e7f1fb", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})

fig, ax = plt.subplots(figsize=(7.2, 2.3))
ax.set_xlim(0, 137); ax.set_ylim(0, 38); ax.axis("off")


def box(x, y, w, h, title, sub="", accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=ACCENT_FILL if accent else FILL, ec=ACCENT if accent else LINE, lw=0.9))
    ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), title, ha="center", va="center",
            color=INK, fontsize=6.9, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", color=INK2, fontsize=6.3,
                linespacing=1.15)


def arrow(x0, y0, x1, y1, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0))


# row positions
top, bot, h = 21, 3, 10

box(0.5, 12, 13, h, "Image $x$", "64$\\times$64")
box(18, 12, 27, h, "Feature extractor", "ResNet-18, CLIP\nor DINOv2: $\\phi(x)$")
box(51, top, 22, h, "Linear classifier", "probability of\neach subclass")
box(78, top, 24, h, "Superclass probs", "sum of its subclasses")
box(51, bot, 22, h, "Novelty scores", "energy (subclass)\nkNN (superclass)", accent=True)
box(78, bot, 24, h, "Thresholds", "set by hiding\nknown classes", accent=True)
box(109, 12, 27, h, "Prediction", "superclass or novel\nsubclass or novel")

# arrows
arrow(13.9, 17, 17.6, 17)
arrow(45.4, 18.5, 50.6, top + 4)            # features -> classifier
arrow(45.4, 15.5, 50.6, bot + 6)            # features -> novelty
arrow(73.4, top + 5, 77.6, top + 5)
arrow(73.4, bot + 5, 77.6, bot + 5, ACCENT)
arrow(102.4, top + 5, 108.6, 18.5)
arrow(102.4, bot + 5, 108.6, 15.5, ACCENT)
ax.text(108, 6.5, "$q_{\\mathrm{sub}}, q_{\\mathrm{sup}}$", ha="center", va="center", color=ACCENT, fontsize=6.5)

fig.savefig("fig_pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_pipeline.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
print("saved fig_pipeline.pdf and fig_pipeline.png")
