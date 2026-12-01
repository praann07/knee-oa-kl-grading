"""Figures for paper_v4.tex / paper_midl_v4.tex (headline = convnext_s22k_448_3seed).

New file; it does not touch the older figures (fig_arms.pdf and fig_convnext_confusion.pdf
are for the earlier 72.77% ImageNet-1k model and are NOT used by the v4 paper).

fig_confusion_headline.pdf : confusion matrix read from
    results/kaggle_runs/convnext_s22k_448_3seed/metrics.json  ->  test_raw.confusion
fig_arms_v4.pdf : raw test accuracy with 95% CI for the 10 rows of Table 1.
    Values are copied from paper/RESULTS_FINAL.md Table 1 (same numbers as results/RESULTS_TABLE.md).

Run:  python -I paper/scripts/make_v4_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
M = json.loads((ROOT / "results/kaggle_runs/convnext_s22k_448_3seed/metrics.json").read_text(encoding="utf8"))

# ---------------- confusion matrix of the headline model ----------------
cm = np.array(M["test_raw"]["confusion"])
assert cm.shape == (5, 5) and cm.sum() == 1656, cm.sum()
assert round(np.trace(cm) / cm.sum(), 4) == M["test_raw"]["acc"]
rows = cm.sum(1, keepdims=True)
pct = 100.0 * cm / rows
fig, ax = plt.subplots(figsize=(3.4, 3.1))
ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center",
                fontsize=6.5, color="white" if pct[i, j] > 55 else "black")
labels = [f"G{k}" for k in range(5)]
ax.set_xticks(range(5), labels)
ax.set_yticks(range(5), labels)
ax.set_xlabel("Predicted grade", fontsize=8)
ax.set_ylabel("Reference grade", fontsize=8)
ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_confusion_headline.pdf")
plt.close(fig)

# ---------------- accuracy with 95% CI for the Table 1 rows -------------
# (label, acc %, ci_lo, ci_hi)  -- paper/RESULTS_FINAL.md Table 1
ROWS = [
    ("Scratch ResNet, image split (2 seeds)", 67.27, 64.9, 69.5),
    ("Scratch ResNet, participant split (2 seeds)", 67.75, 65.4, 70.0),
    ("ResNet-50 (4 seeds)", 69.02, 66.8, 71.1),
    ("ResNet-50 + wavelet (4 seeds)", 69.57, 67.3, 71.9),
    ("DINOv2 ViT-B/14, 25 ep (3 seeds)", 71.68, 69.4, 74.0),
    ("EfficientNetV2-S (3 seeds)", 72.16, 70.0, 74.5),
    ("ConvNeXt-S IN-1k (3 seeds)", 72.77, 70.5, 74.9),
    ("ConvNeXt-S IN-22k, headline (3 seeds)", 73.25, 71.1, 75.4),
    ("ConvNeXt-S IN-22k + LLRD (3 seeds)", 73.49, 71.4, 75.5),
    ("ConvNeXt-S IN-22k + multi-view (3 seeds)", 73.61, 71.5, 75.7),
]
fig, ax = plt.subplots(figsize=(3.5, 3.0))
y = np.arange(len(ROWS))[::-1]
for yy, (lab, a, lo, hi) in zip(y, ROWS):
    head = "headline" in lab
    ax.errorbar(a, yy, xerr=[[a - lo], [hi - a]], fmt="o", ms=4, capsize=2, lw=1,
                color="C3" if head else "C0")
ax.set_yticks(y, [r[0] for r in ROWS], fontsize=6)
ax.set_xlabel("Raw test accuracy (%), 95% bootstrap CI", fontsize=7)
ax.tick_params(axis="x", labelsize=7)
ax.grid(axis="x", lw=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_arms_v4.pdf")
plt.close(fig)
print("wrote fig_confusion_headline.pdf, fig_arms_v4.pdf in", OUT)
