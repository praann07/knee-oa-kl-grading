"""Figures for paper/paper.tex (v2) built only from results/kaggle_runs/*/metrics.json and preds_test.csv."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "kaggle_runs"
FIG = ROOT / "paper" / "figures"
ARMS = [("baseline224", "Scratch, image split"),
        ("participant_split", "Scratch, participant split"),
        ("pretrained_r50", "ResNet-50 pretrained"),
        ("pretrained_r50_wavelet", "ResNet-50 + wavelet fusion")]
GRADES = ["G0", "G1", "G2", "G3", "G4"]

# Figure 1: raw test accuracy with bootstrap 95% CI
fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=300)
names, acc, lo, hi = [], [], [], []
for arm, label in ARMS:
    m = json.loads((RUNS / arm / "metrics.json").read_text())
    r = m["test_raw"]
    names.append(label); acc.append(100 * r["acc"])
    lo.append(100 * r["acc_ci95"][0]); hi.append(100 * r["acc_ci95"][1])
x = np.arange(len(ARMS))
err = np.array([np.array(acc) - np.array(lo), np.array(hi) - np.array(acc)])
ax.bar(x, acc, color=["#9bb7d4", "#9bb7d4", "#e0a458", "#c0504d"], width=0.6)
ax.errorbar(x, acc, yerr=err, fmt="none", ecolor="black", capsize=4, lw=1)
for i, a in enumerate(acc):
    ax.text(i, hi[i] + 0.6, f"{a:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5)
ax.set_ylabel("Test accuracy (%)", fontsize=9)
ax.set_ylim(55, 80)
ax.axhline(76, ls="--", lw=0.8, color="gray")
ax.text(3.45, 76.4, "benchmark target 76%", fontsize=7, color="gray", ha="right")
ax.tick_params(axis="y", labelsize=8)
ax.set_title("Official 1,656-image test set, raw ensemble, 2 seeds per arm", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "fig_arms.pdf"); plt.close(fig)

# Figure 2: confusion matrix of the wavelet arm (raw), row-normalised
m = json.loads((RUNS / "pretrained_r50_wavelet" / "metrics.json").read_text())
cm = np.array(m["test_raw"]["confusion"], dtype=float)
rown = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=300)
im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{int(cm[i, j])}\n{100*rown[i, j]:.0f}%", ha="center", va="center", fontsize=6.5,
                color="white" if rown[i, j] > 0.55 else "black")
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(GRADES, fontsize=8); ax.set_yticklabels(GRADES, fontsize=8)
ax.set_xlabel("Predicted grade", fontsize=9); ax.set_ylabel("Reference grade", fontsize=9)
ax.set_title("Wavelet arm, raw (n = 1,656)", fontsize=8.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(FIG / "fig_wavelet_confusion.pdf"); plt.close(fig)
print("wrote fig_arms.pdf and fig_wavelet_confusion.pdf")
