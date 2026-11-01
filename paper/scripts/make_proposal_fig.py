"""Architecture figure for PROPOSAL.md: the current from-scratch ResNet (solid) and the proposed variants (dashed).
Layer sizes are read from kaggle_ablation/base_cell1.py (ResNet class, v5). Output: paper/figures/fig_proposal_architecture.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_proposal_architecture.png"

fig, ax = plt.subplots(figsize=(13, 6.2), dpi=300)
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, text, dashed=False, color="#dbe9f6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                linewidth=1.4, edgecolor="#333", facecolor=color,
                                linestyle=(0, (4, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)


def arrow(x1, y1, x2, y2, dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="#333",
                                linestyle=(0, (4, 2)) if dashed else "-"))


ax.text(0.1, 5.95, "A. Current from-scratch model (solid): 5,309,765 parameters", fontsize=10.5, weight="bold")
y0, h = 4.2, 1.1
box(0.1, y0, 1.35, h, "Input\n224x224, 1 ch\n(3 ch copy)")
box(1.7, y0, 1.6, h, "Stem\nconv3x3 64\nBN, ReLU, maxpool /2")
box(3.55, y0, 1.6, h, "Stage 1\n2 res blocks, 64 ch\n112x112")
box(5.4, y0, 1.6, h, "Stage 2\ndown 128 + 2 res\n56x56")
box(7.25, y0, 1.6, h, "Stage 3\ndown 256 + 2 res\n28x28")
box(9.1, y0, 1.6, h, "Stage 4\ndown 256 + 1 res\n14x14")
box(10.95, y0, 1.0, h, "GAP\n256")
box(12.1, y0, 0.8, h, "FC 256\nhead\n-> 5", color="#c9f0d0")
for x in [1.45, 3.3, 5.15, 7.0, 8.85, 10.7, 11.95]:
    arrow(x, y0 + h / 2, x + 0.1, y0 + h / 2)

ax.text(0.1, 3.75, "Training (current): rotation pretext (15 ep, train images only) -> CleanLab down-weight 0.3x "
        "-> focal loss (gamma 2) + ordinal soft labels (0.15) + ordinal MSE -> AdamW, EMA 0.998, 80 ep, "
        "4 seeds -> flip TTA -> kappa-weighted ensemble -> per-class bias tuned on validation (macro F1).",
        fontsize=7.8, wrap=True, va="top")

ax.text(0.1, 2.45, "B. Proposed variants (dashed): each is one change, tested alone", fontsize=10.5, weight="bold")
box(0.1, 1.0, 2.6, 1.0, "(a) Participant-grouped\nvalidation split\n(StratifiedGroupKFold 6)", dashed=True, color="#fff2cc")
box(3.1, 1.0, 2.6, 1.0, "(b) Contralateral branch\nother knee of same\nparticipant -> shared backbone", dashed=True, color="#fff2cc")
box(6.1, 1.0, 2.6, 1.0, "(c) Conformal wrapper\nprediction sets on softmax,\ncalibrated on grouped split", dashed=True, color="#fff2cc")
box(9.1, 1.0, 2.6, 1.0, "(e) Wavelet branch (ablation)\nHaar LL/LH/HL/HH, gated\nfusion at 2 scales", dashed=True, color="#fff2cc")
ax.text(0.1, 0.35, "(d) Label-noise ordinal training: CleanLab confident-joint output turned into soft labels "
        "(ablation vs current soft labels). Status and evidence: see PROPOSAL.md section 3.",
        fontsize=7.8)

fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
