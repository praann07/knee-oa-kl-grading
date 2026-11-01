"""Generate every figure of the paper from the real result files (results.json, predictions CSV, parsed training logs)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib import font_manager

SP = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R = Path(r"C:\Users\Som Praneeth\Desktop\dl final complete project\resnet_only_kaggle")
res = json.load(open(R / "results.json"))
logs = json.load(open(SP / "data" / "logs.json"))
stats = json.load(open(SP / "data" / "stats.json"))

avail = {f.name for f in font_manager.fontManager.ttflist}
serif = [f for f in ("Times New Roman", "STIXGeneral", "DejaVu Serif") if f in avail] or ["serif"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": serif, "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, PURPLE, GRAY, RED = "#0072B2", "#D55E00", "#009E73", "#7B3F98", "#6B7280", "#B3261E"
SEED_COL = [BLUE, ORANGE, GREEN, PURPLE]
GRADES = ["G0", "G1", "G2", "G3", "G4"]
NAMES = ["Healthy", "Doubtful", "Minimal", "Moderate", "Severe"]


def box(ax, x, y, w, h, text, fc="#EAF2FB", ec=BLUE, fs=6.6, bold_first=True, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=fc, ec=ec, lw=lw))
    lines = text.split("\n")
    n = len(lines); lh = 9.2
    y0 = y + h / 2 + (n - 1) * lh / 2
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y0 - i * lh, ln, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal")


def arrow(ax, p, q, text=None, rad=0.0, fs=6.0, dy=0, dx=0, color="#333333"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, ha="center", va="center", fontsize=fs, style="italic", color="#333333",
                bbox=dict(fc="white", ec="none", pad=0.6))


# ------------------------------------------------------------------ Fig. 1 pipeline
fig = plt.figure(figsize=(7.16, 2.35))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 716); ax.set_ylim(0, 235); ax.axis("off")
W, H, G = 98, 70, 24
xs = [6 + i * (W + G) for i in range(6)]
yc = 117
box(ax, xs[0], yc - H / 2, W, H, "Knee X-ray data\nKL grades 0–4\n4,911 train / 867 val\n4,008 test", fc="#F3F4F6", ec=GRAY)
box(ax, xs[1], yc - H / 2, W, H, "Preprocessing\ngray, 224×224\nscaled to [−1, 1]\nGPU augmentation", fc="#F3F4F6", ec=GRAY)
box(ax, xs[2], 150, W, 62, "CleanLab (IV-A)\nout-of-fold predictions\n988 labels get 0.3×\nsample weight", fc="#FDF1E7", ec=ORANGE)
box(ax, xs[2], 22, W, 62, "Pretraining (IV-B)\nrotation task, 15\nepochs, train images\nonly, no labels", fc="#E8F6F1", ec=GREEN)
box(ax, xs[3], yc - H / 2, W, H, "4 × ResNet (IV-C–E)\nfocal + ordinal loss\nAdamW, 80 epochs\nseeds 1–4", fc="#EAF2FB", ec=BLUE)
box(ax, xs[4], yc - H / 2, W, H, "Ensemble (IV-F)\nflip TTA, κ-weighted\naverage, class bias b\n(tuned on validation)", fc="#F3ECF7", ec=PURPLE)
box(ax, xs[5], yc - 25, W, 50, "KL grade\nG0 … G4", fc="#F3F4F6", ec=GRAY, fs=7.2)
arrow(ax, (xs[0] + W, yc), (xs[1], yc))
arrow(ax, (xs[1] + W, yc + 14), (xs[2], 181), rad=-0.12)
arrow(ax, (xs[1] + W, yc - 14), (xs[2], 53), rad=0.12)
arrow(ax, (xs[2] + W, 181), (xs[3], yc + 18), "sample\nweights", rad=0.12, dy=15, dx=0)
arrow(ax, (xs[2] + W, 53), (xs[3], yc - 18), "initial\nweights", rad=-0.12, dy=-15, dx=0)
arrow(ax, (xs[3] + W, yc), (xs[4], yc), "4 models", dy=9)
arrow(ax, (xs[4] + W, yc), (xs[5], yc))
fig.savefig(OUT / "fig_pipeline.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 2 architecture
fig = plt.figure(figsize=(7.16, 2.55))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 716); ax.set_ylim(0, 255); ax.axis("off")
blocks = [
    ("Input", "224×224×3", "", "#F3F4F6", GRAY),
    ("Entry", "Conv3×3-64", "BN, ReLU, MaxPool", "#EAF2FB", BLUE),
    ("Stage 1", "2 × ResBlock", "64 ch.", "#EAF2FB", BLUE),
    ("Stage 2", "↓ + 2 × ResBlock", "128 ch.", "#EAF2FB", BLUE),
    ("Stage 3", "↓ + 2 × ResBlock", "256 ch.", "#EAF2FB", BLUE),
    ("Stage 4", "↓ + 1 × ResBlock", "256 ch.", "#EAF2FB", BLUE),
    ("GAP", "global avg.", "pooling", "#F3F4F6", GRAY),
    ("Head", "FC-256, BN, ReLU", "Drop 0.4, FC-5", "#F3ECF7", PURPLE),
]
shapes = ["", "112×112×64", "112×112×64", "56×56×128", "28×28×256", "14×14×256", "256", "5 logits"]
params = ["", "1,856", "147,968", "664,832", "2,656,768", "1,771,008", "0", "67,333"]
bw, bh, gap = 74, 62, 15
x0 = 8
ytop = 165
for i, ((t, l1, l2, fc, ec), sh, pa) in enumerate(zip(blocks, shapes, params)):
    x = x0 + i * (bw + gap)
    box(ax, x, ytop, bw, bh, f"{t}\n{l1}\n{l2}" if l2 else f"{t}\n{l1}", fc=fc, ec=ec, fs=6.0)
    if sh:
        ax.text(x + bw / 2, ytop - 9, sh, ha="center", va="center", fontsize=6.2, color="#111111")
    if pa:
        ax.text(x + bw / 2, ytop - 19, f"{pa} par.", ha="center", va="center", fontsize=5.8, color=GRAY)
    if i:
        arrow(ax, (x - gap + 1, ytop + bh / 2), (x - 1, ytop + bh / 2))
ax.text(8, 245, "Overall stride 16; 5,309,765 parameters; random initialisation (no pretrained weights)", fontsize=6.8, va="center")
# residual block detail
rx, ry = 70, 36
ax.text(8, 131, "Residual block ResBlock(c), c channels", fontsize=6.8, fontweight="bold", va="center")
items = [("x", 8, 28, "#F3F4F6", GRAY), ("Conv 3×3\nBN, ReLU", 52, 56, "#EAF2FB", BLUE), ("Conv 3×3\nBN", 130, 56, "#EAF2FB", BLUE),
         ("+", 214, 22, "#FDF1E7", ORANGE), ("ReLU", 258, 36, "#EAF2FB", BLUE), ("y", 316, 28, "#F3F4F6", GRAY)]
yb = 52; hb = 40
for lab, x, w, fc, ec in items:
    box(ax, x, yb, w, hb, lab, fc=fc, ec=ec, fs=6.2, bold_first=False)
for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]:
    xa = items[a][1] + items[a][2]; xb = items[b][1]
    arrow(ax, (xa + 1, yb + hb / 2), (xb - 1, yb + hb / 2))
ax.add_patch(FancyArrowPatch((22, yb + hb + 1), (225, yb + hb + 1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=ORANGE,
                             connectionstyle="arc3,rad=-0.2"))
ax.text(124, yb + hb + 9, "identity shortcut", fontsize=6.0, ha="center", color=ORANGE, style="italic", bbox=dict(fc="white", ec="none", pad=0.5))
ax.text(8, 30, r"$\mathbf{y}=\mathrm{ReLU}\!\left(\mathrm{BN}(\mathrm{Conv}(\mathrm{ReLU}(\mathrm{BN}(\mathrm{Conv}(\mathbf{x})))))+\mathbf{x}\right)$", fontsize=7.2, va="center")
# downsample + head detail
ax.text(400, 131, "Between stages and at the head", fontsize=6.8, fontweight="bold", va="center")
box(ax, 400, 58, 150, 58, "↓ (down-sampling)\nConv 3×3, stride 2\nBN, ReLU (replaces pooling)", fc="#EAF2FB", ec=BLUE, fs=6.2, bold_first=False)
box(ax, 566, 58, 142, 58, "Classifier head\nLinear 256→256 (no bias)\nBN, ReLU, Dropout 0.4\nLinear 256→5", fc="#F3ECF7", ec=PURPLE, fs=6.2, bold_first=False)
ax.text(400, 30, "Kaiming-normal initialisation of convolution and linear weights.", fontsize=6.4, va="center", style="italic")
fig.savefig(OUT / "fig_architecture.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 3 training curves
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
for k, tag in enumerate(["d_s1", "d_s2", "d_s3", "d_s4"]):
    h = logs["hist"][tag]; ep = np.array(h["epoch"])
    axes[0].plot(ep, h["train"], color=SEED_COL[k], lw=0.9, label=f"seed {k + 1}")
    axes[0].plot(ep, h["val_loss"], color=SEED_COL[k], lw=0.9, ls="--")
    axes[1].plot(ep, h["kappa_ema"], color=SEED_COL[k], lw=0.9, label=f"seed {k + 1}")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].set_title("(a) Training (solid) and validation (dashed) loss", fontsize=8)
axes[0].legend(frameon=False, ncol=2, loc="upper right"); axes[0].set_xlim(0, 80)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation κ"); axes[1].set_ylim(0.1, 0.9); axes[1].set_xlim(0, 80)
axes[1].set_title("(b) Validation quadratic κ (EMA weights)", fontsize=8)
axes[1].legend(frameon=False, ncol=2, loc="lower right")
for a in axes: a.grid(alpha=0.25, lw=0.4)
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig_training_curves.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 4 confusion matrices (all 4,008 test images)
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.05))
for ax, key, title in [(axes[0], "raw", "(a) Raw ensemble"), (axes[1], "tuned", "(b) Final (bias-tuned) ensemble")]:
    cm = np.array(res["all_test_4008"][key]["cm"]); pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            col = "white" if pct[i, j] > 0.55 else "black"
            ax.text(j, i - 0.09, f"{cm[i, j]}", ha="center", va="center", fontsize=8, fontweight="bold", color=col)
            ax.text(j, i + 0.24, f"{pct[i, j] * 100:.1f}%", ha="center", va="center", fontsize=6.3, color=col)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([f"{g}\n{n}" for g, n in zip(GRADES, NAMES)], fontsize=6.8)
    ax.set_yticklabels([f"{g} {n}" for g, n in zip(GRADES, NAMES)], fontsize=6.8)
    ax.set_xlabel("Predicted grade"); ax.set_title(title, fontsize=8)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.5)
axes[0].set_ylabel("True grade")
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "fig_confusion.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 5 per-class F1
raw_f1 = res["all_test_4008"]["raw"]["f1_per_class"]; fin_f1 = res["all_test_4008"]["tuned"]["f1_per_class"]
fig, ax = plt.subplots(figsize=(3.45, 2.3))
x = np.arange(5); w = 0.36
b1 = ax.bar(x - w / 2, raw_f1, w, color="#9DB7D5", label="Raw", edgecolor="black", lw=0.4)
b2 = ax.bar(x + w / 2, fin_f1, w, color=BLUE, label="Final (bias-tuned)", edgecolor="black", lw=0.4)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels([f"{g}\n{n}" for g, n in zip(GRADES, NAMES)], fontsize=6.8)
ax.set_ylim(0, 1.0); ax.set_ylabel("F1 score"); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.4, bbox_to_anchor=(0, 1.1))
ax.grid(axis="y", alpha=0.25, lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT / "fig_f1.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 6 accuracy vs published work
rows = [("Pi et al. 2023", 76.93, "pre"), ("CLIP-KOA 2025", 71.86, "pre"), ("OsteoHRNet 2024", 71.74, "unk"), ("DenseNet-161+ORM 2022", 70.23, "unk"),
        ("VGG-19+ordinal 2019", 69.7, "pre"), ("EfficientNetB5 2025", 66.36, "pre"), ("This work (official test)", 65.94, "scr")]
col = {"pre": "#9DB7D5", "unk": "#C9CDD3", "scr": ORANGE}
fig, ax = plt.subplots(figsize=(3.45, 2.7))
yy = np.arange(len(rows))[::-1]
for yv, (name, acc, kind) in zip(yy, rows):
    ax.barh(yv, acc, color=col[kind], edgecolor="black", lw=0.4, height=0.68)
    ax.text(acc + 0.4, yv, f"{acc:.1f}", va="center", fontsize=6.6)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
ax.set_xlim(55, 80); ax.set_xlabel("Reported test accuracy (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=col["pre"], ec="black", lw=0.4, label="Pretrained"), Patch(fc=col["unk"], ec="black", lw=0.4, label="Pretraining not verified"),
                   Patch(fc=col["scr"], ec="black", lw=0.4, label="From scratch")], frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.36, -0.2), ncol=2)
ax.grid(axis="x", alpha=0.25, lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT / "fig_published.pdf"); plt.close(fig)
print("figures written to", OUT, "| font:", serif[0])
