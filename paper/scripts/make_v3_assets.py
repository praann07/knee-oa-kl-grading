"""Tables, paired tests and figures for paper/paper.tex (v3). Reads only results/kaggle_runs/*/metrics.json and preds_test.csv.
Run: python paper/scripts/make_v3_assets.py   (prints every number used in the paper and writes the two figures)."""
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "kaggle_runs"
FIG = ROOT / "paper" / "figures"
GRADES = ["G0", "G1", "G2", "G3", "G4"]
# (directory, label, seeds, init, wavelet)
ARMS = [("baseline224", "Scratch ResNet, image split", "2", "scratch", "no"),
        ("participant_split", "Scratch ResNet, participant split", "2", "scratch", "no"),
        ("pretrained_r50_4seed", "ResNet-50", "4", "ImageNet", "no"),
        ("pretrained_r50_wavelet_4seed", "ResNet-50 + wavelet", "4", "ImageNet", "yes"),
        ("convnext_s_448_1seed", "ConvNeXt-S 448 px", "1", "ImageNet", "no"),
        ("convnext_s_wavelet_448_1seed", "ConvNeXt-S 448 px + wavelet", "1", "ImageNet", "yes"),
        ("convnext_s_448_3seed", "ConvNeXt-S 448 px", "3", "ImageNet", "no"),
        ("effnet_v2s_448_3seed", "EfficientNetV2-S 448 px", "3", "ImageNet", "no"),
        ("dinov2_attn_280_3seed", "DINOv2 ViT-B/14 280 px", "3", "DINOv2", "no")]

def metrics(d):
    return json.loads((RUNS / d / "metrics.json").read_text())

def preds(d):
    rows = list(csv.DictReader(open(RUNS / d / "preds_test.csv")))
    return ({r["file"]: (int(r["true"]), int(r["pred_raw"]), int(r["pred_tuned"])) for r in rows},
            np.array([[float(r[f"p_G{c}"]) for c in range(5)] for r in rows]), [r["file"] for r in rows])

def mcnemar(da, db, idx):
    pa, pb = preds(da)[0], preds(db)[0]
    assert pa.keys() == pb.keys()
    ca = np.array([pa[k][idx] == pa[k][0] for k in pa]); cb = np.array([pb[k][idx] == pb[k][0] for k in pa])
    b_only = int(((~ca) & cb).sum()); a_only = int((ca & (~cb)).sum())
    chi = (abs(b_only - a_only) - 1) ** 2 / (b_only + a_only) if b_only + a_only else 0.0
    return ca.mean(), cb.mean(), b_only, a_only, chi, math.erfc(math.sqrt(chi / 2))

print("=== Table rows (raw accuracy, 95% CI, tuned accuracy, kappa raw, macro-F1 raw, balanced acc raw, G1 F1 raw)")
for d, label, seeds, init, wav in ARMS:
    m = metrics(d); r, t = m["test_raw"], m["test_bias_tuned"]
    print(f"{label} & {init} & {wav} & {seeds} & {100*r['acc']:.2f} & {100*r['acc_ci95'][0]:.1f}--{100*r['acc_ci95'][1]:.1f} & "
          f"{100*t['acc']:.2f} & {r['kappa_quadratic']:.3f} & {r['macro_f1']:.3f} & {r['balanced_acc']:.3f} & {r['per_grade']['G1']['f1']:.3f} \\\\")

print("\n=== Paired McNemar tests (continuity-corrected), official 1,656 test images")
pairs = [("pretrained_r50_4seed", "pretrained_r50_wavelet_4seed", "R50 control -> R50+wavelet (4 seeds each)"),
         ("convnext_s_448_1seed", "convnext_s_wavelet_448_1seed", "ConvNeXt 1 seed -> +wavelet 1 seed"),
         ("pretrained_r50_4seed", "convnext_s_448_3seed", "R50 4 seeds -> ConvNeXt 3 seeds"),
         ("pretrained_r50_wavelet_4seed", "convnext_s_448_3seed", "R50+wavelet 4 seeds -> ConvNeXt 3 seeds"),
         ("convnext_s_448_1seed", "convnext_s_448_3seed", "ConvNeXt 1 seed -> 3 seeds"),
         ("convnext_s_448_3seed", "effnet_v2s_448_3seed", "ConvNeXt 3 seeds -> EfficientNetV2-S 3 seeds")]
for a, b, name in pairs:
    for lab, idx in (("raw", 1), ("tuned", 2)):
        aa, bb, b_only, a_only, chi, p = mcnemar(a, b, idx)
        print(f"{name} [{lab}]: {100*aa:.2f} -> {100*bb:.2f} | second-only-right {b_only} first-only-right {a_only} | chi2 {chi:.2f} p {p:.4f}")

# cross-architecture ensemble (equal weights of the two arms' probabilities, no tuning)
pc, Pc, files = preds("convnext_s_448_3seed"); pe, Pe, files_e = preds("effnet_v2s_448_3seed")
assert files == files_e
y = np.array([pc[f][0] for f in files]); ens = ((Pc + Pe) / 2).argmax(1)
ok = ens == y; cc = np.array([pc[f][1] == pc[f][0] for f in files])
rng = np.random.default_rng(0); boots = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(2000)]
n01 = int(((~cc) & ok).sum()); n10 = int((cc & (~ok)).sum()); chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
print(f"\nEnsemble ConvNeXt(3)+EffNet(3), equal weights: acc {100*ok.mean():.2f} CI {100*np.percentile(boots,2.5):.1f}--{100*np.percentile(boots,97.5):.1f} "
      f"| vs ConvNeXt 3 seeds: ens-only {n01} cnx-only {n10} chi2 {chi:.2f} p {math.erfc(math.sqrt(chi/2)):.4f}")

# Figure 1: raw accuracy with CI for every arm
fig, ax = plt.subplots(figsize=(3.5, 3.1), dpi=300)
labels, acc, lo, hi, colors = [], [], [], [], []
pal = {"scratch": "#9bb7d4", "ImageNet": "#e0a458", "DINOv2": "#7fa66a"}
for d, label, seeds, init, wav in ARMS:
    r = metrics(d)["test_raw"]
    labels.append(f"{label.replace(', 448 px', '').replace(' 448 px', '')} ({seeds} seed{'s' if seeds != '1' else ''})")
    acc.append(100 * r["acc"]); lo.append(100 * r["acc_ci95"][0]); hi.append(100 * r["acc_ci95"][1])
    colors.append("#c0504d" if "ConvNeXt" in label else pal[init])
y = np.arange(len(acc))[::-1]; err = np.array([np.array(acc) - np.array(lo), np.array(hi) - np.array(acc)])
ax.barh(y, acc, color=colors, height=0.62); ax.errorbar(acc, y, xerr=err, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
for yi, a, h in zip(y, acc, hi):
    ax.text(h + 0.25, yi, f"{a:.1f}", va="center", fontsize=6)
ax.axvline(76.93, ls="--", lw=0.8, color="gray"); ax.text(76.7, y[-1] + 0.2, "Pi et al. 76.93\n(protocol differs)", fontsize=5.5, color="gray", ha="right", va="center")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=5.8); ax.set_xlim(62, 78); ax.set_xlabel("Raw test accuracy (%)", fontsize=7)
ax.tick_params(axis="x", labelsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "fig_arms.pdf"); plt.close(fig)

# Figure 2: confusion matrix of ConvNeXt-S, 3 seeds (raw)
cm = np.array(metrics("convnext_s_448_3seed")["test_raw"]["confusion"], dtype=float); rown = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=300); im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{int(cm[i, j])}\n{100*rown[i, j]:.0f}%", ha="center", va="center", fontsize=6.5, color="white" if rown[i, j] > 0.55 else "black")
ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(GRADES, fontsize=8); ax.set_yticklabels(GRADES, fontsize=8)
ax.set_xlabel("Predicted grade", fontsize=9); ax.set_ylabel("Reference grade", fontsize=9); ax.set_title("ConvNeXt-S, 3 seeds, raw (n = 1,656)", fontsize=8.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout(); fig.savefig(FIG / "fig_convnext_confusion.pdf"); plt.close(fig)
print("\nwrote fig_arms.pdf and fig_convnext_confusion.pdf")
