"""DINOv2 arm vs ConvNeXt-S / EfficientNetV2-S on the official 1,656 test images, plus equal-weight ensembles.
Ensembles are fixed in advance (equal probability weights, raw argmax, no tuning on test); none is selected by test accuracy.
Run: python paper/scripts/dinov2_assets.py > paper/trace/dinov2_output.txt"""
import csv, json, math
from pathlib import Path
import numpy as np
RUNS = Path(__file__).resolve().parents[2] / "results" / "kaggle_runs"
def load(d):
    rows = list(csv.DictReader(open(RUNS / d / "preds_test.csv")))
    return [r["file"] for r in rows], np.array([int(r["true"]) for r in rows]), np.array([[float(r[f"p_G{c}"]) for c in range(5)] for r in rows])
arms = {"ConvNeXt-S": "convnext_s_448_3seed", "EffNetV2-S": "effnet_v2s_448_3seed", "DINOv2": "dinov2_attn_280_3seed"}
D = {k: load(v) for k, v in arms.items()}
files, y, _ = D["ConvNeXt-S"]
for k, (f, yy, _) in D.items(): assert f == files and (yy == y).all(), k
def qwk(y, p):
    O = np.zeros((5, 5))
    for a, b in zip(y, p): O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(5)] for i in range(5)]) / 16
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def report(name, P, ref=None):
    p = P.argmax(1); ok = p == y
    rng = np.random.default_rng(0); b = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(2000)]
    s = f"{name}: acc {100*ok.mean():.2f} CI {100*np.percentile(b,2.5):.1f}--{100*np.percentile(b,97.5):.1f} qwk {qwk(y,p):.4f}"
    if ref is not None:
        rok = ref.argmax(1) == y; n01 = int(((~rok) & ok).sum()); n10 = int((rok & (~ok)).sum())
        chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
        s += f" | vs ConvNeXt-S 3 seeds: this-only {n01} cnx-only {n10} chi2 {chi:.2f} p {math.erfc(math.sqrt(chi/2)):.4f}"
    print(s)
C, E, V = D["ConvNeXt-S"][2], D["EffNetV2-S"][2], D["DINOv2"][2]
print("(argmax of the saved per-model probabilities; single-model rows can differ from metrics.json by tie handling)")
report("ConvNeXt-S 3 seeds", C); report("EffNetV2-S 3 seeds", E, C); report("DINOv2 attn 3 seeds", V, C)
report("Ensemble ConvNeXt+DINOv2 (equal)", (C + V) / 2, C)
report("Ensemble ConvNeXt+EffNet+DINOv2 (equal)", (C + E + V) / 3, C)
m = json.loads((RUNS / arms["DINOv2"] / "metrics.json").read_text())
print("metrics.json DINOv2 raw acc", m["test_raw"]["acc"], "CI", m["test_raw"]["acc_ci95"], "kappa", m["test_raw"]["kappa_quadratic"], "tuned acc", m["test_bias_tuned"]["acc"])
