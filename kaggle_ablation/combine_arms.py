"""Ensemble finished arms (e.g. ConvNeXt 3 seeds + EfficientNetV2-S 3 seeds) and report official-test metrics.

Usage:  python combine_arms.py ARM_DIR_A ARM_DIR_B [ARM_DIR_C ...]
Each ARM_DIR holds preds_test.csv (and metrics.json) from one finished arm. Probabilities of the arms are averaged with EQUAL
weights, fixed in advance (no weights are searched on the test set). Reports raw accuracy, QWK, macro-F1, balanced accuracy,
bootstrap 95% CI, per-grade F1, and a continuity-corrected McNemar test of the ensemble against each member.
No bias tuning: it needs validation probabilities, and ConvNeXt does not gain from it (see the notes).
"""
import csv, math, sys
from pathlib import Path
import numpy as np

NC = 5

def load(d):
    rows = list(csv.DictReader(open(Path(d) / "preds_test.csv")))
    files = [r["file"] for r in rows]
    y = np.array([int(r["true"]) for r in rows])
    p = np.array([[float(r[f"p_G{c}"]) for c in range(NC)] for r in rows])
    return files, y, p

def qwk(y, p):
    O = np.zeros((NC, NC))
    for a, b in zip(y, p):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(NC)] for i in range(NC)]) / (NC - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()

def f1_per(y, p):
    out = []
    for c in range(NC):
        tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
        out.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return out

def bal_acc(y, p):
    return float(np.mean([((p == c) & (y == c)).sum() / max(1, (y == c).sum()) for c in range(NC)]))

def boot_ci(correct, n=2000, seed=0):
    rng = np.random.default_rng(seed); k = len(correct)
    a = [correct[rng.integers(0, k, k)].mean() for _ in range(n)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

def mcnemar(ca, cb):
    n01 = int(((~ca) & cb).sum()); n10 = int((ca & (~cb)).sum())
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return n01, n10, chi, math.erfc(math.sqrt(chi / 2))

def main(dirs):
    data = [load(d) for d in dirs]
    files0, y0, _ = data[0]
    for d, (f, y, _) in zip(dirs, data):
        assert f == files0 and np.array_equal(y, y0), f"{d}: test files/labels do not match the first arm"
    P = np.mean([p for _, _, p in data], axis=0)
    pred = P.argmax(1)
    correct = pred == y0
    lo, hi = boot_ci(correct)
    print(f"ensemble of {len(dirs)} arms (equal weights): " + " + ".join(Path(d).name for d in dirs))
    print(f"  raw accuracy {correct.mean():.4f}  (95% CI {lo:.4f}-{hi:.4f})  n={len(y0)}")
    print(f"  QWK {qwk(y0, pred):.4f} | macro-F1 {np.mean(f1_per(y0, pred)):.4f} | balanced acc {bal_acc(y0, pred):.4f}")
    print("  per-grade F1: " + " ".join(f"G{c}={v:.3f}" for c, v in enumerate(f1_per(y0, pred))))
    for d, (_, _, p) in zip(dirs, data):
        cm = p.argmax(1) == y0
        n01, n10, chi, pv = mcnemar(cm, correct)
        print(f"  vs {Path(d).name}: member {cm.mean():.4f} | ensemble-only-right {n01} member-only-right {n10} | chi2 {chi:.2f} p {pv:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
