"""
Collect every finished Kaggle run into one table, with exact McNemar tests against two reference runs.
CPU only, runs in seconds. No training. Needs: numpy, scipy.

USAGE (from the folder resnet_only_kaggle):

  # 1) put a new results.zip from Kaggle into results/kaggle_runs/<arm>_3seed and print the table:
  python kaggle_ablation/collect_results.py --ingest "C:/Users/Som Praneeth/Downloads/results.zip"

  # 2) only print the table of what is already saved:
  python kaggle_ablation/collect_results.py

What it does NOT do: it never picks a winner. The headline model must come from
kaggle_ablation/select_on_val.py (validation only). The numbers here are TEST numbers, for reporting.

Output: prints a markdown table and also writes results/RESULTS_TABLE.md
"""
import argparse
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

try:
    from scipy.stats import binomtest
except Exception:  # very old scipy
    binomtest = None

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "kaggle_runs"
REF_MAIN = "convnext_s_448_3seed"      # clean ConvNeXt-S 3-seed ensemble, 72.77 %, the audited reference
REF_S22K = "convnext_s22k_448_3seed"   # reproduced 22k-pretrained ConvNeXt-S, 73.25 %


def mcnemar_exact(pred_a, pred_b, y):
    """Exact two-sided McNemar test on per-image correctness. Returns (a_only, b_only, p)."""
    a_only = sum(1 for p, q, t in zip(pred_a, pred_b, y) if p == t and q != t)
    b_only = sum(1 for p, q, t in zip(pred_a, pred_b, y) if q == t and p != t)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    if binomtest is not None:
        return a_only, b_only, float(binomtest(a_only, n, 0.5).pvalue)
    from math import comb
    k = min(a_only, b_only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return a_only, b_only, p


def read_preds(d):
    f = d / "preds_test.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    return {r["file"]: (int(r["true"]), int(r["pred_raw"])) for r in rows}


def paired(a_dir, b_dir):
    """McNemar of run a vs run b on RAW predictions (the headline decoder). None if files are missing."""
    pa, pb = read_preds(a_dir), read_preds(b_dir)
    if pa is None or pb is None or set(pa) != set(pb):
        return None
    files = sorted(pa)
    y = [pa[f][0] for f in files]
    return mcnemar_exact([pa[f][1] for f in files], [pb[f][1] for f in files], y)


def ingest(zip_path, name=None):
    zip_path = Path(zip_path)
    if not zip_path.exists():
        sys.exit(f"zip not found: {zip_path}")
    tmp = ROOT / "results" / "_ingest_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    metrics_files = list(tmp.rglob("metrics.json"))
    if not metrics_files:
        sys.exit("no metrics.json inside the zip. Was the run finished? See ROADMAP.md, troubleshooting.")
    for mf in metrics_files:
        m = json.load(open(mf, encoding="utf-8"))
        if m.get("smoke_test"):
            print(f"SKIP {mf.parent.name}: this is a SMOKE TEST run (1 epoch), not a real result.")
            continue
        arm = m.get("arm", mf.parent.name)
        dest = RUNS / (name or f"{arm}_3seed")
        if dest.exists() and any(dest.iterdir()):
            print(f"NOTE {dest.name} already exists, files with the same name are overwritten.")
        dest.mkdir(parents=True, exist_ok=True)
        for f in mf.parent.iterdir():
            if f.is_file():
                shutil.copy2(f, dest / f.name)
        gaps = list(tmp.rglob("gap_table.csv"))
        if gaps:
            shutil.copy2(gaps[0], dest / "gap_table.csv")
        print(f"SAVED {arm} -> {dest}")
    shutil.rmtree(tmp)


def build_table():
    ref_main, ref_22k = RUNS / REF_MAIN, RUNS / REF_S22K
    lines = [
        "| run | raw acc % | 95% CI | QWK | bal. acc | macro-F1 | G1 recall | p vs ConvNeXt-S 3-seed (72.77) | p vs ConvNeXt-S 22k (73.25) | probs.npz |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in sorted(RUNS.iterdir()):
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        m = json.load(open(mf, encoding="utf-8"))
        t = m["test_raw"]
        ci = t.get("acc_ci95")
        ci_s = f"{100*ci[0]:.1f}-{100*ci[1]:.1f}" if ci else "-"
        pg = t.get("per_grade")
        g1 = "-"
        if isinstance(pg, dict):
            for k in ("1", 1, "G1"):
                if k in pg:
                    v = pg[k]
                    g1 = f"{v.get('recall', float('nan')):.3f}" if isinstance(v, dict) else f"{v:.3f}"
                    break
        elif isinstance(pg, list) and len(pg) > 1:
            v = pg[1]
            g1 = f"{v.get('recall', float('nan')):.3f}" if isinstance(v, dict) else f"{v:.3f}"
        cells = []
        for ref in (ref_main, ref_22k):
            if d.name == ref.name:
                cells.append("(reference)")
                continue
            r = paired(d, ref)
            cells.append("n/a" if r is None else f"{r[2]:.3f} ({r[0]}/{r[1]})")
        flag = " SMOKE" if m.get("smoke_test") else ""
        lines.append(
            f"| {d.name}{flag} | {100*t['acc']:.2f} | {ci_s} | {t['kappa_quadratic']:.4f} | "
            f"{t['balanced_acc']:.4f} | {t['macro_f1']:.4f} | {g1} | {cells[0]} | {cells[1]} | "
            f"{'yes' if (d/'probs.npz').exists() else 'no'} |"
        )
    note = (
        "\n(p = exact McNemar on raw test predictions; the pair in brackets = images only this run got right / "
        "only the reference got right. p > 0.05 means no resolvable difference. These are TEST numbers for reporting; "
        "the headline model is chosen only by kaggle_ablation/select_on_val.py on validation data.)\n"
    )
    return "\n".join(lines) + "\n" + note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", help="path to a results.zip downloaded from Kaggle")
    ap.add_argument("--name", help="folder name under results/kaggle_runs (default <arm>_3seed)")
    a = ap.parse_args()
    if a.ingest:
        ingest(a.ingest, a.name)
    table = build_table()
    out = ROOT / "results" / "RESULTS_TABLE.md"
    out.write_text("# All saved runs (auto-generated by kaggle_ablation/collect_results.py)\n\n" + table, encoding="utf-8")
    print(table)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
