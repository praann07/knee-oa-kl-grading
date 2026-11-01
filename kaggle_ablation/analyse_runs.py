# ==========================================================================================
# STEP 2 (CPU only, about 1-3 minutes per run, no training). Reads the saved probabilities of finished runs.
#
# 1. DECODING FIX. The paper's per-class bias is tuned on 867 validation images, and its test effect was
#    unstable. This script compares four decoders, all tuned on VALIDATION ONLY:
#      raw            : kappa-weighted ensemble, argmax (no tuning)
#      bias_full      : one bias vector tuned on the full validation set (the paper's method)
#      bias_bagged    : the bias tuned on 200 bootstrap resamples of validation, then AVERAGED (variance reduction)
#      thresholds     : expected-grade thresholds tuned on validation (ordinal decoder)
#    The bagged decoder is the proposed fix. Its stability is shown by the spread of the bootstrap biases.
#    Test numbers are reported for every decoder; none is chosen by looking at the test set.
#
# 2. COMPARISON. Single-model and ensemble numbers for every run, with paired bootstrap 95% intervals
#    against the baseline, so ablation effects can be judged against the noise.
#
# Run it on Kaggle after the runs finish (add /kaggle/working/abl as input, or run in the same session).
# ==========================================================================================
import json
from pathlib import Path
import numpy as np

ABL_ROOT = Path("/kaggle/working/abl")      # where run_experiment.py wrote each run
if not ABL_ROOT.exists():
    ABL_ROOT = Path("abl")                  # local fallback
RUNS = ["baseline", "no_cleanlab", "no_ssl", "no_ordinal", "no_focal", "no_ema", "participant_split"]
# Folder of the v5 test images (same as in training) -- used to rebuild the test labels in the same order.
DATA_DIR = "/kaggle/input/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity"
NC = 5
B_BOOT = 200            # bootstrap resamples for bagged bias
B_CI = 2000             # bootstrap resamples for test intervals
SEED = 42


def find_base():
    for c in [Path(DATA_DIR), Path("dataset")]:
        if all((c / s).is_dir() for s in ("train", "test", "val")):
            return c
    raise FileNotFoundError("set DATA_DIR to the dataset folder (train/ test/ val/ auto_test/)")


def test_labels_in_order(base):
    """Same order as run_experiment.py: folders test, auto_test, val; inside each, classes 0..4; files sorted."""
    ys = []
    for s in ("test", "auto_test", "val"):
        if (base / s).is_dir():
            for c in range(NC):
                n = sum(1 for p in (base / s / str(c)).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
                ys += [c] * n
    return np.array(ys, dtype=np.int64)


def macro_f1(y, pred):
    cm = np.bincount(y * NC + pred, minlength=NC * NC).reshape(NC, NC)
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1); r = tp / np.maximum(cm.sum(1), 1)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return f.mean()


def kappa_q(y, pred):
    W = np.array([[(i - j) ** 2 for j in range(NC)] for i in range(NC)], dtype=float)
    O = np.bincount(y * NC + pred, minlength=NC * NC).reshape(NC, NC).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def tune_bias(logp, y, passes=3):
    b, best = np.zeros(NC), macro_f1(y, logp.argmax(1))
    grid = np.arange(-1.5, 1.51, 0.1)
    for _ in range(passes):
        for c in range(NC):
            for g in grid:
                b2 = b.copy(); b2[c] = g
                s = macro_f1(y, (logp + b2).argmax(1))
                if s > best + 1e-9:
                    best, b = s, b2
    return b


def tune_thresholds(P, y, passes=3):
    E = (P * np.arange(NC)).sum(1)
    th = np.array([0.5, 1.5, 2.5, 3.5]); best = macro_f1(y, np.digitize(E, th))
    for _ in range(passes):
        for i in range(4):
            lo = th[i - 1] + 0.02 if i > 0 else -0.5
            hi = th[i + 1] - 0.02 if i < 3 else 4.5
            for g in np.arange(max(lo, th[i] - 0.6), min(hi, th[i] + 0.6) + 1e-9, 0.02):
                t2 = th.copy(); t2[i] = g
                s = macro_f1(y, np.digitize(E, t2))
                if s > best + 1e-9:
                    best, th = s, t2
    return th


def load_run(name):
    d = ABL_ROOT / name
    if not (d / "models_index.json").exists():
        return None
    idx = json.load(open(d / "models_index.json"))
    tags, kap = idx["tags"], idx["val_kappa"]
    if not tags:
        return None
    w = np.clip(np.array([kap[t] for t in tags]), 1e-3, None); w = w / w.sum()
    Pv = sum(wi * np.load(d / f"probs_{t}_val.npy") for wi, t in zip(w, tags))
    Pt = sum(wi * np.load(d / f"probs_{t}_test.npy") for wi, t in zip(w, tags))
    singles = []
    for t in tags:
        pt = np.load(d / f"probs_{t}_test.npy").argmax(1)
        singles.append((pt, t))
    return {"tags": tags, "Pv": Pv, "Pt": Pt, "singles": singles, "yv": np.load(d / "val_labels.npy")}


def report_run(name, R, yt):
    yv = R["yv"]
    Lv, Lt = np.log(R["Pv"] + 1e-9), np.log(R["Pt"] + 1e-9)
    decoders = {}
    decoders["raw"] = Lt.argmax(1)
    b_full = tune_bias(Lv, yv)
    decoders["bias_full"] = (Lt + b_full).argmax(1)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B_BOOT):
        i = rng.integers(0, len(yv), len(yv))
        bs.append(tune_bias(Lv[i], yv[i], passes=2))
    bs = np.array(bs)
    b_bag = bs.mean(0)
    decoders["bias_bagged"] = (Lt + b_bag).argmax(1)
    th = tune_thresholds(R["Pv"], yv)
    decoders["thresholds"] = np.digitize((R["Pt"] * np.arange(NC)).sum(1), th)

    # paired bootstrap on TEST for the accuracy difference against raw
    n = len(yt); idx = rng.integers(0, n, (B_CI, n))
    corr = {k: (p == yt).astype(float) for k, p in decoders.items()}
    raw_acc_b = corr["raw"][idx].mean(1)
    out = {"single_models": {}, "decoders": {}, "bias_full": b_full.round(3).tolist(),
           "bias_bagged": b_bag.round(3).tolist(), "bias_bagged_sd": bs.std(0).round(3).tolist(),
           "thresholds": th.round(3).tolist()}
    for p, t in R["singles"]:
        out["single_models"][t] = {"acc": float((p == yt).mean()), "kappa": float(kappa_q(yt, p))}
    print(f"\n=== {name} ({len(R['tags'])} models: {', '.join(R['tags'])}) ===")
    print(f"single models acc: " + ", ".join(f"{t} {v['acc']*100:.2f}%" for t, v in out["single_models"].items()))
    print(f"{'decoder':14s}{'acc %':>8s}{'macroF1':>9s}{'kappa':>8s}{'acc diff vs raw [95% CI]':>30s}")
    for k, p in decoders.items():
        acc = (p == yt).mean(); mf = macro_f1(yt, p); kp = kappa_q(yt, p)
        d = corr[k][idx].mean(1) - raw_acc_b
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["decoders"][k] = {"acc": float(acc), "macro_f1": float(mf), "kappa": float(kp),
                              "acc_diff_vs_raw": float(acc - (corr["raw"]).mean()), "ci95": [float(lo), float(hi)]}
        print(f"{k:14s}{acc*100:8.2f}{mf:9.3f}{kp:8.3f}{(acc - corr['raw'].mean())*100:+10.2f} [{lo*100:+.2f}, {hi*100:+.2f}]")
    print(f"bias_full   b = {b_full.round(2).tolist()}")
    print(f"bias_bagged b = {b_bag.round(2).tolist()}  (bootstrap SD {bs.std(0).round(2).tolist()})")
    return out


if __name__ == "__main__":
    base = find_base()
    yt = test_labels_in_order(base)
    summary = {}
    for name in RUNS:
        R = load_run(name)
        if R is None:
            print(f"[skip] {name}: no finished models in {ABL_ROOT / name}")
            continue
        if len(R["Pt"]) != len(yt):
            raise SystemExit(f"{name}: {len(R['Pt'])} test predictions but {len(yt)} test labels rebuilt from folders")
        summary[name] = report_run(name, R, yt)
    json.dump(summary, open(ABL_ROOT / "analysis_summary.json", "w"), indent=2)
    print("\nsaved:", ABL_ROOT / "analysis_summary.json")
    if "baseline" in summary and len(summary) > 1:
        print("\nSUMMARY vs baseline (raw ensemble accuracy; the 95% CIs are in the tables above)")
        bl = summary["baseline"]["decoders"]["raw"]["acc"]
        for k, v in summary.items():
            if k != "baseline":
                r = v["decoders"]["raw"]
                print(f"  {k:18s} raw ens acc {r['acc']*100:6.2f}%  (baseline {bl*100:6.2f}%)  "
                      f"single-model mean {np.mean([s['acc'] for s in v['single_models'].values()])*100:6.2f}%")
