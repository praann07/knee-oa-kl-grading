"""Validation-only ensemble selection, then ONE evaluation on the official test folder.

Usage
  python select_on_val.py --root results/kaggle_runs            # scans <root>/**/probs.npz
  python select_on_val.py --root <folder with unzipped results> --exclude dinov2_attn_280_3seed
  python select_on_val.py --selftest                            # synthetic data, no files written

What it does
  1. Loads probs.npz of every arm (keys: val, test, yval, ytest, seeds, weights) and averages the seeds of each arm
     with its stored weights.
  2. Prints each arm's VALIDATION accuracy / NLL / kappa. Test numbers of single arms are never printed.
  3. Greedy forward selection with replacement (Caruana et al. 2004) on validation NLL only. The metric is fixed in
     advance (--metric nll); do not change it after looking at test numbers.
  4. Evaluates exactly three pre-declared candidates on the test folder, once:
       A. the validation-selected ensemble (this is the headline),
       B. the single arm with the best validation score,
       C. the equal-weight ensemble of all arms.
  5. Writes final_selection.json. A second run refuses to start unless --force is given, so the test folder is not
     re-used for tuning. Re-running with other arms or another metric after seeing test numbers is test-set selection
     and must be reported as such.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np

NC = 5


def qwk(y, p):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def nll(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1.0))))


def metrics(P, y):
    from sklearn.metrics import f1_score, recall_score
    p = P.argmax(1)
    return dict(acc=float((p == y).mean()), qwk=qwk(y, p), macro_f1=float(f1_score(y, p, average="macro")),
                g1_recall=float(recall_score(y, p, labels=[1], average="macro", zero_division=0)))


def bootstrap_ci(P, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    p = P.argmax(1)
    N = len(y)
    accs = np.array([(p[i] == y[i]).mean() for i in (rng.integers(0, N, N) for _ in range(n))])
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def mcnemar_exact(P_a, P_b, y):
    """Exact two-sided McNemar test. Returns (p, a_only_right, b_only_right)."""
    ca, cb = P_a.argmax(1) == y, P_b.argmax(1) == y
    b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    k = min(b01, b10)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return float(p), b01, b10


def load_arms(root, exclude):
    arms = {}
    for f in sorted(Path(root).rglob("probs.npz")):
        name = f.parent.name
        if any(x in str(f) for x in exclude):
            continue
        d = np.load(f)          # plain numeric arrays only; no pickle
        w = np.asarray(d["weights"], dtype=float)
        w = w / w.sum()
        arms[name] = dict(val=np.tensordot(w, d["val"], 1), test=np.tensordot(w, d["test"], 1),
                          yval=d["yval"].astype(int), ytest=d["ytest"].astype(int), n_seeds=int(len(w)), path=str(f))
    return arms


def check_same_labels(arms):
    names = list(arms)
    for n in names[1:]:
        if not (np.array_equal(arms[n]["yval"], arms[names[0]]["yval"]) and np.array_equal(arms[n]["ytest"], arms[names[0]]["ytest"])):
            raise SystemExit(f"labels of {n} differ from {names[0]}: the arms were not trained/evaluated on the same split. Aborting.")


def greedy(arms, yval, metric, max_steps):
    def score(P):
        if metric == "nll":
            return nll(P, yval)
        if metric == "acc":
            return -float((P.argmax(1) == yval).mean())
        return -qwk(yval, P.argmax(1))
    chosen, cur, best = [], None, math.inf
    for _ in range(max_steps):
        cand = []
        for n, a in arms.items():
            Q = (a["val"] if cur is None else (cur * len(chosen) + a["val"]) / (len(chosen) + 1))
            cand.append((score(Q), n, Q))
        s, n, Q = min(cand, key=lambda t: (t[0], t[1]))
        if s >= best - 1e-9:
            break
        chosen.append(n); cur, best = Q, s
    return chosen, best


def run(arms, args, write=True):
    check_same_labels(arms)
    yval, ytest = next(iter(arms.values()))["yval"], next(iter(arms.values()))["ytest"]
    print(f"\n{len(arms)} arms, val n={len(yval)}, test n={len(ytest)}\n\nVALIDATION only (selection data):")
    vtab = {}
    for n, a in arms.items():
        m = metrics(a["val"], yval); m["nll"] = nll(a["val"], yval); vtab[n] = m
        print(f"  {n:<28} seeds={a['n_seeds']}  val acc {m['acc']*100:5.2f}  qwk {m['qwk']:.4f}  nll {m['nll']:.4f}")
    key = {"nll": lambda n: vtab[n]["nll"], "acc": lambda n: -vtab[n]["acc"], "qwk": lambda n: -vtab[n]["qwk"]}[args.metric]
    best_single = min(vtab, key=key)
    chosen, vscore = greedy(arms, yval, args.metric, args.max_steps)
    counts = {n: chosen.count(n) for n in dict.fromkeys(chosen)}
    print(f"\nbest single arm on validation ({args.metric}): {best_single}")
    print(f"greedy ensemble on validation ({args.metric} {vscore:.4f}): {counts}")

    P_sel = sum(arms[n]["test"] for n in chosen) / len(chosen)
    P_best = arms[best_single]["test"]
    P_eq = sum(a["test"] for a in arms.values()) / len(arms)
    out = dict(metric=args.metric, arms=list(arms), best_single_on_val=best_single, selected_counts=counts, validation=vtab, test={})
    print("\nTEST (official folder, evaluated once, three pre-declared candidates):")
    for label, P in (("A val-selected ensemble [headline]", P_sel), ("B best single arm on val", P_best), ("C equal-weight all arms", P_eq)):
        m = metrics(P, ytest); lo, hi = bootstrap_ci(P, ytest)
        p, a_only, b_only = mcnemar_exact(P, P_best, ytest) if label[0] != "B" else (float("nan"), 0, 0)
        out["test"][label[0]] = dict(name=label, **m, ci95=[lo, hi], mcnemar_p_vs_B=p, only_this_right=a_only, only_B_right=b_only)
        extra = "" if label[0] == "B" else f"   McNemar vs B p={p:.3f} ({a_only}/{b_only})"
        print(f"  {label:<36} acc {m['acc']*100:5.2f} (CI {lo*100:.1f}-{hi*100:.1f})  qwk {m['qwk']:.4f}  mF1 {m['macro_f1']:.4f}  G1 recall {m['g1_recall']:.3f}{extra}")
    if write:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf8")
        print(f"\nwrote {args.out}. The test folder has now been used for the headline; do not iterate on it.")
    return out


def selftest():
    rng = np.random.default_rng(0)
    N_val, N_test = 400, 600
    yval, ytest = rng.integers(0, NC, N_val), rng.integers(0, NC, N_test)
    def fake(strength, y, n):
        z = rng.normal(size=(3, n, NC)); z[:, np.arange(n), y] += strength
        e = np.exp(z); return e / e.sum(-1, keepdims=True)
    arms = {}
    for name, s in (("a", 1.2), ("b", 1.0), ("c", 0.6)):
        arms[name] = dict(val=fake(s, yval, N_val).mean(0), test=fake(s, ytest, N_test).mean(0), yval=yval, ytest=ytest, n_seeds=3, path="synthetic")
    args = argparse.Namespace(metric="nll", max_steps=12, out="unused")
    out = run(arms, args, write=False)
    assert out["best_single_on_val"] in arms and set(out["test"]) == {"A", "B", "C"}
    assert 0 <= out["test"]["A"]["acc"] <= 1 and out["test"]["A"]["ci95"][0] <= out["test"]["A"]["acc"] <= out["test"]["A"]["ci95"][1]
    p, _, _ = mcnemar_exact(arms["a"]["test"], arms["a"]["test"], ytest)
    assert p == 1.0
    print("\nSELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/kaggle_runs")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--metric", choices=["nll", "acc", "qwk"], default="nll")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--out", default="final_selection.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit(0)
    if Path(a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} exists: the test folder was already used for a headline. Re-running means selecting on test; use --force only to reproduce the same result.")
    arms = load_arms(a.root, a.exclude)
    if len(arms) < 2:
        raise SystemExit(f"found {len(arms)} probs.npz under {a.root}; need at least 2 arms")
    run(arms, a)
