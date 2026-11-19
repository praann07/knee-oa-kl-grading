# %% [markdown]
# # E0 - Label-noise ceiling analysis (validation only, no GPU)
#
# Question: how much of the remaining error of our clean models (about 73% accuracy) could be label noise
# (readers disagreeing on neighbouring Kellgren-Lawrence grades) rather than model weakness?
#
# What this notebook does
# 1. Loads the saved VALIDATION probabilities (`val`, `yval`) of every finished arm from `probs.npz`.
#    The `test` / `ytest` arrays are never read. Nothing here is tuned on test.
# 2. Describes the error structure (off-by-one share, 0|1 and 1|2 boundary share).
# 3. Computes an UPPER BOUND on the label-noise rate with the confident-joint method of confident learning
#    (Northcutt et al. 2021), plain numpy, bootstrap 95% interval. It also counts the models' own mistakes, so it is
#    close to the error rate by construction and CANNOT show that a higher accuracy is out of reach.
# 4. Checks the estimator by injecting known adjacent-grade noise.
# 5. Looks at model confidence versus error, and at samples where every model agrees on a grade different from the label.
# 6. Writes a blinded 300-image re-read sample (half flagged, half random) so a radiologist can MEASURE agreement.
#
# Honest limits (also printed at the end)
# - The estimate comes from the models' own probabilities. A model error is not proof of a label error.
# - The models used the validation split for early stopping, so their validation probabilities are slightly optimistic;
#   that biases the noise estimate downwards.
# - Confident learning assumes noise depends only on the true class. Reader noise is concentrated on neighbouring grades.
#   Step 4 shows how the estimator reacts to such noise.
# - 964 validation images, about two per participant, so the bootstrap interval is slightly too narrow.
# - Only a radiologist re-read (step 6) gives a measured ceiling.

# %%
import json
import os
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

K = 5
SEED = 0
N_BOOT = 2000
SYN_RATES = [0.0, 0.05, 0.10, 0.15, 0.20]
N_SYN_DRAWS = 20
N_REREAD = 300
EXCLUDE_ARMS = {"dinov2_attn_280_3seed"}          # same exclusion as select_on_val.py in ROADMAP.md
VAL_FILE_LIST = None                               # optional: text file, one val file name per line, in val order
ROOT_ENV = os.environ.get("E0_ROOT")
SEARCH_ROOTS = ([ROOT_ENV] if ROOT_ENV else []) + [
    "results/kaggle_runs", "../results/kaggle_runs", "/kaggle/input", "/kaggle/working"]
OUT_DIR = Path("/kaggle/working/label_noise_E0") if Path("/kaggle/working").exists() else Path("results/label_noise_E0")
OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
print("output folder:", OUT_DIR.resolve())

# %%
# ---- load validation probabilities only -------------------------------------------------------------------
found = {}
for r in SEARCH_ROOTS:
    r = Path(r)
    if not r.exists():
        continue
    for f in sorted(r.rglob("probs.npz")):
        if f.parent.name in EXCLUDE_ARMS:
            continue
        found.setdefault(f.parent.name, f)
if not found:
    raise SystemExit("no probs.npz found; set E0_ROOT to the folder that holds the arm folders")

arm_P, member_P, yval = {}, [], None
for arm, f in sorted(found.items()):
    z = np.load(f, allow_pickle=False)
    v = np.asarray(z["val"], dtype=np.float64)           # (seeds, N, 5); z["test"] is never touched
    y = np.asarray(z["yval"], dtype=int)
    w = np.asarray(z["weights"], dtype=np.float64)
    w = w / w.sum()
    v = np.clip(v, 1e-9, None)
    v = v / v.sum(-1, keepdims=True)
    if yval is None:
        yval = y
    elif not np.array_equal(yval, y):
        print("SKIP (validation labels differ, different split):", arm)
        continue
    arm_P[arm] = np.tensordot(w, v, axes=1)
    member_P.extend(list(v))
    print(f"loaded {arm}: {v.shape[0]} seeds, {len(y)} validation images  <- {f}")
if len(arm_P) < 1:
    raise SystemExit("no usable arm")

y = yval
N = len(y)
P = np.mean(list(arm_P.values()), axis=0)                # equal-weight ensemble of arms (validation only)
M = np.stack(member_P)                                    # (members, N, 5) every seed of every arm
pred = P.argmax(1)
print("arms used:", sorted(arm_P), "| members:", len(M), "| N =", N)

# %%
# ---- 1. basic validation numbers and error structure ------------------------------------------------------
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score


def acc_of(Pm, yy):
    return float((Pm.argmax(1) == yy).mean())


def qwk_of(yy, pp):
    return float(cohen_kappa_score(yy, pp, weights="quadratic"))


cm = confusion_matrix(y, pred, labels=list(range(K)))
err = pred != y
n_err = int(err.sum())
off1 = int((np.abs(pred - y) == 1).sum())
b01 = int(((y == 0) & (pred == 1)).sum() + ((y == 1) & (pred == 0)).sum())
b12 = int(((y == 1) & (pred == 2)).sum() + ((y == 2) & (pred == 1)).sum())
basic = dict(n=N, acc=acc_of(P, y), qwk=qwk_of(y, pred), n_err=n_err,
             off_by_one=off1, off_by_one_share=off1 / max(n_err, 1),
             boundary_0_1=b01, boundary_1_2=b12, boundary_share=(b01 + b12) / max(n_err, 1),
             per_arm_acc={a: acc_of(p, y) for a, p in arm_P.items()},
             label_counts=np.bincount(y, minlength=K).tolist())
print("validation ensemble accuracy %.4f  QWK %.4f  errors %d" % (basic["acc"], basic["qwk"], n_err))
print("errors that are off by exactly one grade: %d (%.1f%%)" % (off1, 100 * basic["off_by_one_share"]))
print("errors on the 0|1 and 1|2 boundaries: %d + %d (%.1f%%)" % (b01, b12, 100 * basic["boundary_share"]))
print("per-arm validation accuracy:", {a: round(v, 4) for a, v in basic["per_arm_acc"].items()})
print("confusion (rows = label, cols = prediction):\n", cm)

# %%
# ---- 2. confident-joint estimate of the label-noise rate ---------------------------------------------------
def cl_estimate(Pm, yy):
    """Confident joint (Northcutt et al. 2021). Returns thresholds, counts C, calibrated joint Q, noise rate nu."""
    t = np.array([Pm[yy == j, j].mean() if (yy == j).any() else 1.0 for j in range(K)])
    mask = Pm >= t[None, :]
    valid = mask.any(1)
    jstar = np.where(mask, Pm, -np.inf).argmax(1)
    C = np.zeros((K, K))
    np.add.at(C, (yy[valid], jstar[valid]), 1)
    rs = C.sum(1, keepdims=True)
    cnt = np.bincount(yy, minlength=K)[:, None].astype(float)
    Cc = np.divide(C, rs, out=np.zeros_like(C), where=rs > 0) * cnt
    Q = Cc / Cc.sum()
    return dict(t=t, C=C, Q=Q, nu=float(1.0 - np.trace(Q)), valid=valid, jstar=jstar)


cl = cl_estimate(P, y)
issue = cl["valid"] & (cl["jstar"] != y)                  # confident-learning label-issue candidates
adj_pairs = {f"{a}|{a + 1}": float(cl["Q"][a, a + 1] + cl["Q"][a + 1, a]) for a in range(K - 1)}

boots = []
for _ in range(N_BOOT):
    idx = rng.integers(0, N, N)
    r = cl_estimate(P[idx], y[idx])
    boots.append((float((P[idx].argmax(1) == y[idx]).mean()), r["nu"]))
boots = np.array(boots)
nu_lo, nu_hi = np.percentile(boots[:, 1], [2.5, 97.5])
ceil_lb = 1.0 - cl["nu"]                                  # LOWER bound on the agreement ceiling (nu is an upper bound)
ceil_lb_lo, ceil_lb_hi = 1.0 - nu_hi, 1.0 - nu_lo
err_rate = float((pred != y).mean())

per_arm_nu = {a: cl_estimate(p, y)["nu"] for a, p in arm_P.items()}
est = dict(nu_upper_bound=cl["nu"], nu_ci=[float(nu_lo), float(nu_hi)],
           ceiling_lower_bound=ceil_lb, ceiling_lower_bound_ci=[float(ceil_lb_lo), float(ceil_lb_hi)],
           val_acc=basic["acc"], val_error_rate=err_rate, nu_over_error_rate=float(cl["nu"] / max(err_rate, 1e-9)),
           n_flagged=int(issue.sum()), flagged_share=float(issue.mean()),
           adjacent_pair_mass=adj_pairs, thresholds=cl["t"].tolist(), per_arm_nu=per_arm_nu,
           Q=cl["Q"].tolist(), C=cl["C"].tolist())
print("confident-joint noise estimate nu = %.3f (95%% CI %.3f-%.3f)  <- UPPER bound on label noise" % (cl["nu"], nu_lo, nu_hi))
print("validation error rate = %.3f, so nu / error rate = %.2f" % (err_rate, est["nu_over_error_rate"]))
print("  (a ratio near 1 means the estimate mostly restates the model's own mistakes; it is NOT evidence that")
print("   the labels cap accuracy near the current level)")
print("lower bound on the agreement ceiling 1-nu = %.3f (95%% CI %.3f-%.3f)" % (ceil_lb, ceil_lb_lo, ceil_lb_hi))
print("flagged label-issue candidates: %d of %d (%.1f%%)" % (est["n_flagged"], N, 100 * est["flagged_share"]))
print("estimated noise mass on neighbouring-grade pairs:", {k: round(v, 3) for k, v in adj_pairs.items()})
print("noise estimate per arm:", {a: round(v, 3) for a, v in per_arm_nu.items()})

# %%
# ---- 3. estimator check: inject known adjacent-grade noise into the validation labels ----------------------
def inject_adjacent(yy, rate, g):
    y2 = yy.copy()
    flip = g.random(len(yy)) < rate
    step = g.choice([-1, 1], size=len(yy))
    y2[flip] = yy[flip] + step[flip]
    y2[y2 < 0] = 1
    y2[y2 > K - 1] = K - 2
    return y2


syn = []
for r_inj in SYN_RATES:
    real, got = [], []
    for _ in range(N_SYN_DRAWS):
        y2 = inject_adjacent(y, r_inj, rng)
        real.append(float((y2 != y).mean()))
        got.append(cl_estimate(P, y2)["nu"])
    syn.append(dict(injected=r_inj, realised=float(np.mean(real)), estimated=float(np.mean(got)),
                    estimated_sd=float(np.std(got))))
base = syn[0]["estimated"]
for s in syn:
    s["estimated_minus_baseline"] = s["estimated"] - base
    print("injected %.2f (realised %.3f) -> estimated nu %.3f +- %.3f (minus baseline %+.3f)"
          % (s["injected"], s["realised"], s["estimated"], s["estimated_sd"], s["estimated_minus_baseline"]))
print("If 'minus baseline' tracks the realised rate, the estimator is sensitive to this kind of noise;")
print("if it is far below, the real noise level is probably larger than the estimate above.")

# %%
# ---- 4. confidence versus error, and consensus disagreement ------------------------------------------------
conf = P.max(1)
auroc = float(roc_auc_score(err, -conf)) if 0 < n_err < N else float("nan")
order = np.argsort(-conf)
quart = np.array_split(order, 4)
quart_rows = [dict(quartile=i + 1, conf_min=float(conf[q].min()), conf_max=float(conf[q].max()),
                   acc=float((~err[q]).mean()), off_by_one_share_of_errors=float(
                       (np.abs(pred[q] - y[q]) == 1).sum() / max(err[q].sum(), 1))) for i, q in enumerate(quart)]
bins = np.linspace(0, 1, 11)
ece = 0.0
for lo_b, hi_b in zip(bins[:-1], bins[1:]):
    m = (conf > lo_b) & (conf <= hi_b)
    if m.any():
        ece += m.mean() * abs((~err[m]).mean() - conf[m].mean())

am = M.argmax(2)                                          # (members, N)
all_agree = (am == am[0]).all(0)
consensus = all_agree & (am[0] != y)                      # every seed of every arm agrees on a grade != label
cons_pairs = {}
for i in np.where(consensus)[0]:
    k = f"{y[i]}->{am[0, i]}"
    cons_pairs[k] = cons_pairs.get(k, 0) + 1
conf_part = dict(auroc_conf_vs_error=auroc, ece=float(ece), quartiles=quart_rows,
                 n_members=int(len(M)), n_consensus_disagree=int(consensus.sum()),
                 consensus_share_of_errors=float(consensus.sum() / max(n_err, 1)),
                 consensus_off_by_one_share=float(
                     np.mean(np.abs(am[0, consensus] - y[consensus]) == 1)) if consensus.any() else None,
                 consensus_pairs=dict(sorted(cons_pairs.items(), key=lambda kv: -kv[1])))
print("AUROC of model confidence for spotting errors: %.3f | ECE %.3f" % (auroc, ece))
for q in quart_rows:
    print("confidence quartile %d  (%.2f-%.2f): accuracy %.3f" % (q["quartile"], q["conf_min"], q["conf_max"], q["acc"]))
print("samples where all %d members agree on a grade different from the label: %d (%.1f%% of errors)"
      % (len(M), consensus.sum(), 100 * conf_part["consensus_share_of_errors"]))
print("most common label->prediction pairs among them:", dict(list(conf_part["consensus_pairs"].items())[:6]))

# %%
# ---- 5. figures --------------------------------------------------------------------------------------------
def heat(ax, A, title, fmt, xl, yl):
    im = ax.imshow(A, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    for i in range(K):
        for j in range(K):
            ax.text(j, i, fmt % A[i, j], ha="center", va="center", fontsize=8,
                    color="white" if A[i, j] > 0.6 * A.max() else "black")
    return im


fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
heat(ax[0], cm.astype(float), "Validation confusion (counts)", "%d", "predicted grade", "label")
heat(ax[1], cl["Q"] * 100, "Confident joint Q (% of images)", "%.1f", "estimated true grade", "given label")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_confusion_and_joint.png", dpi=150)
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar([f"Q{q['quartile']}" for q in quart_rows], [q["acc"] for q in quart_rows], color="#4477aa")
ax[0].set_ylim(0, 1)
ax[0].set_title("Accuracy by confidence quartile (Q1 = most confident)")
ax[0].set_ylabel("accuracy")
ax[1].plot([s["realised"] for s in syn], [s["estimated"] for s in syn], "o-", label="estimated nu")
ax[1].plot([s["realised"] for s in syn], [base + s["realised"] for s in syn], "--", color="gray",
           label="baseline + injected")
ax[1].set_xlabel("injected adjacent-grade noise rate")
ax[1].set_ylabel("estimated noise rate")
ax[1].set_title("Estimator check")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_confidence_and_estimator_check.png", dpi=150)
plt.show()

# %%
# ---- 6. suspect list and blinded radiologist re-read sample ------------------------------------------------
import csv

file_names = None
if VAL_FILE_LIST and Path(VAL_FILE_LIST).exists():
    file_names = [ln.strip() for ln in Path(VAL_FILE_LIST).read_text().splitlines()]
    if len(file_names) != N:
        print("VAL_FILE_LIST has %d lines, expected %d; ignored" % (len(file_names), N))
        file_names = None

flag = issue | consensus
idx_all = np.arange(N)
rows = []
for i in idx_all[flag]:
    rows.append(dict(val_index=int(i), file=(file_names[i] if file_names else ""), label=int(y[i]),
                     ensemble_pred=int(pred[i]), p_label=float(P[i, y[i]]), p_pred=float(P[i, pred[i]]),
                     margin=float(P[i, pred[i]] - P[i, y[i]]), members_agreeing_with_pred=int((am[:, i] == pred[i]).sum()),
                     cl_issue=bool(issue[i]), consensus=bool(consensus[i])))
rows.sort(key=lambda r: -r["margin"])
with open(OUT_DIR / "suspects_val.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["val_index"])
    w.writeheader()
    w.writerows(rows)

n_flag_take = min(len(rows), N_REREAD // 2)
flagged_pick = [r["val_index"] for r in rows[:n_flag_take]]
pool = np.setdiff1d(idx_all, np.array([r["val_index"] for r in rows], dtype=int))
n_ctrl = min(len(pool), N_REREAD - n_flag_take)
ctrl_pick = rng.choice(pool, size=n_ctrl, replace=False).tolist()
sample = [(i, "flagged") for i in flagged_pick] + [(int(i), "control") for i in ctrl_pick]
perm = rng.permutation(len(sample))
with open(OUT_DIR / "reread_blind.csv", "w", newline="") as fb, open(OUT_DIR / "reread_key.csv", "w", newline="") as fk:
    wb, wk = csv.writer(fb), csv.writer(fk)
    wb.writerow(["id", "val_index", "file", "reader_kl_grade"])
    wk.writerow(["id", "val_index", "file", "group", "original_label", "ensemble_pred"])
    for new_id, p in enumerate(perm, start=1):
        i, grp = sample[p]
        nm = file_names[i] if file_names else ""
        wb.writerow([new_id, i, nm, ""])
        wk.writerow([new_id, i, nm, grp, int(y[i]), int(pred[i])])
print("suspects:", len(rows), "| re-read sample:", len(sample), "(%d flagged + %d control)" % (len(flagged_pick), len(ctrl_pick)))
print("give the reader reread_blind.csv only; keep reread_key.csv. After the re-read, compare the reader's grade with the")
print("original label separately for the flagged and the control group: a large gap supports label noise in the flagged group.")
if not file_names:
    print("NOTE: val_index is the position in the validation split of the training run. To get file names, save the val file")
    print("list from that run (one name per line, in val order) and set VAL_FILE_LIST at the top.")

# %%
# ---- 7. summary --------------------------------------------------------------------------------------------
caveats = [
    "The confident-joint rate counts the models' own mistakes as possible label noise, so it is an upper bound and sits close to the error rate; the implied ceiling is only a lower bound.",
    "Estimate comes from the models' own validation probabilities; a model error is not proof of a label error.",
    "Models used the validation split for early stopping, so these probabilities are slightly optimistic; the noise estimate is biased downwards.",
    "Confident learning assumes class-conditional noise; reader noise sits on neighbouring grades (see estimator check).",
    "964 images, about two per participant: bootstrap intervals are slightly too narrow.",
    "Only a radiologist re-read of the blinded sample gives a measured ceiling.",
]
summary = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), test_arrays_accessed=False,
               arms=sorted(arm_P), n_members=int(len(M)), basic=basic, estimate=est, estimator_check=syn,
               confidence=conf_part, caveats=caveats)
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

print("=" * 78)
print("E0 RESULT (validation only)")
print("  validation accuracy of the ensemble      : %.3f" % basic["acc"])
print("  validation error rate                    : %.3f" % err_rate)
print("  label-noise rate, UPPER bound            : %.3f  (95%% CI %.3f-%.3f)" % (cl["nu"], nu_lo, nu_hi))
print("  agreement ceiling, LOWER bound           : %.3f  (95%% CI %.3f-%.3f)" % (ceil_lb, ceil_lb_lo, ceil_lb_hi))
print("  VERDICT: none. nu / error rate = %.2f; the estimate cannot say whether 80%% is reachable." % est["nu_over_error_rate"])
print("  What it does give: where the models and labels disagree (suspect list) and a blinded re-read sample.")
for c in caveats:
    print("  caveat:", c)
print("files written to", OUT_DIR.resolve())
