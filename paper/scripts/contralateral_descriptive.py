"""Descriptive (exploratory, test-set only) check of how informative the contralateral knee is.
Uses saved preds_test.csv of the ConvNeXt-S 448px 3-seed ensemble. Not a model, not tuned, not a headline."""
import csv, collections, sys
import numpy as np
p = "results/kaggle_runs/convnext_s_448_3seed/preds_test.csv"
rows = list(csv.DictReader(open(p)))
by = collections.defaultdict(dict)
for r in rows:
    f = r["file"]; pid, side = f[:-5], f[-5]
    by[pid][side] = r
pairs = [(v["L"], v["R"]) for v in by.values() if "L" in v and "R" in v]
n_img = len(rows); n_pair_img = 2 * len(pairs)
print(f"images {n_img}, participants {len(by)}, complete L/R pairs {len(pairs)} ({n_pair_img} images)")
tl = np.array([[int(a["true"]), int(b["true"])] for a, b in pairs])
pr = np.array([[int(a["pred_raw"]), int(b["pred_raw"])] for a, b in pairs])
same = (tl[:, 0] == tl[:, 1]).mean()
within1 = (abs(tl[:, 0] - tl[:, 1]) <= 1).mean()
print(f"P(true KL left == right) = {same:.4f}; within 1 grade = {within1:.4f}")
# oracle baseline: predict a knee's grade with the OTHER knee's TRUE grade (uses a label, so upper bound, not a usable model)
acc_oracle = same
print(f"oracle 'copy the other knee's true grade' accuracy = {acc_oracle:.4f}")
# model accuracy on the same images
acc_model = (pr == tl).mean()
print(f"model accuracy on paired images = {acc_model:.4f}")
# does the model do better when the other knee has same grade?
ok = (pr == tl)
for lab, mask in (("other knee same grade", tl[:, 0] == tl[:, 1]), ("other knee different grade", tl[:, 0] != tl[:, 1])):
    print(f"model acc | {lab}: {ok[mask].mean():.4f} (pairs {mask.sum()}, images {2*mask.sum()})")
# error correlation: how often both knees wrong
both_wrong = ((~ok[:, 0]) & (~ok[:, 1])).mean(); exp = (1 - ok[:, 0].mean()) * (1 - ok[:, 1].mean())
print(f"P(both knees wrong) = {both_wrong:.4f} vs independent expectation {exp:.4f}")
# oracle combo: if model predicts index knee wrong, would other knee's true grade fix it? (upper bound)
fix = 0; tot_wrong = 0
for k in (0, 1):
    w = ~ok[:, k]; tot_wrong += w.sum(); fix += (tl[w, 1 - k] == tl[w, k]).sum()
print(f"of {tot_wrong} wrong knee predictions, other knee's TRUE grade equals the index true grade in {fix} ({fix/tot_wrong:.3f})")
# weak realistic variant: other knee's PREDICTED grade (no label) as feature — agreement between model preds and truth
agree_pred = (pr[:, 0] == pr[:, 1]).mean()
print(f"P(pred left == pred right) = {agree_pred:.4f}")
