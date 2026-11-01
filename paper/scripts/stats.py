import json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support, recall_score
R = r"C:\Users\Som Praneeth\Desktop\dl final complete project\resnet_only_kaggle"
d = pd.read_csv(R + r"\predictions_all_test.csv")
res = json.load(open(R + r"\results.json"))
y = d.true_grade.values
out = {}
rng = np.random.default_rng(0)
def metr(y, p):
    return dict(acc=accuracy_score(y, p), kappa=cohen_kappa_score(y, p, weights="quadratic"), f1m=f1_score(y, p, average="macro"),
                bal=recall_score(y, p, average="macro"), mae=float(np.abs(y - p).mean()), within1=float((np.abs(y - p) <= 1).mean()))
for set_name, mask in [("all", np.ones(len(d), bool)), ("official", (d.split == "test").values)]:
    for kind, col in [("final", "pred_final"), ("raw", "pred_raw")]:
        yy, pp = y[mask], d[col].values[mask]
        m = metr(yy, pp)
        # consistency with results.json
        rj = res["all_test_4008" if set_name == "all" else "official_test"]["tuned" if kind == "final" else "raw"]
        assert abs(m["acc"] - rj["acc"]) < 1e-9 and abs(m["kappa"] - rj["kappa"]) < 1e-9 and abs(m["f1m"] - rj["f1m"]) < 1e-9, (set_name, kind)
        n = len(yy); B = 2000
        bs = {k: [] for k in ("acc", "kappa", "f1m", "bal", "mae")}
        for _ in range(B):
            idx = rng.integers(0, n, n)
            mm = metr(yy[idx], pp[idx])
            for k in bs: bs[k].append(mm[k])
        m["ci"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
        pr, rc, f1, sup = precision_recall_fscore_support(yy, pp, labels=list(range(5)), zero_division=0)
        m["prec"], m["rec"], m["f1"], m["support"] = pr.tolist(), rc.tolist(), f1.tolist(), sup.tolist()
        m["cm"] = confusion_matrix(yy, pp, labels=list(range(5))).tolist()
        dist = np.abs(yy - pp); m["abs_err_counts"] = {int(k): int((dist == k).sum()) for k in range(5)}
        out[f"{set_name}_{kind}"] = m
json.dump(out, open(r"%s\data\stats.json" % __import__("sys").argv[1], "w"), indent=1)
for k, m in out.items():
    print(k, "acc %.4f [%.4f,%.4f] kappa %.4f [%.4f,%.4f] f1m %.4f [%.4f,%.4f] bal %.4f mae %.4f within1 %.4f" % (
        m["acc"], *m["ci"]["acc"], m["kappa"], *m["ci"]["kappa"], m["f1m"], *m["ci"]["f1m"], m["bal"], m["mae"], m["within1"]))
    print("   prec", np.round(m["prec"], 3).tolist(), "rec", np.round(m["rec"], 3).tolist(), "f1", np.round(m["f1"], 3).tolist(), "support", m["support"], "abs_err", m["abs_err_counts"])
