import json, re, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
text = ""
for c in nb["cells"]:
    if c["cell_type"] != "code": continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream": text += "".join(o["text"]) + "\n"
pat = re.compile(r"\[(d_s\d|OOF\d)\] ep\s+(\d+)/(\d+) \| train ([\d.]+) \| val_loss ([\d.]+) \| val_acc ([\d.]+) \| kappa\(EMA\) ([\d.\-]+) raw ([\d.\-]+) \| best ([\d.\-]+) \| lr ([\de.\-+]+) \|\s+([\d.]+)s")
hist = {}
for m in pat.finditer(text):
    tag, ep, n, tr, vl, va, ke, kr, kb, lr, sec = m.groups()
    h = hist.setdefault(tag, {"epoch": [], "train": [], "val_loss": [], "val_acc": [], "kappa_ema": [], "kappa_raw": [], "best": [], "sec": []})
    h["epoch"].append(int(ep)); h["train"].append(float(tr)); h["val_loss"].append(float(vl)); h["val_acc"].append(float(va))
    h["kappa_ema"].append(float(ke)); h["kappa_raw"].append(float(kr)); h["best"].append(float(kb)); h["sec"].append(float(sec))
ssl = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"\[d-SSL\] ep\s+(\d+)/15 \| loss ([\d.]+) \| rotation acc ([\d.]+)", text)]
done = re.findall(r"\[(\w+)\] done in ([\d.]+) min \| best val kappa \(EMA\) ([\d.]+)", text)
perm = re.findall(r"(d_s\d) \(ResNet\s*\) best val kappa ([\d.]+) \| test acc ([\d.]+) \| test kappa ([\d.]+)", text)
cl = re.search(r"CleanLab raw flags: (\d+)/(\d+) \(([\d.]+)%\) \| after per-class caps: (\d+) \(([\d.]+)%\)", text)
out = {"hist": hist, "ssl": ssl, "done": done, "per_model": perm, "cleanlab": cl.groups() if cl else None,
       "wall": re.findall(r"TOTAL WALL TIME: ([\d.]+) h", text)}
json.dump(out, open(sys.argv[2], "w"))
for k, v in hist.items(): print(k, len(v["epoch"]), "epochs; final train %.4f val_loss %.4f val_acc %.4f kappaEMA %.4f best %.4f" % (v["train"][-1], v["val_loss"][-1], v["val_acc"][-1], v["kappa_ema"][-1], v["best"][-1]))
print("ssl", len(ssl), ssl[0], ssl[-1]); print("done", done); print("per_model", perm); print("cleanlab", out["cleanlab"], "wall", out["wall"])
