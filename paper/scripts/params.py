import json, torch, torch.nn as nn, torch.nn.functional as F
nb = json.load(open(r"C:\Users\Som Praneeth\Desktop\dl final complete project\notebook17984d0d74.ipynb", encoding="utf-8"))
code = [ "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][0]
s = code.index("def make_head"); e = code.index("MODELS = ")
g = {"nn": nn, "F": F, "torch": torch, "NC": 5}
exec(code[s:e], g)
for name in ["MixedKernelNet", "ResNet", "DenseNet"]:
    print(name, sum(p.numel() for p in g[name]().parameters()))
r = g["ResNet"]()
for part in ["entry", "stage1", "stage2", "stage3", "stage4", "classifier"]:
    print(part, sum(p.numel() for p in getattr(r, part).parameters()))
print("ResBlock64", sum(p.numel() for p in g["ResBlock"](64).parameters()), "ResBlock256", sum(p.numel() for p in g["ResBlock"](256).parameters()))
x = torch.zeros(1, 3, 224, 224); h = r.entry(x); print("entry", tuple(h.shape))
for i in range(1, 5):
    h = getattr(r, f"stage{i}")(h); print("stage", i, tuple(h.shape))
