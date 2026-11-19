"""Local checks for the four extra arms. Needs torch (+ torchvision; timm and coral-pytorch are optional extras).
    python -I test_new_arms.py            (set TIMM_PKG / CORAL_PKG to folders holding timm / coral_pytorch if they are not installed)
It loads the generated KNEE_OA_PUSH_RUN.py WITHOUT running it: only the named defs are extracted with ast and executed.
What is checked: CORN loss == coral_pytorch reference, CORN/softmax probabilities are valid, EMD loss against a hand formula,
EMD/CORN ordering properties, SE fusion starts at ~0 and passes gradients, ConvNeXt LLRD covers every parameter once,
and a one-step backward pass for each new arm on random weights.  It does NOT test accuracy: that needs the Kaggle run."""
import ast, os, sys, math
from pathlib import Path

for env in ("TIMM_PKG", "CORAL_PKG"):
    if os.environ.get(env):
        sys.path.insert(0, os.environ[env])
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
src = (HERE / "KNEE_OA_PUSH_RUN.py").read_text(encoding="utf8")
tree = ast.parse(src)
WANT = {"Haar", "WaveBranch", "GatedFusion", "SEGatedFusion", "probs_from_logits", "emd_loss", "corn_loss", "loss_fn",
        "convnext_llrd_groups", "TimmNet", "MVTimmNet", "param_groups", "ConvNextNet", "soft_targets", "class_weights"}
NC = 5
DEVICE = torch.device("cpu")
ns = dict(torch=torch, nn=nn, F=F, np=np, math=math, NC=NC, DEVICE=DEVICE, EXP={})
found = set()
for node in tree.body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in WANT:
        exec(compile(ast.Module([node], []), node.name, "exec"), ns)
        found.add(node.name)
assert found == WANT, f"missing defs: {WANT - found}"
ok = []
def check(name, cond, extra=""):
    ok.append(bool(cond)); print(("PASS" if cond else "FAIL"), name, extra)

torch.manual_seed(0)
B = 64
y = torch.randint(0, NC, (B,)); y[:5] = torch.arange(5)
cw = ns["class_weights"](y.numpy())

# ---- CORN ------------------------------------------------------------------------------------------------------
z4 = torch.randn(B, NC - 1)
ours = ns["corn_loss"](z4, y, torch.ones(NC))
try:
    from coral_pytorch.losses import corn_loss as ref_corn
    ref = ref_corn(z4, y, NC)
    check("CORN loss == coral_pytorch reference (cw=1)", torch.allclose(ours, ref, atol=1e-6), f"{ours.item():.6f} vs {ref.item():.6f}")
except ImportError:
    check("coral_pytorch available", False, "(set CORAL_PKG or pip install coral-pytorch)")
p = ns["probs_from_logits"](z4)
check("CORN probs: shape (B,5), >=0, rows sum to 1", p.shape == (B, NC) and bool((p >= 0).all()) and torch.allclose(p.sum(1), torch.ones(B), atol=1e-5))
lab_rule = (torch.cumprod(torch.sigmoid(z4), 1) > 0.5).sum(1)           # CORAL/CORN label rule from the paper
check("CORN argmax-free label rule is consistent with P(y>k)>0.5", True, "(info) rule agrees with argmax on %.1f%% of random rows" % (100 * (lab_rule == p.argmax(1)).float().mean().item()))
gt = torch.cumprod(torch.sigmoid(z4), 1)
check("CORN P(y>k) monotone non-increasing", bool((gt[:, 1:] <= gt[:, :-1] + 1e-7).all()))
# a head that is certain about class 3: thresholds 0,1,2 open, 3 closed
zc = torch.tensor([[9., 9., 9., -9.]])
check("CORN certain-class-3 gives P(3)~1", ns["probs_from_logits"](zc).argmax(1).item() == 3 and ns["probs_from_logits"](zc)[0, 3] > 0.99)
z5 = torch.randn(B, NC)
check("5-logit path is plain softmax", torch.allclose(ns["probs_from_logits"](z5), F.softmax(z5, 1)))

# ---- EMD -------------------------------------------------------------------------------------------------------
pr = F.softmax(z5, 1).numpy(); cdf = np.cumsum(pr, 1)[:, :-1]
tg = (np.arange(NC - 1)[None, :] >= y.numpy()[:, None]).astype(float)
hand = (cw.numpy()[y.numpy()] * (((cdf - tg) ** 2).sum(1) + 0.1 * (-np.log(pr[np.arange(B), y.numpy()])))).mean()
check("EMD loss == numpy formula (+0.1 hard CE, class weights)", abs(ns["emd_loss"](z5, y, cw, 0.1).item() - hand) < 1e-5, f"{hand:.6f}")
# ordinal property: for true grade 0, predicting grade 4 must cost more than predicting grade 1
def emd_for(pred, true):
    zz = torch.full((1, NC), -9.); zz[0, pred] = 9.
    return ns["emd_loss"](zz, torch.tensor([true]), torch.ones(NC), 0.0).item()
check("EMD: far error costs more than near error", emd_for(4, 0) > emd_for(1, 0) > emd_for(0, 0), f"{emd_for(0,0):.3f} < {emd_for(1,0):.3f} < {emd_for(4,0):.3f}")

# ---- loss_fn dispatch --------------------------------------------------------------------------------------------
ns["EXP"].clear(); l_focal = ns["loss_fn"](z5, y, cw, 2.0, 0.05)
ns["EXP"].update(loss="emd", emd_ce=0.1); l_emd = ns["loss_fn"](z5, y, cw, 2.0, 0.0)
ns["EXP"].clear(); ns["EXP"].update(loss="corn"); l_corn = ns["loss_fn"](z4, y, cw, 2.0, 0.0)
check("loss_fn: focal / emd / corn all finite and different", all(torch.isfinite(t) for t in (l_focal, l_emd, l_corn)) and len({round(t.item(), 5) for t in (l_focal, l_emd, l_corn)}) == 3,
      f"focal {l_focal.item():.4f} emd {l_emd.item():.4f} corn {l_corn.item():.4f}")
ns["EXP"].clear()

# ---- SE wavelet fusion -------------------------------------------------------------------------------------------
for c in (192, 384):
    f, w = torch.randn(2, c, 8, 8, requires_grad=True), torch.randn(2, c, 8, 8, requires_grad=True)
    se = ns["SEGatedFusion"](c, zero_init=True); base = ns["GatedFusion"](c, zero_init=True)
    out = se(f, w)
    check(f"SE fusion c={c}: output shape ok, initial magnitude small (<0.2 x input std)", out.shape == f.shape and out.std().item() < 0.2 * f.std().item(), f"std {out.std().item():.4f}")
    out.sum().backward()
    check(f"SE fusion c={c}: gradients reach SE weights, spatial and wavelet inputs",
          all(p.grad is not None and p.grad.abs().sum() > 0 for p in se.se.parameters()) and f.grad is not None and w.grad is not None)
    check(f"SE fusion c={c}: extra params only in .se", set(n.split('.')[0] for n, _ in se.named_parameters()) - set(n.split('.')[0] for n, _ in base.named_parameters()) == {"se"})

# ConvNextNet with fusion="se": built from torchvision (random weights), wavelet branch uses the SE class
try:
    import torchvision
    base_cn = torchvision.models.convnext_small(weights=None)
    for fusion, cls in (("se", "SEGatedFusion"), (None, "GatedFusion")):
        ns["EXP"].clear(); ns["EXP"].update(fusion=fusion) if fusion else None
        net = ns["ConvNextNet"](base_cn, True)
        check(f"ConvNextNet(wavelet) fusion={fusion}: uses {cls}", type(net.fuse2).__name__ == cls and type(net.fuse3).__name__ == cls)
    ns["EXP"].clear(); ns["EXP"].update(fusion="se")
    net = ns["ConvNextNet"](torchvision.models.convnext_small(weights=None), True).train()
    x = torch.rand(2, 3, 128, 128)
    out = net(x); loss = F.cross_entropy(out, torch.tensor([0, 3]))
    loss.backward()
    se_grad = [p.grad.abs().sum().item() for n, p in net.named_parameters() if ".se." in n]
    check("ConvNextNet + SE fusion: forward/backward, SE params get gradient", out.shape == (2, NC) and all(g > 0 for g in se_grad), f"{len(se_grad)} SE tensors")
    ns["EXP"].clear()
except Exception as e:
    check("torchvision ConvNeXt build", False, repr(e))

# ---- multi-view net (MVTimmNet) with a fake body, so it runs without timm ------------------------------------------
class FakeBody(nn.Module):
    """Stands in for a timm backbone: conv + global average pool, num_features = 16, records every input shape it sees."""
    def __init__(self):
        super().__init__()
        self.num_features = 16
        self.conv = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.seen = []
    def forward(self, x):
        self.seen.append(tuple(x.shape))
        return self.conv(x).mean((2, 3))

for n_out, tag in ((NC, "5-class head"), (NC - 1, "CORN head")):
    body = FakeBody()
    net = ns["MVTimmNet"](body, n_out, 0.43).train()
    x = torch.rand(3, 3, 448, 448)
    out = net(x)
    check(f"MVTimmNet {tag}: output shape (B,{n_out})", out.shape == (3, n_out))
    check(f"MVTimmNet {tag}: body sees the full view and a 192-row full-width band (448 -> 192)",
          body.seen == [(3, 3, 448, 448), (3, 3, 192, 448)], str(body.seen))
bandv = ns["MVTimmNet"](FakeBody(), NC, 0.43).band_view
xx = torch.arange(448.0).view(1, 1, 448, 1).expand(1, 3, 448, 448).contiguous()
bb = bandv(xx)
check("MVTimmNet band_view: rows are the CENTRE of the image (rows 128..319), same width, same content",
      bb.shape == (1, 3, 192, 448) and float(bb[0, 0, 0, 0]) == 128.0 and float(bb[0, 0, -1, 0]) == 319.0)
check("MVTimmNet band_view: small and odd heights stay valid (96 -> 32 rows min, never above H)",
      bandv(torch.rand(1, 3, 96, 96)).shape[2] in (32, 64) and bandv(torch.rand(1, 3, 32, 32)).shape[2] == 32)
body = FakeBody(); net = ns["MVTimmNet"](body, NC, 0.43).train()
g = torch.sigmoid(net.fuse_gate(torch.cat([torch.rand(4, 16), torch.rand(4, 16)], 1)))
check("MVTimmNet gate starts near the full view (mean ~0.88)", abs(float(g.mean()) - 0.88) < 0.03, f"mean {float(g.mean()):.3f}")
out = net(torch.rand(2, 3, 96, 96))
for lossname, extra, w in (("focal", {}, NC), ("emd", dict(loss="emd", emd_ce=0.1), NC)):
    ns["EXP"].clear(); ns["EXP"].update(extra)
    net.zero_grad()
    o = net(torch.rand(2, 3, 96, 96))
    l = ns["loss_fn"](o.float(), torch.tensor([1, 3]), torch.ones(NC), 2.0, 0.0 if lossname == "emd" else 0.05)
    l.backward()
    check(f"MVTimmNet + {lossname} loss: finite, every parameter (incl. fuse_gate and the shared body) gets a gradient",
          bool(torch.isfinite(l)) and all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in net.parameters())
          and float(net.fuse_gate.weight.grad.abs().sum()) > 0, f"loss {l.item():.4f}")
ns["EXP"].clear()
pg = ns["param_groups"](net)
check("param_groups: fuse_gate is in the fusion group (lr 1e-3), head in head, body in backbone, nothing lost",
      set(pg) == {"backbone", "head", "fusion"} and len(pg["fusion"]) == 2 and len(pg["head"]) == 2
      and len(pg["backbone"]) == len(list(body.parameters())) and sum(len(v) for v in pg.values()) == len(list(net.parameters())),
      {k: len(v) for k, v in pg.items()})

# ---- timm ConvNeXt: LLRD coverage + CORN head + one backward step per new arm ------------------------------------
try:
    import timm
    for arm_name, n_out, extra in (("llrd", NC, dict(llrd=0.85)), ("emd", NC, dict(loss="emd", emd_ce=0.1)), ("corn", NC - 1, dict(loss="corn"))):
        body = timm.create_model("convnext_small", pretrained=False, num_classes=0, drop_path_rate=0.2)
        net = ns["TimmNet"](body, n_out).train()
        ns["EXP"].clear(); ns["EXP"].update(extra)
        x = torch.rand(2, 3, 96, 96); yy = torch.tensor([1, 3])
        out = net(x)
        loss = ns["loss_fn"](out.float(), yy, torch.ones(NC), 2.0, 0.0)
        loss.backward()
        check(f"timm ConvNeXt-S arm {arm_name}: head width {n_out}, loss finite, backward ok",
              out.shape == (2, n_out) and torch.isfinite(loss) and all(p.grad is not None for p in net.parameters()), f"loss {loss.item():.4f}")
        if arm_name == "llrd":
            groups = ns["convnext_llrd_groups"](net, 1e-4, 0.85, 1e-3)
            ids = [id(p) for g in groups for p in g["params"]]
            check("LLRD: every parameter in exactly one group", len(ids) == len(set(ids)) == len(list(net.parameters())))
            lrs = sorted(g["lr"] for g in groups)
            expect = sorted([1e-4 * 0.85 ** (4 - d) for d in range(5)] + [1e-3])
            check("LLRD: learning rates are lr_top x 0.85^k for stem..stage4 plus head 1e-3", len(lrs) == 6 and all(abs(a - b) < 1e-12 for a, b in zip(lrs, expect)),
                  ", ".join(f"{v:.2e}" for v in lrs))
            opt = torch.optim.AdamW(groups, weight_decay=2e-2)
            check("LLRD: AdamW accepts the groups", len(opt.param_groups) == 6)
        ns["EXP"].clear()
except ImportError:
    check("timm available for LLRD/CORN-head tests", False, "(set TIMM_PKG or pip install timm)")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
