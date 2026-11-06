"""Exact-once source patches for the four extra arms (convnext_s22k_llrd, _emd, _corn, convnext_s_wavelet_se).
Loaded by make_push_run.py:  apply(rep) is called with the generator's rep(old, new) helper, which asserts that
`old` occurs exactly once in the script being generated.  Nothing here touches KNEE_OA_FINAL_RUN.py itself."""


def apply(rep):
    # ---- 8. ordinal losses: EMD and CORN, plus one place that turns logits into 5-class probabilities ------------
    rep('''def loss_fn(logits, y, cw, gamma, ord_lambda):
    logp = F.log_softmax(logits, 1)
''', '''def probs_from_logits(z):
    """5 logits -> softmax.  4 CORN logits -> P(y=k) from the conditional heads: P(y>k) = prod_{j<=k} sigmoid(z_j),
    so the cumulative curve is monotone by construction and the 5 probabilities sum to exactly 1."""
    z = z.float()
    if z.size(1) == NC:
        return F.softmax(z, 1)
    gt = torch.cumsum(F.logsigmoid(z), 1).exp()                 # P(y>0), P(y>1), P(y>2), P(y>3)
    cc = torch.cat([torch.ones_like(gt[:, :1]), gt, torch.zeros_like(gt[:, :1])], 1)
    return (cc[:, :-1] - cc[:, 1:]).clamp_min(0)

def emd_loss(logits, y, cw, ce_weight):
    """Squared earth-mover distance between the predicted and the true cumulative distribution (Hou et al. 2016),
    plus a small hard cross-entropy so that the class probabilities stay calibrated."""
    p = F.softmax(logits.float(), 1)
    cdf_p = torch.cumsum(p, 1)[:, :-1]
    cdf_t = (torch.arange(NC - 1, device=logits.device).view(1, -1) >= y.view(-1, 1)).float()
    emd = ((cdf_p - cdf_t) ** 2).sum(1)
    ce = F.cross_entropy(logits.float(), y, reduction="none")
    return (cw[y] * (emd + ce_weight * ce)).mean()

def corn_loss(logits, y, cw):
    """CORN (Shi, Cao, Raschka 2023): head k answers 'is y > k?' using only the examples with y >= k.
    With cw == 1 this equals coral_pytorch.losses.corn_loss.  cw = the same inverse-frequency class weights as the other arms."""
    tot = logits.new_zeros(()).float(); den = logits.new_zeros(()).float()
    for k in range(NC - 1):
        m = y >= k
        if not bool(m.any()):
            continue
        z = logits[m, k].float(); t = (y[m] > k).float(); w = cw[y[m]]
        bce = -(F.logsigmoid(z) * t + (F.logsigmoid(z) - z) * (1 - t))
        tot = tot + (w * bce).sum(); den = den + w.sum()
    return tot / den.clamp_min(1e-8)

def loss_fn(logits, y, cw, gamma, ord_lambda):
    kind = EXP.get("loss", "focal")
    if kind == "emd":
        return emd_loss(logits, y, cw, EXP.get("emd_ce", 0.1))
    if kind == "corn":
        return corn_loss(logits, y, cw)
    logp = F.log_softmax(logits, 1)
''')

    # ---- 9. predict(): the only place logits become probabilities (val kappa, bias tuning, probs.npz all read it) ----
    rep('        p = F.softmax(lo.float(), 1) + F.softmax(lf.float(), 1)',
        '        p = probs_from_logits(lo) + probs_from_logits(lf)')

    # ---- 10. squeeze-and-excitation on the wavelet branch, before the gate -------------------------------------------
    rep('def load_imagenet_resnet50():', '''class SEGatedFusion(GatedFusion):
    """GatedFusion plus a channel gate (squeeze-and-excitation, Hu et al. 2018) on the wavelet branch v before the spatial gate.
    The channel weights see the pooled spatial AND wavelet features (cross-branch).  `out` keeps the zero-style init of
    GatedFusion (std 1e-3), so at step 0 the fused term is ~0 and the pretrained ConvNeXt path is untouched."""
    def __init__(self, c, zero_init=False):
        super().__init__(c, zero_init=zero_init)
        r = max(4, c // 8)
        self.se = nn.Sequential(nn.Linear(2 * c, r), nn.ReLU(inplace=True), nn.Linear(r, c), nn.Sigmoid())
    def forward(self, f, w):
        s, v = self.ws(f), self.ww(w)
        a = self.se(torch.cat([s.mean((2, 3)), v.mean((2, 3))], 1))
        v = v * a[:, :, None, None]
        g = torch.sigmoid(self.gate(torch.cat([s, v], 1)))
        return self.out(g * s + (1 - g) * v)

def load_imagenet_resnet50():''')
    rep('            self.wb = WaveBranch(192, 384); self.fuse2 = GatedFusion(192, zero_init=True); self.fuse3 = GatedFusion(384, zero_init=True)',
        '            Fuse = SEGatedFusion if EXP.get("fusion") == "se" else GatedFusion\n'
        '            self.wb = WaveBranch(192, 384); self.fuse2 = Fuse(192, zero_init=True); self.fuse3 = Fuse(384, zero_init=True)')

    # ---- 11. layer-wise learning-rate decay for the timm ConvNeXt (stem -> stage0..3) -------------------------------
    rep('def param_groups(model):\n', '''def convnext_llrd_groups(model, lr_top, decay, head_lr):
    """timm ConvNeXt: depth 0 = stem, 1..4 = stages 0..3 (stage 3 and the final norm get lr_top); each level below gets
    decay times the level above; the classification head gets head_lr.  Every parameter lands in exactly one group."""
    buckets = {}
    for n, p in model.named_parameters():
        if n.startswith("head."):
            key, lr = "head", head_lr
        else:
            if n.startswith("body.stem."):
                d = 0
            elif n.startswith("body.stages."):
                d = 1 + int(n.split(".")[2])
            else:
                d = 4
            key, lr = f"d{d}", lr_top * decay ** (4 - d)
        buckets.setdefault(key, {"params": [], "lr": lr})["params"].append(p)
    return list(buckets.values())

def param_groups(model):
''')
    rep('''        opt = torch.optim.AdamW(vit_param_groups(model, VIT_LR, VIT_LLRD))
    else:
''', '''        opt = torch.optim.AdamW(vit_param_groups(model, VIT_LR, VIT_LLRD))
    elif EXP.get("llrd"):
        assert EXP["arch"] == "timm", "LLRD groups are written for the timm ConvNeXt names"
        opt = torch.optim.AdamW(convnext_llrd_groups(model, lr_of["backbone"], EXP["llrd"], lr_of.get("head", 1e-3)), weight_decay=2e-2)
    else:
''')
