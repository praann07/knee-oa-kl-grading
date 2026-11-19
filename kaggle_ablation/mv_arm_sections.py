"""Exact-once source patches for the multi-view arms (convnext_s22k_mv, convnext_s22k_mv_emd).
Loaded by make_push_run.py after new_arms_sections.py:  apply(rep) gets the generator's rep(old, new) helper,
which asserts that `old` occurs exactly once in the script being generated.

Design (IDEA_FOR_PROFESSOR.md, section 5, views V1 + V2 only; the contralateral view V3 is E4 and is NOT here):
  V1 = the whole knee image (448 px), V2 = the central joint band of the SAME augmented image (full width, middle ~43% of
  the rows, 192 px at 448).  One SHARED ConvNeXt-S (ImageNet-22k) encodes both; a per-channel gate mixes the two pooled
  feature vectors; the same Dropout + Linear head as the baseline classifies.  No new image is read, no new split is made,
  so participant-grouped validation, the seed loop, EMA, flip TTA, probs.npz and select_on_val.py work unchanged.

Differences from the parent convnext_s22k (stated in the paper, never hidden):
  1. the band view + gate (the idea under test);
  2. batch 12 instead of 16, because the second view adds ~43% activation memory and Kaggle T4 has 15 GB.
The gate starts near 'full view only' (bias +2), so at step 0 the model behaves like the parent."""


def apply(rep):
    # ---- 12. MVTimmNet + build_model branch ----------------------------------------------------------------------------
    rep('''def build_model(arm):
    if arm["arch"] == "timm":
        body, src = load_timm_backbone(arm["timm_names"])
        return TimmNet(body, NC - 1 if arm.get("loss") == "corn" else NC), src
''', '''class MVTimmNet(nn.Module):
    """Two views of one knee image through ONE shared timm backbone, mixed by a per-channel gate.
    view 1: the whole image.  view 2: the central horizontal band (the joint space sits near the middle of the crop),
    cut from the same already-augmented, already-normalised tensor, so both views always match.
    The gate module is called fuse_gate so param_groups() trains it at the fusion learning rate (1e-3), like the head."""
    def __init__(self, body, n_out=NC, band=0.43):
        super().__init__()
        self.body = body
        self.band = band
        d = body.num_features
        self.fuse_gate = nn.Linear(2 * d, d)
        nn.init.normal_(self.fuse_gate.weight, std=1e-3)
        nn.init.constant_(self.fuse_gate.bias, 2.0)            # sigmoid(2) = 0.88: starts close to the full-view-only parent
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(d, n_out))   # n_out = NC-1 for the CORN head
    def band_view(self, x):
        H = x.shape[2]
        bh = min(H, max(32, int(round(self.band * H / 32.0)) * 32))      # multiple of 32 so every ConvNeXt stage divides evenly
        top = (H - bh) // 2
        return x[:, :, top:top + bh, :]
    def forward(self, x):
        f1 = self.body(x)
        f2 = self.body(self.band_view(x))
        g = torch.sigmoid(self.fuse_gate(torch.cat([f1, f2], 1)))
        return self.head(g * f1 + (1.0 - g) * f2)

def build_model(arm):
    if arm["arch"] == "timm" and arm.get("views", 1) == 2:
        body, src = load_timm_backbone(arm["timm_names"])
        return MVTimmNet(body, NC - 1 if arm.get("loss") == "corn" else NC, arm.get("band", 0.43)), src + " | multi-view: full + joint band, shared backbone, gated"
    if arm["arch"] == "timm":
        body, src = load_timm_backbone(arm["timm_names"])
        return TimmNet(body, NC - 1 if arm.get("loss") == "corn" else NC), src
''')

    # ---- 13. the two arms (third ARMS.update on purpose: parents must already be in ARMS) -------------------------------
    rep('assert EXP_NAME in ARMS, f"EXP_NAME must be one of {list(ARMS)}"',
        '''ARMS.update({
    "convnext_s22k_mv": dict(ARMS["convnext_s22k"], views=2, band=0.43, batch=12),                      # + joint-band view, shared backbone, gated fusion
})
ARMS.update({   # separate call: a parent defined in the same dict literal is not yet in ARMS (the KeyError seen on Kaggle)
    "convnext_s22k_mv_emd": dict(ARMS["convnext_s22k_mv"], loss="emd", emd_ce=0.1, ord_lambda=0.0),     # the same + EMD ordinal loss
})
assert EXP_NAME in ARMS, f"EXP_NAME must be one of {list(ARMS)}"''')
