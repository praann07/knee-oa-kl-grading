"""Builds KNEE_OA_PUSH_RUN.py and KNEE_OA_PUSH_RUN.ipynb from KNEE_OA_FINAL_RUN.py.

The base script is NOT edited. Every change below is an exact-string replacement that must match exactly once,
so the generator fails loudly if the base script ever drifts. Run:  python make_push_run.py

What the push script adds (everything else is the audited recipe, unchanged):
  * dinov2_attn_long : the DINOv2 arm with 25 epochs instead of 12 (validation kappa was still rising at epoch 12)
  * convnext_s22k    : ConvNeXt-Small with ImageNet-22k pre-training (timm), same recipe as convnext_s  -> isolates pre-training
  * convnext_b22k    : ConvNeXt-Base, ImageNet-22k, 384 px
  * convnextv2_b22k  : ConvNeXt-V2-Base, ImageNet-22k, 384 px
  * swin_b22k        : Swin-Base (window 12), ImageNet-22k, 384 px
Selection stays on the participant-grouped validation split only. The test folder is read once, by select_on_val.py.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "KNEE_OA_FINAL_RUN.py").read_text(encoding="utf8")


def rep(old, new):
    global src
    n = src.count(old)
    assert n == 1, f"anchor must match exactly once, matched {n}x:\n{old[:120]}"
    src = src.replace(old, new)


# ---- 1. run header: new default arm, three seeds, new title -------------------------------------------------------
rep("# # Knee OA KL grading: final ablation run (Kaggle)",
    "# # Knee OA KL grading: PUSH run (Kaggle): longer DINOv2 and ImageNet-22k backbones, validation-only selection")
rep('EXP_NAME = "participant_split"     # first run = Gate A. Other arms, pick one per run:',
    'EXP_NAME = "convnext_s22k"     # PICK ONE ARM PER KAGGLE SESSION: convnext_s22k | dinov2_attn_long | convnextv2_b22k | swin_b22k | convnext_b22k\n'
    '# NEW ARMS (validation-only selection): convnext_s22k_llrd | convnext_s22k_emd | convnext_s22k_corn | convnext_s_wavelet_se\n'
    '# (optional re-runs that also save probs.npz: convnext_s | effnet_v2s | dinov2_attn). Older arms, for reference:')
rep("SEEDS = [43, 44]                   # paper seeds were 43-46; 2 seeds per arm for screening",
    "SEEDS = [43, 44, 45]               # the same three seeds as the audited ConvNeXt-S / EfficientNet / DINOv2 runs")

# ---- 2. timm config (inserted before the SSL epochs line) ---------------------------------------------------------
rep("EP_SSL = 15", '''EP_FT_TIMM = 12                    # epochs for the timm arms (ConvNeXt-S/B/V2-B, Swin-B)
TIMM_IMG = 384                     # input size of the ConvNeXt-B / V2-B arms (multiple of 32). Swin-B is fixed at 384 (window 12).
TIMM_BATCH = 16                    # lower to 12 or 8 if a timm arm runs out of GPU memory (T4, 16 GB)
EP_SSL = 15''')

# ---- 3. new arms ------------------------------------------------------------------------------------------------
rep("assert EXP_NAME in ARMS", '''ARMS.update({
    # DINOv2 attention-pool, same recipe as dinov2_attn, 25 epochs (validation kappa was still rising at epoch 12)
    "dinov2_attn_long":  dict(split="participant", arch="vit",  preproc="none", img=VIT_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, pool="attn", epochs=25),
    # same recipe as convnext_s, only the pre-training changes (ImageNet-22k instead of ImageNet-1k): isolates pre-training
    "convnext_s22k":     dict(split="participant", arch="timm", preproc="none", img=CNX_IMG,  sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, lr=1e-4,
                              timm_names=["convnext_small.fb_in22k_ft_in1k_384", "convnext_small.fb_in22k_ft_in1k"], batch=CNX_BATCH, epochs=20),   # 20 epochs = same as convnext_s
    "convnext_b22k":     dict(split="participant", arch="timm", preproc="none", img=TIMM_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, lr=1e-4,
                              timm_names=["convnext_base.fb_in22k_ft_in1k_384", "convnext_base.fb_in22k_ft_in1k"]),
    "convnextv2_b22k":   dict(split="participant", arch="timm", preproc="none", img=TIMM_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, lr=1e-4,
                              timm_names=["convnextv2_base.fcmae_ft_in22k_in1k_384", "convnextv2_base.fcmae_ft_in22k_in1k"]),
    "swin_b22k":         dict(split="participant", arch="timm", preproc="none", img=384,      sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, lr=5e-5,
                              timm_names=["swin_base_patch4_window12_384.ms_in22k_ft_in1k", "swin_base_patch4_window12_384"]),
})
# --- single-change arms; each differs from its parent in exactly one setting. Second update() call on purpose:
# --- a parent defined in the same dict literal is not yet in ARMS (this was a KeyError on Kaggle).
ARMS.update({
    "convnext_s22k_llrd": dict(ARMS["convnext_s22k"], llrd=0.85),                                # layer-wise lr decay 0.85 across stem..stage4
    "convnext_s22k_emd":  dict(ARMS["convnext_s22k"], loss="emd", emd_ce=0.1, ord_lambda=0.0),   # squared earth-mover (CDF) loss + 0.1 hard CE
    "convnext_s22k_corn": dict(ARMS["convnext_s22k"], loss="corn", ord_lambda=0.0),              # CORN: 4 conditional binary heads
    "convnext_s_wavelet_se": dict(ARMS["convnext_s_wavelet"], fusion="se"),                      # squeeze-excite on the wavelet branch before the gate
})
assert EXP_NAME in ARMS''')

# ---- 4. arch plumbing: MODERN, epochs, batch size, learning rate ---------------------------------------------------
rep('MODERN = ("convnext", "effnet", "vit")', 'MODERN = ("convnext", "effnet", "vit", "timm")')
rep('EPOCHS = (1 if SMOKE_TEST else {"pretrained": EP_FT_PRETRAINED, "convnext": EP_FT_CONVNEXT, "effnet": EP_FT_EFFNET, "vit": EP_FT_VIT}.get(EXP["arch"], EP_FT))',
    'EPOCHS = (1 if SMOKE_TEST else (EXP.get("epochs") or {"pretrained": EP_FT_PRETRAINED, "convnext": EP_FT_CONVNEXT, "effnet": EP_FT_EFFNET, "vit": EP_FT_VIT, "timm": EP_FT_TIMM}.get(EXP["arch"], EP_FT)))')
rep('BS = {"convnext": CNX_BATCH, "effnet": EFF_BATCH, "vit": VIT_BATCH}.get(EXP["arch"], BATCH)',
    'BS = EXP.get("batch") or {"convnext": CNX_BATCH, "effnet": EFF_BATCH, "vit": VIT_BATCH, "timm": TIMM_BATCH}.get(EXP["arch"], BATCH)')
rep('lr_of = {"backbone": {"pretrained": 1e-4, "convnext": 1e-4, "effnet": 3e-4}.get(EXP["arch"], 1e-3)}',
    'lr_of = {"backbone": EXP.get("lr") or {"pretrained": 1e-4, "convnext": 1e-4, "effnet": 3e-4}.get(EXP["arch"], 1e-3)}')

# ---- 5. the timm model and its loader ---------------------------------------------------------------------------
rep("def build_model(arm):", '''def load_timm_backbone(names):
    """Try each timm name in turn. Needs Internet ON (weights come from the Hugging Face hub)."""
    try:
        import timm
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
        import timm
    print(f"  [timm] version {timm.__version__}")
    for name in names:
        try:
            m = timm.create_model(name, pretrained=True, num_classes=0, drop_path_rate=0.2)
            return m, f"timm {name} pretrained (Internet on)"
        except Exception as e:
            print(f"  [timm] {name} failed to load pretrained: {type(e).__name__}: {str(e)[:120]}")
    last = None
    for name in names:
        try:
            m = timm.create_model(name, pretrained=False, num_classes=0, drop_path_rate=0.2)
            return m, f"NOT PRETRAINED (none of {names} could be downloaded); structure test only, results from this arm are INVALID"
        except Exception as e:
            last = e
    raise RuntimeError(f"no timm model could be built from {names}: {last!r}")

class TimmNet(nn.Module):
    """Any timm backbone (pooled features) + the same dropout/linear head used for ConvNeXt-S."""
    def __init__(self, body, n_out=NC):
        super().__init__()
        self.body = body
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(body.num_features, n_out))   # n_out = NC-1 for the CORN head
    def forward(self, x):
        return self.head(self.body(x))

def build_model(arm):
    if arm["arch"] == "timm":
        body, src = load_timm_backbone(arm["timm_names"])
        return TimmNet(body, NC - 1 if arm.get("loss") == "corn" else NC), src''')

# ---- 6. sanity: batch/epochs for timm printed in the header --------------------------------------------------------
rep('print(f"EXP_NAME={EXP_NAME} {EXP} | SMOKE_TEST={SMOKE_TEST} | epochs={EPOCHS} | seeds={RUN_SEEDS}")',
    'print(f"EXP_NAME={EXP_NAME} {EXP} | SMOKE_TEST={SMOKE_TEST} | epochs={EPOCHS} | batch={BS} | seeds={RUN_SEEDS}")')

# ---- 7. survive a Kaggle timeout: also print results.zip as text in the log (the saved notebook keeps outputs) ----------
rep('stage("results.zip written", zp.exists(), f"{zp} ({zp.stat().st_size/1e6:.2f} MB)")',
    'stage("results.zip written", zp.exists(), f"{zp} ({zp.stat().st_size/1e6:.2f} MB)")\n'
    'import base64, textwrap\n'
    '_b64 = base64.b64encode(zp.read_bytes()).decode()\n'
    'print("==== RESULTS_ZIP_BASE64_BEGIN (if the session times out, decode this from the saved notebook with decode_zip_from_log.py) ====")\n'
    'print(chr(10).join(textwrap.wrap(_b64, 200)))\n'
    'print("==== RESULTS_ZIP_BASE64_END ====")')

# ---- 8-11. extra arms: EMD / CORN loss, SE wavelet fusion, ConvNeXt LLRD (patches live in new_arms_sections.py) ---------
_ns = {}
exec(compile((HERE / "new_arms_sections.py").read_text(encoding="utf8"), "new_arms_sections.py", "exec"), _ns)
_ns["apply"](rep)

# ---- 12-13. multi-view arms (full image + joint band, shared backbone, gated fusion; patches in mv_arm_sections.py) -----
_ns_mv = {}
exec(compile((HERE / "mv_arm_sections.py").read_text(encoding="utf8"), "mv_arm_sections.py", "exec"), _ns_mv)
_ns_mv["apply"](rep)

out_py = HERE / "KNEE_OA_PUSH_RUN.py"
out_py.write_text(src, encoding="utf8")
compile(src, str(out_py), "exec")          # syntax check only
print("wrote", out_py, f"({len(src.splitlines())} lines), syntax OK")

# ---- notebook (plain JSON, no nbformat needed) -------------------------------------------------------------------
cells, cur, kind = [], None, None
def flush():
    if cur is None:
        return
    body = "".join(cur).rstrip("\n") + "\n"
    if kind == "markdown":
        text = "".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines(keepends=True))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    elif body.strip():
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(keepends=True)})
for line in src.splitlines(keepends=True):
    if line.startswith("# %%"):
        flush(); cur = []; kind = "markdown" if "[markdown]" in line else "code"
    else:
        if cur is None:
            cur = []; kind = "code"
        cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"c{i:03d}"
out_nb = HERE / "KNEE_OA_PUSH_RUN.ipynb"
out_nb.write_text(json.dumps(nb, indent=1), encoding="utf8")
print("wrote", out_nb, "cells:", len(cells))


# ---- full-run variants: identical, but SMOKE_TEST = False (what you upload after the smoke test passed) ------------------
NL = chr(10)
OLD, NEW = NL + "SMOKE_TEST = True ", NL + "SMOKE_TEST = False"
assert src.count(OLD) == 1
full = src.replace(OLD, NEW)
compile(full, "KNEE_OA_PUSH_RUN_FULL.py", "exec")
(HERE / "KNEE_OA_PUSH_RUN_FULL.py").write_text(full, encoding="utf8")
hits = 0
for c in nb["cells"]:
    if c["cell_type"] == "code":
        t = "".join(c["source"])
        if OLD in t:
            c["source"] = t.replace(OLD, NEW, 1).splitlines(keepends=True)
            hits += 1
assert hits == 1
(HERE / "KNEE_OA_PUSH_RUN_FULL.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf8")
print("wrote KNEE_OA_PUSH_RUN_FULL.py / .ipynb (SMOKE_TEST = False)")

# ---- one ready-to-upload full-run notebook per arm (no editing needed on Kaggle) -------------------------------------
EXP_OLD = 'EXP_NAME = "convnext_s22k"'
assert full.count(EXP_OLD) == 1
for arm in ["dinov2_attn_long", "convnextv2_b22k", "swin_b22k", "convnext_b22k",
            "convnext_s22k_llrd", "convnext_s22k_emd", "convnext_s22k_corn", "convnext_s_wavelet_se",
            "convnext_s22k_mv", "convnext_s22k_mv_emd"]:
    new = EXP_OLD.replace("convnext_s22k", arm)
    (HERE / f"KNEE_OA_RUN_{arm}.py").write_text(full.replace(EXP_OLD, new), encoding="utf8")
    nb2 = json.loads(json.dumps(nb))
    h = 0
    for c in nb2["cells"]:
        if c["cell_type"] == "code":
            t = "".join(c["source"])
            if EXP_OLD in t:
                c["source"] = t.replace(EXP_OLD, new, 1).splitlines(keepends=True)
                h += 1
    assert h == 1
    (HERE / f"KNEE_OA_RUN_{arm}.ipynb").write_text(json.dumps(nb2, indent=1), encoding="utf8")
    print("wrote KNEE_OA_RUN_" + arm + ".ipynb")
