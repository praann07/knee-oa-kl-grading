# %% [markdown]
# # Knee OA KL grading: PUSH run (Kaggle): longer DINOv2 and ImageNet-22k backbones, validation-only selection
# One notebook, cells top to bottom. Run All. Start with SMOKE_TEST = True (a few minutes), check every stage prints PASS,
# then set SMOKE_TEST = False and run again. The run is resumable: finished arms are skipped and each epoch is checkpointed.
# Headline numbers are computed on the official 1,656-image test folder only. Nothing is tuned on test.

# %%
# ============================== CONFIG (the only cell you edit) ==============================
EXP_NAME = "convnext_s_wavelet_se"     # PICK ONE ARM PER KAGGLE SESSION: convnext_s22k | dinov2_attn_long | convnextv2_b22k | swin_b22k | convnext_b22k
# NEW ARMS (validation-only selection): convnext_s22k_llrd | convnext_s22k_emd | convnext_s22k_corn | convnext_s_wavelet_se
# (optional re-runs that also save probs.npz: convnext_s | effnet_v2s | dinov2_attn). Older arms, for reference:
# baseline224 | clahe | stretch | img320 | balanced_sampler | ordinal_heavy | participant_split | pretrained_r50 | pretrained_r50_wavelet
# convnext_s | convnext_s_wavelet | effnet_v2s | dinov2_attn (DINOv2 ViT + attention pooling) | dinov2_cls (same ViT, CLS + mean-patch head: control)
SEEDS = [43, 44, 45]               # the same three seeds as the audited ConvNeXt-S / EfficientNet / DINOv2 runs
SMOKE_TEST = False                 # True = 1 epoch, small subset, PASS/FAIL per stage. Set False for the real run.
EP_FT = 80                         # fine-tuning epochs (scratch arms)
EP_FT_PRETRAINED = 25              # fine-tuning epochs (pretrained arms)
EP_FT_CONVNEXT = 20                # fine-tuning epochs (ConvNeXt arms)
CNX_IMG = 448                      # ConvNeXt input size (multiple of 32). Use 384 if one epoch takes more than ~4 min.
CNX_BATCH = 16                     # ConvNeXt batch size (448 px does not fit 32 on a T4)
EP_FT_EFFNET = 12                  # fine-tuning epochs (EfficientNetV2-S arm; ConvNeXt overfit after ~epoch 9)
EFF_IMG = 448                      # EfficientNetV2-S input size
EFF_BATCH = 16                     # EfficientNetV2-S batch size
EP_FT_VIT = 12                     # DINOv2 ViT-B/14 fine-tuning epochs
VIT_IMG = 280                      # ViT input size, a multiple of 14 (280 = 20x20 = 400 patch tokens). 224 = faster, 336 = slower.
VIT_BATCH = 16                     # ViT batch size
VIT_LR = 1e-4                      # learning rate of the top transformer block (lower blocks get VIT_LLRD^depth of it)
VIT_LLRD = 0.8                     # layer-wise learning-rate decay: block i gets VIT_LR * VIT_LLRD^(12 - i)
VIT_QUERIES = 8                    # learned attention-pooling queries
VIT_DROP_PATH = 0.0                # stochastic depth. MUST stay 0: even 0.02 changes the pretrained DINOv2 features (cosine 0.81 train vs eval), 0.1 destroys them (0.24)
VIT_MODEL = "facebook/dinov2-base" # Hugging Face id (needs Internet ON), or add a DINOv2 folder as a Kaggle input
EP_FT_TIMM = 12                    # epochs for the timm arms (ConvNeXt-S/B/V2-B, Swin-B)
TIMM_IMG = 384                     # input size of the ConvNeXt-B / V2-B arms (multiple of 32). Swin-B is fixed at 384 (window 12).
TIMM_BATCH = 16                    # lower to 12 or 8 if a timm arm runs out of GPU memory (T4, 16 GB)
EP_SSL = 15                        # rotation pretext epochs (scratch arms only)
BATCH = 32
SEED = 42                          # split seed (kept from v5)
# ----- optional overrides (leave empty on Kaggle) -----
KNEE_DATA_DIR = ""                 # e.g. a folder with train/ and test/ subfolders; empty = auto-detect under /kaggle/input
KNEE_OUT_DIR = ""                  # empty = /kaggle/working when it exists, else ./kaggle_out
SMOKE_N_TRAIN = 256                # images per class-balanced subset in smoke mode (train)
SMOKE_N_TEST = 128                 # (test)

# %%
import os, sys, re, json, math, time, copy, csv, zipfile, traceback
from pathlib import Path
from collections import Counter
import numpy as np

# ---------------- stage reporting: every stage prints PASS / FAIL ----------------
REPORT = []
def stage(name, ok, detail=""):
    REPORT.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    return ok

def skip(name, why):
    REPORT.append((name, None, why))
    print(f"[SKIP] {name} | {why}")

NC = 5
ARMS = {
    #                 split          arch         preproc   img  sampler     gamma ord_lambda wavelet
    "baseline224":        dict(split="image",       arch="scratch",    preproc="none",    img=224, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "clahe":              dict(split="image",       arch="scratch",    preproc="clahe",   img=224, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "stretch":            dict(split="image",       arch="scratch",    preproc="stretch", img=224, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "img320":             dict(split="image",       arch="scratch",    preproc="none",    img=320, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "balanced_sampler":   dict(split="image",       arch="scratch",    preproc="none",    img=224, sampler="balanced", gamma=2.0, ord_lambda=0.05, wavelet=False),
    "ordinal_heavy":      dict(split="image",       arch="scratch",    preproc="none",    img=224, sampler="loss",     gamma=0.0, ord_lambda=0.5,  wavelet=False),
    "participant_split":  dict(split="participant", arch="scratch",    preproc="none",    img=224, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "pretrained_r50":     dict(split="participant", arch="pretrained", preproc="none",    img=224, sampler="loss",     gamma=2.0, ord_lambda=0.05, wavelet=False),
    "pretrained_r50_wavelet": dict(split="participant", arch="pretrained", preproc="none", img=224, sampler="loss",   gamma=2.0, ord_lambda=0.05, wavelet=True),
    "convnext_s":         dict(split="participant", arch="convnext",   preproc="none",    img=CNX_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False),
    "convnext_s_wavelet": dict(split="participant", arch="convnext",   preproc="none",    img=CNX_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=True),
    "effnet_v2s":         dict(split="participant", arch="effnet",     preproc="none",    img=EFF_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False),
    "dinov2_attn":        dict(split="participant", arch="vit",        preproc="none",    img=VIT_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, pool="attn"),
    "dinov2_cls":         dict(split="participant", arch="vit",        preproc="none",    img=VIT_IMG, sampler="loss", gamma=2.0, ord_lambda=0.05, wavelet=False, pool="cls"),
}
ARMS.update({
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
ARMS.update({
    "convnext_s22k_mv": dict(ARMS["convnext_s22k"], views=2, band=0.43, batch=12),                      # + joint-band view, shared backbone, gated fusion
})
ARMS.update({   # separate call: a parent defined in the same dict literal is not yet in ARMS (the KeyError seen on Kaggle)
    "convnext_s22k_mv_emd": dict(ARMS["convnext_s22k_mv"], loss="emd", emd_ce=0.1, ord_lambda=0.0),     # the same + EMD ordinal loss
})
assert EXP_NAME in ARMS, f"EXP_NAME must be one of {list(ARMS)}"
EXP = ARMS[EXP_NAME]

# %%
# ---------------- paths ----------------
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score, confusion_matrix

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ON_KAGGLE = Path("/kaggle/input").exists()
OUT = Path(KNEE_OUT_DIR or ("/kaggle/working" if Path("/kaggle/working").exists() else "kaggle_out"))
CK, RES = OUT / "ckpt", OUT / "results"
CK.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
IMG = EXP["img"]
MODERN = ("convnext", "effnet", "vit", "timm")                       # high-resolution fp16 arms
EPOCHS = (1 if SMOKE_TEST else (EXP.get("epochs") or {"pretrained": EP_FT_PRETRAINED, "convnext": EP_FT_CONVNEXT, "effnet": EP_FT_EFFNET, "vit": EP_FT_VIT, "timm": EP_FT_TIMM}.get(EXP["arch"], EP_FT)))
BS = EXP.get("batch") or {"convnext": CNX_BATCH, "effnet": EFF_BATCH, "vit": VIT_BATCH, "timm": TIMM_BATCH}.get(EXP["arch"], BATCH)   # training batch size
if EXP["arch"] == "vit":
    assert IMG % 14 == 0, "VIT_IMG must be a multiple of 14 (DINOv2 patch size)"
AMP = EXP["arch"] in MODERN and DEVICE.type == "cuda"        # fp16 autocast, ConvNeXt / EfficientNet arms only (older arms unchanged)
SSL_EPOCHS = 1 if SMOKE_TEST else EP_SSL
RUN_SEEDS = SEEDS[:1] if SMOKE_TEST else SEEDS
print(f"device={DEVICE} | torch {torch.__version__} | on_kaggle={ON_KAGGLE} | out={OUT.resolve()}")
print(f"EXP_NAME={EXP_NAME} {EXP} | SMOKE_TEST={SMOKE_TEST} | epochs={EPOCHS} | batch={BS} | seeds={RUN_SEEDS}")

# %%
# ---------------- locate the dataset (auto-detect under /kaggle/input) ----------------
def _is_dataset_root(d):
    return (d / "train").is_dir() and (d / "test").is_dir() and any((d / "train" / str(k)).is_dir() for k in range(NC))

def find_dataset():
    cands = [Path(KNEE_DATA_DIR)] if KNEE_DATA_DIR else []
    root = Path("/kaggle/input")
    if root.exists():
        for dp, dns, _ in os.walk(root):
            if Path(dp).relative_to(root).parts.__len__() > 4:
                dns[:] = []
                continue
            cands.append(Path(dp))
    for c in cands:
        if _is_dataset_root(c):
            return c
    return None

DATA = find_dataset()
stage("dataset found", DATA is not None, str(DATA) if DATA else "no folder with train/ test/ and class folders 0-4")
if DATA is None:
    raise RuntimeError("Dataset not found. Add the knee OA dataset to the notebook (Add Input) or set KNEE_DATA_DIR.")
print("dataset contents:", {s: sum(1 for _ in (DATA / s).rglob('*.png')) for s in ("train", "test") if (DATA / s).is_dir()})

# %%
# ---------------- read images ----------------
def pid(name):
    m = re.search(r"\d{5,}", name)
    return m.group(0) if m else None

def preprocess(a):
    if EXP["preproc"] == "clahe":
        import cv2
        return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(a)
    if EXP["preproc"] == "stretch":
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        if hi <= lo:
            return a
        return np.clip((a.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return a

NATIVE = Counter()                               # native image sizes found in the dataset

def read_folder(split, limit_per_class=None):
    X, y, names = [], [], []
    for c in range(NC):
        files = sorted(p for p in (DATA / split / str(c)).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if limit_per_class:
            files = files[:limit_per_class]
        for p in files:
            im0 = Image.open(p).convert("L"); NATIVE[im0.size] += 1
            im = im0.resize((IMG, IMG), Image.BILINEAR)
            X.append(preprocess(np.asarray(im, dtype=np.uint8))); y.append(c); names.append(p.name)
    return np.stack(X), np.array(y, dtype=np.int64), names

try:
    if SMOKE_TEST:
        Xtr, ytr, ntr = read_folder("train", limit_per_class=max(1, SMOKE_N_TRAIN // NC))
        Xte, yte, nte = read_folder("test", limit_per_class=max(1, SMOKE_N_TEST // NC))
    else:
        Xtr, ytr, ntr = read_folder("train")
        Xte, yte, nte = read_folder("test")          # official 1,656-image test folder (headline)
    stage("images loaded", len(Xtr) > 0 and len(Xte) > 0, f"train {len(Xtr)} | test {len(Xte)} | size {IMG}px | preproc {EXP['preproc']}")
    print(f"[native image sizes] {dict(NATIVE.most_common(3))}  -> model input {IMG}px"
          + ("  (UPSAMPLED: no new pixel detail, only a finer feature grid)" if max(max(s) for s in NATIVE) < IMG else ""))
except Exception as e:
    stage("images loaded", False, repr(e)); raise

# %%
# ---------------- splits and leakage checks (printed at the start) ----------------
train_ids = [pid(n) for n in ntr]; test_ids = [pid(n) for n in nte]
stage("participant IDs parsed", all(train_ids) and all(test_ids), f"train IDs {len(set(train_ids))} | test IDs {len(set(test_ids))}")

def make_split(arm, y, names):
    if arm["split"] == "image":
        tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(np.zeros(len(y)), y))
    else:
        groups = np.array([pid(n) for n in names])
        tr, va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))
    return tr, va

tr_idx, va_idx = make_split(EXP, ytr, ntr)
g_tr = set(train_ids[i] for i in tr_idx); g_va = set(train_ids[i] for i in va_idx); g_te = set(test_ids)
ov_tv = len(g_tr & g_va); ov_tt = len(set(train_ids) & g_te)
va_leak_frac = np.mean([train_ids[i] in g_tr for i in va_idx])
stage("train/test participant overlap = 0", ov_tt == 0 or SMOKE_TEST, f"shared IDs {ov_tt} (smoke subsets may differ)")
print(f"[split] {EXP['split']} | train {len(tr_idx)} imgs / {len(g_tr)} IDs | val {len(va_idx)} imgs / {len(g_va)} IDs | "
      f"train-val shared IDs {ov_tv} | val images whose other knee is in train: {va_leak_frac:.1%}")
stage("split sizes non-empty", len(tr_idx) > 0 and len(va_idx) > 0, f"train {len(tr_idx)} val {len(va_idx)}")

# %%
# ---------------- models ----------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(c)
    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)

def down(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(co), nn.ReLU())

class ScratchNet(nn.Module):                     # the v5 ResNet (5,309,765 parameters)
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.stage1 = nn.Sequential(ResBlock(64), ResBlock(64))
        self.stage2 = nn.Sequential(down(64, 128), ResBlock(128), ResBlock(128))
        self.stage3 = nn.Sequential(down(128, 256), ResBlock(256), ResBlock(256))
        self.stage4 = nn.Sequential(down(256, 256), ResBlock(256))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(256, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, NC))
        self.rot_head = nn.Linear(256, 4)            # rotation pretext head (only used in pre-training)
    def extract(self, x):
        return self.pool(self.stage4(self.stage3(self.stage2(self.stage1(self.entry(x))))))
    def forward(self, x):
        return self.classifier(self.extract(x))

class Haar(nn.Module):                           # fixed 2D Haar transform (stride 2); standard orthonormal 2x2 Haar filters
    def __init__(self):
        super().__init__()
        f = torch.tensor([[[[1., 1.], [1., 1.]]], [[[1., 1.], [-1., -1.]]],
                          [[[1., -1.], [1., -1.]]], [[[1., -1.], [-1., 1.]]]]) / 2.0
        self.register_buffer("f", f)                 # buffers: not trained
    def forward(self, x):
        B, C, H, W = x.shape
        y = F.conv2d(x.reshape(B * C, 1, H, W), self.f, stride=2).view(B, C, 4, H // 2, W // 2)
        return y[:, :, 0], y[:, :, 1:].reshape(B, C * 3, H // 2, W // 2)    # LL, and (LH, HL, HH) stacked

class WaveBranch(nn.Module):
    """Wavelet features at the two backbone scales used for fusion. ALL high-frequency sub-bands are used
    (levels 3 and 4 directly, level 2 pooled), so every sub-band reaches a trainable convolution."""
    def __init__(self, c2, c3):
        super().__init__()
        self.haar = Haar()
        self.w2 = nn.Sequential(nn.Conv2d(3 + 9 + 9, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2), nn.ReLU())
        self.w3 = nn.Sequential(nn.Conv2d(3 + 9 + 9, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.ReLU())
    def forward(self, x):
        ll1, hf1 = self.haar(x)
        ll2, hf2 = self.haar(ll1)
        ll3, hf3 = self.haar(ll2)                    # 28x28 for a 224 input
        ll4, hf4 = self.haar(ll3)                    # 14x14
        w2 = self.w2(torch.cat([ll3, hf3, F.avg_pool2d(hf2, 2)], 1))
        w3 = self.w3(torch.cat([ll4, hf4, F.avg_pool2d(hf3, 2)], 1))
        return w2, w3

class GatedFusion(nn.Module):                    # per-channel, per-location gate between spatial and wavelet features
    def __init__(self, c, zero_init=False):
        super().__init__()
        self.ws = nn.Conv2d(c, c, 1); self.ww = nn.Conv2d(c, c, 1)
        self.gate = nn.Conv2d(2 * c, c, 1); self.out = nn.Conv2d(c, c, 1)
        if zero_init:                            # residual branch starts ~0: pretrained features are almost untouched at step 0
            nn.init.normal_(self.out.weight, std=1e-3); nn.init.zeros_(self.out.bias)   # tiny, not exactly 0, so gradients still reach the branch
    def forward(self, f, w):
        s, v = self.ws(f), self.ww(w)
        g = torch.sigmoid(self.gate(torch.cat([s, v], 1)))
        return self.out(g * s + (1 - g) * v)

class SEGatedFusion(GatedFusion):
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

def load_imagenet_resnet50():
    import torchvision
    m = torchvision.models.resnet50(weights=None)
    cands = []
    for dp, dns, fns in os.walk("/kaggle/input") if ON_KAGGLE else []:
        for fn in fns:
            if "resnet50" in fn.lower() and fn.lower().endswith((".pth", ".pt", ".bin")):
                cands.append(Path(dp) / fn)
    if cands:
        m.load_state_dict(torch.load(cands[0], map_location="cpu", weights_only=True))
        return m, f"local file {cands[0]}"
    try:                                          # needs Internet ON in the Kaggle notebook settings
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        return m, "torchvision download (Internet on)"
    except Exception as e:
        return m, f"NOT PRETRAINED ({type(e).__name__}); structure test only, results from this arm are INVALID"

class PretrainedNet(nn.Module):
    def __init__(self, base, wavelet):
        super().__init__()
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.wavelet = wavelet
        if wavelet:
            self.wb = WaveBranch(512, 1024); self.fuse2 = GatedFusion(512); self.fuse3 = GatedFusion(1024)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, NC))
    def forward(self, x):
        w2 = w3 = None
        if self.wavelet:
            w2, w3 = self.wb(x)
        f2 = self.layer2(self.layer1(self.stem(x)))
        if self.wavelet:
            f2 = f2 + self.fuse2(f2, w2)
        f3 = self.layer3(f2)
        if self.wavelet:
            f3 = f3 + self.fuse3(f3, w3)
        f4 = self.layer4(f3)
        return self.head(torch.flatten(F.adaptive_avg_pool2d(f4, 1), 1))

def load_imagenet_convnext_s():
    import torchvision
    try:                                          # needs Internet ON in the Kaggle notebook settings
        m = torchvision.models.convnext_small(weights=torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1, stochastic_depth_prob=0.2)
        return m, "torchvision download ConvNeXt-Small IMAGENET1K_V1 (Internet on)"
    except Exception as e:
        m = torchvision.models.convnext_small(weights=None, stochastic_depth_prob=0.2)
        return m, f"NOT PRETRAINED ({type(e).__name__}); structure test only, results from this arm are INVALID"

class ConvNextNet(nn.Module):
    """ConvNeXt-Small. Stage 2 (stride 8, 192 ch) and stage 3 (stride 16, 384 ch) outputs match Haar levels 3 and 4,
    so the same WaveBranch / GatedFusion used for ResNet-50 plugs in unchanged (needs IMG divisible by 32)."""
    def __init__(self, base, wavelet):
        super().__init__()
        f = base.features
        self.stem, self.s1, self.d2, self.s2, self.d3, self.s3, self.d4, self.s4 = f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]
        self.norm = base.classifier[0]
        self.wavelet = wavelet
        if wavelet:
            Fuse = SEGatedFusion if EXP.get("fusion") == "se" else GatedFusion
            self.wb = WaveBranch(192, 384); self.fuse2 = Fuse(192, zero_init=True); self.fuse3 = Fuse(384, zero_init=True)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(768, NC))
    def forward(self, x):
        w2 = w3 = None
        if self.wavelet:
            w2, w3 = self.wb(x)
        f2 = self.s2(self.d2(self.s1(self.stem(x))))
        if self.wavelet:
            f2 = f2 + self.fuse2(f2, w2)
        f3 = self.s3(self.d3(f2))
        if self.wavelet:
            f3 = f3 + self.fuse3(f3, w3)
        f4 = self.s4(self.d4(f3))
        z = self.norm(F.adaptive_avg_pool2d(f4, 1))
        return self.head(torch.flatten(z, 1))

def load_imagenet_effnet_v2s():
    import torchvision
    try:                                          # needs Internet ON in the Kaggle notebook settings
        m = torchvision.models.efficientnet_v2_s(weights=torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        return m, "torchvision download EfficientNetV2-S IMAGENET1K_V1 (Internet on)"
    except Exception as e:
        m = torchvision.models.efficientnet_v2_s(weights=None)
        return m, f"NOT PRETRAINED ({type(e).__name__}); structure test only, results from this arm are INVALID"

class EffNetNet(nn.Module):
    """EfficientNetV2-S (a different design from ConvNeXt, so its errors differ and the ensemble gains)."""
    def __init__(self, base):
        super().__init__()
        self.features = base.features
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(1280, NC))
    def forward(self, x):
        z = F.adaptive_avg_pool2d(self.features(x), 1)
        return self.head(torch.flatten(z, 1))

def load_dinov2():
    """DINOv2 ViT-B/14, self-supervised on 142M images (no labels). Needs Internet ON, or a DINOv2 folder added as a Kaggle input."""
    try:
        from transformers import Dinov2Config, Dinov2Model
    except Exception as e:
        raise RuntimeError(f"the transformers package is needed for the ViT arms ({e!r})")
    src = VIT_MODEL
    if ON_KAGGLE:
        for dp, dns, fns in os.walk("/kaggle/input"):
            if "config.json" in fns and "dinov2" in dp.lower():
                src = dp; break
    try:
        return Dinov2Model.from_pretrained(src, drop_path_rate=VIT_DROP_PATH), f"transformers from_pretrained {src} (DINOv2 ViT-B/14)"
    except Exception as e:
        return Dinov2Model(Dinov2Config(drop_path_rate=VIT_DROP_PATH)), f"NOT PRETRAINED ({type(e).__name__}); structure test only, results from this arm are INVALID"

class AttnPool(nn.Module):
    """K learned queries cross-attend over the patch tokens (CLS excluded), so the network chooses which image regions
    (joint-space gap, bone margins / osteophytes) feed the classifier. The attention weights can be drawn as maps."""
    def __init__(self, d, k, heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.empty(1, k, d)); nn.init.trunc_normal_(self.q, std=0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
    def forward(self, tok, need=False):
        out, w = self.attn(self.q.expand(tok.size(0), -1, -1), tok, tok, need_weights=need, average_attn_weights=True)
        return self.norm(out), w                     # (B,K,D), (B,K,N) or None

class DinoNet(nn.Module):
    def __init__(self, base, pool="attn", k=VIT_QUERIES):
        super().__init__()
        self.vit, self.pool = base, pool
        d = base.config.hidden_size
        if pool == "attn":
            self.apool = AttnPool(d, k)
            self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(d * (k + 1), NC))      # CLS + K attention-pooled vectors
        else:
            self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(d * 2, NC))            # CLS + mean patch token (DINOv2 linear-probe recipe)
    def forward(self, x, return_attn=False):
        h = self.vit(pixel_values=x).last_hidden_state
        cls, tok = h[:, 0], h[:, 1:]
        w = None
        if self.pool == "attn":
            z, w = self.apool(tok, need=return_attn)
            feat = torch.cat([cls, z.flatten(1)], 1)
        else:
            feat = torch.cat([cls, tok.mean(1)], 1)
        logits = self.head(feat)
        return (logits, w) if return_attn else logits

def vit_param_groups(model, lr_top, decay, head_lr=1e-3, wd=2e-2):
    """Layer-wise learning-rate decay (block i of L gets lr_top * decay^(L-i)); no weight decay on norms, biases, tokens."""
    L = model.vit.config.num_hidden_layers
    def layer_id(n):
        if n.startswith("vit.embeddings"):
            return 0
        m = re.match(r"vit\.encoder\.layer\.(\d+)\.", n)
        return int(m.group(1)) + 1 if m else L + 1           # the final layernorm sits at the top
    groups = {}
    for n, p in model.named_parameters():
        if n.startswith(("head", "apool")):
            key, lr = "head", head_lr
        else:
            lid = layer_id(n); key, lr = f"L{lid}", lr_top * decay ** (L + 1 - lid)
        nowd = p.ndim <= 1 or n.endswith(("cls_token", "position_embeddings", "mask_token", "apool.q"))
        g = groups.setdefault((key, nowd), {"params": [], "lr": lr, "weight_decay": 0.0 if nowd else wd})
        g["params"].append(p)
    return list(groups.values())

@torch.no_grad()
def save_attention_maps(model, X_t, y_np, out_png, per_grade=2):
    """Draw where the attention-pooling queries look, for a fixed set of test images (2 per grade). Saved next to the metrics."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval(); g = IMG // 14
    rng = np.random.default_rng(0); picks = []
    for c in range(NC):
        idx = np.where(y_np == c)[0]
        if len(idx):
            picks += [int(i) for i in rng.choice(idx, size=min(per_grade, len(idx)), replace=False)]
    xb = to_input(X_t[torch.as_tensor(picks, device=DEVICE)], "vit")
    with torch.autocast("cuda", dtype=torch.float16, enabled=(AMP and DEVICE.type == "cuda")):
        lo, w = model(xb, return_attn=True)
    pred = lo.float().argmax(1).cpu().numpy()
    w = w.float().mean(1).reshape(len(picks), 1, g, g)                                  # mean over the K queries
    w = F.interpolate(w, size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    fig, ax = plt.subplots(2, len(picks), figsize=(1.9 * len(picks), 4.0), dpi=150)
    for j, i in enumerate(picks):
        img = X_t[i].cpu().numpy(); m = w[j]; m = (m - m.min()) / (m.max() - m.min() + 1e-9)
        ax[0, j].imshow(img, cmap="gray"); ax[0, j].set_title(f"true G{int(y_np[i])} / pred G{int(pred[j])}", fontsize=7)
        ax[1, j].imshow(img, cmap="gray"); ax[1, j].imshow(m, cmap="jet", alpha=0.45)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    fig.suptitle("DINOv2 attention-pooling maps (mean over queries), test images", fontsize=8)
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    return picks

def load_timm_backbone(names):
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

class MVTimmNet(nn.Module):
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
    if arm["arch"] == "scratch":
        return ScratchNet(), "from scratch"
    if arm["arch"] == "vit":
        base, src = load_dinov2()
        return DinoNet(base, arm.get("pool", "attn")), src
    if arm["arch"] == "effnet":
        base, src = load_imagenet_effnet_v2s()
        return EffNetNet(base), src
    if arm["arch"] == "convnext":
        base, src = load_imagenet_convnext_s()
        return ConvNextNet(base, arm["wavelet"]), src
    base, src = load_imagenet_resnet50()
    return PretrainedNet(base, arm["wavelet"]), src

def convnext_llrd_groups(model, lr_top, decay, head_lr):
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
    groups = {"backbone": [], "head": [], "wavelet": [], "fusion": []}
    for n, p in model.named_parameters():
        if n.startswith(("wb.",)):
            groups["wavelet"].append(p)
        elif "fuse" in n:
            groups["fusion"].append(p)
        elif n.startswith(("classifier", "head", "apool")):
            groups["head"].append(p)
        elif n.startswith("rot_head"):
            continue                                 # rotation head is used only in pre-training, never in fine-tuning
        else:
            groups["backbone"].append(p)
    return {k: v for k, v in groups.items() if v}

# %%
# ---------------- stage: model build, weight source, forward/backward gradient check ----------------
model_probe, weight_source = build_model(EXP)
stage("model builds", True, f"{EXP['arch']} | wavelet={EXP['wavelet']} | params {sum(p.numel() for p in model_probe.parameters())/1e6:.3f} M")
print(f"[weights] {weight_source}")
if EXP["arch"] in ("pretrained",) + MODERN:
    stage("pretrained weights loaded", "NOT PRETRAINED" not in weight_source,
          "" if "NOT PRETRAINED" not in weight_source else "turn Internet on in the notebook settings (weights are downloaded from torchvision / Hugging Face)")
    if "NOT PRETRAINED" in weight_source and not SMOKE_TEST:
        raise RuntimeError("Pretrained weights could not be loaded. Turn Internet ON (Settings > Internet) and run again; training an unpretrained model wastes the session.")
model_probe = model_probe.to(DEVICE).train()
xb = torch.rand(4, 3, IMG, IMG, device=DEVICE)
out = model_probe(xb)
loss = F.cross_entropy(out, torch.tensor([0, 1, 2, 3], device=DEVICE))
loss.backward()
grad_ok = {}
for g, plist in param_groups(model_probe).items():
    norms = [p.grad.norm().item() for p in plist if p.grad is not None]
    grad_ok[g] = bool(norms) and max(norms) > 0
    print(f"  grad check {g:9s}: {sum(1 for n in norms if n > 0)}/{len(plist)} tensors non-zero (max norm {max(norms) if norms else 0:.3e})")
stage("every parameter group gets a non-zero gradient", all(grad_ok.values()), str(grad_ok))
del model_probe, out, loss, xb
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

# %%
# ---------------- loss, augmentation, batching ----------------
def class_weights(y):
    cnt = np.bincount(y, minlength=NC).astype(np.float32)
    w = 1.0 / np.maximum(cnt, 1); w = w / w.mean()
    return torch.tensor(w, device=DEVICE)

def soft_targets(y):
    k = torch.arange(NC, device=y.device).float()
    wt = torch.exp(-(k.view(1, -1) - y.float().view(-1, 1)).abs())
    wt = wt.scatter(1, y.view(-1, 1), 0.0)
    wt = wt / wt.sum(1, keepdim=True).clamp_min(1e-8)
    t = 0.85 * F.one_hot(y, NC).float() + 0.15 * wt
    return t

def probs_from_logits(z):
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
    t = soft_targets(y)
    ce = -(t * logp).sum(1)
    pt = (logp.exp() * F.one_hot(y, NC).float()).sum(1)
    focal = ((1 - pt).clamp_min(0) ** gamma) * ce
    p = logp.exp()
    expect = (p * torch.arange(NC, device=logits.device).float()).sum(1)
    ordinal = (expect - y.float()) ** 2
    return (cw[y] * focal).mean() + ord_lambda * ordinal.mean()

def gpu_augment(x):                              # x: (B,1,H,W) float in [0,1]; the v5 augmentation, rebuilt here
    B = x.size(0)
    ang = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(15)
    sc = 0.85 + torch.rand(B, device=x.device) * 0.30
    tx = (torch.rand(B, device=x.device) * 2 - 1) * 0.2
    ty = (torch.rand(B, device=x.device) * 2 - 1) * 0.2
    flip = 1 - 2 * (torch.rand(B, device=x.device) < 0.5).float()
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = cos * flip / sc; theta[:, 0, 1] = -sin / sc; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin * flip / sc; theta[:, 1, 1] = cos / sc;  theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    g = torch.exp((torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.3)
    x = x.clamp_min(1e-4) ** g
    x = (x * (0.8 + torch.rand(B, 1, 1, 1, device=x.device) * 0.4)).clamp(0, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * (0.8 + torch.rand(B, 1, 1, 1, device=x.device) * 0.4) + m).clamp(0, 1)
    return x

def to_input(xu8, arch, augment=False):          # uint8 (B,H,W) on device -> model input
    x = xu8.float().unsqueeze(1) / 255.0
    if augment:
        x = gpu_augment(x)
    if arch in ("pretrained",) + MODERN:
        x = x.repeat(1, 3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std
    return (x.repeat(1, 3, 1, 1) * 2.0) - 1.0    # scratch: [-1, 1]

def batches(n, y_np_or_t, sampler, bs, sw=None):
    if sampler == "balanced":
        cnt = torch.bincount(y_np_or_t, minlength=NC).float().clamp(min=1)
        idx = torch.multinomial((1.0 / cnt)[y_np_or_t], n, replacement=True)
    else:
        idx = torch.randperm(n, device=DEVICE)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        if j.numel() >= 2:
            yield j

@torch.no_grad()
def predict(model, X, arch, bs=128):
    model.eval(); out = []
    if arch in MODERN:
        bs = 32
    for i in range(0, len(X), bs):
        xb = to_input(X[i:i + bs], arch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(arch in MODERN and DEVICE.type == "cuda")):
            lo, lf = model(xb), model(torch.flip(xb, dims=[3]))                       # flip TTA
        p = probs_from_logits(lo) + probs_from_logits(lf)
        out.append((p / 2).float().cpu().numpy())
    return np.concatenate(out)

# %%
# ---------------- rotation pretext (scratch arms) and the reuse of v5 artifacts ----------------
def find_v5_artifact(names):
    if not ON_KAGGLE and not KNEE_DATA_DIR:
        return None
    for dp, dns, fns in os.walk("/kaggle/input"):
        for fn in fns:
            if fn in names:
                return Path(dp) / fn
    return None

def rotation_pretrain(model, X_dev, arch_tag):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    for ep in range(SSL_EPOCHS):
        model.train(); tot = 0.0; nb = 0
        for j in batches(len(X_dev), torch.zeros(len(X_dev), dtype=torch.long, device=DEVICE), "loss", BATCH):
            xb = to_input(X_dev[j], "scratch", augment=True)
            xs = [torch.rot90(xb, k, (2, 3)) for k in range(4)]
            ys = [torch.full((len(j),), k, dtype=torch.long, device=DEVICE) for k in range(4)]
            logits = model.rot_head(model.extract(torch.cat(xs)))
            loss = F.cross_entropy(logits, torch.cat(ys))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"  [rotation {arch_tag}] epoch {ep+1}/{SSL_EPOCHS} loss {tot/max(nb,1):.4f}")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith(("classifier", "rot_head"))}
    return state

# %%
# ---------------- train one seed (resumable, checkpoint every epoch) ----------------
def train_seed(seed, Xtr_t, ytr_t, Xva_t, yva_np, cw, sw_t, ssl_state):
    torch.manual_seed(seed); np.random.seed(seed)
    model, _ = build_model(EXP)
    if EXP["arch"] == "scratch" and ssl_state is not None:
        missing = model.load_state_dict(ssl_state, strict=False)
        print(f"  [seed {seed}] loaded rotation backbone (missing keys: {len(missing.missing_keys)})")
    model = model.to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    groups = param_groups(model)
    lr_of = {"backbone": EXP.get("lr") or {"pretrained": 1e-4, "convnext": 1e-4, "effnet": 3e-4}.get(EXP["arch"], 1e-3)}
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    if EXP["arch"] == "vit":
        opt = torch.optim.AdamW(vit_param_groups(model, VIT_LR, VIT_LLRD))
    elif EXP.get("llrd"):
        assert EXP["arch"] == "timm", "LLRD groups are written for the timm ConvNeXt names"
        opt = torch.optim.AdamW(convnext_llrd_groups(model, lr_of["backbone"], EXP["llrd"], lr_of.get("head", 1e-3)), weight_decay=2e-2)
    else:
        opt = torch.optim.AdamW([{"params": plist, "lr": lr_of.get(g, 1e-3)} for g, plist in groups.items()], weight_decay=2e-2)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    ck = CK / f"{EXP_NAME}_s{seed}{'_smoke' if SMOKE_TEST else ''}.pt"
    best_path = CK / f"{EXP_NAME}_s{seed}_best{'_smoke' if SMOKE_TEST else ''}.pt"
    start, best, hist = 0, -1.0, []
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=True)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        start, best, hist = s["epoch"] + 1, s["best"], s["hist"]
        print(f"  [seed {seed}] RESUMED from epoch {start}")
    steps_per_epoch = max(1, math.ceil(len(Xtr_t) / BS))
    total = EPOCHS * steps_per_epoch; warm = max(1, min(3 * steps_per_epoch, total // 4)); step = start * steps_per_epoch
    for ep in range(start, EPOCHS):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        ord_lam = EXP["ord_lambda"] * min(1.0, ep / max(1, 15 if not SMOKE_TEST else 1))
        for j in batches(len(Xtr_t), ytr_t, EXP["sampler"], BS):
            lr_mult = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for pg, b in zip(opt.param_groups, base_lrs):
                pg["lr"] = b * lr_mult
            xb = to_input(Xtr_t[j], EXP["arch"], augment=True)
            yb = ytr_t[j]
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                logits = model(xb)
            loss = loss_fn(logits.float(), yb, cw, EXP["gamma"], ord_lam)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            with torch.no_grad():                                      # EMA update
                d = 0.998 if not SMOKE_TEST else 0.9
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            run += loss.item(); nb += 1
        pv = predict(ema, Xva_t, EXP["arch"])
        kv = cohen_kappa_score(yva_np, pv.argmax(1), weights="quadratic")
        hist.append({"epoch": ep, "loss": run / max(nb, 1), "val_kappa": float(kv), "sec": round(time.time() - t0, 1)})
        if kv > best:
            best = kv; torch.save(ema.state_dict(), best_path)
        torch.save({"epoch": ep, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "best": best, "hist": hist}, ck)
        print(f"  [seed {seed}] epoch {ep+1}/{EPOCHS} loss {run/max(nb,1):.4f} val kappa {kv:.4f} best {best:.4f} ({hist[-1]['sec']}s, ~{(EPOCHS-ep-1)*hist[-1]['sec']/60:.0f} min left for this seed)")
    ema.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    return ema, hist, best

# %%
# ---------------- run the arm ----------------
def run_arm():
    arm_dir = RES / EXP_NAME
    if (arm_dir / "metrics.json").exists() and not SMOKE_TEST:
        print(f"[resume] {EXP_NAME} already finished: {arm_dir / 'metrics.json'}")
        return json.loads((arm_dir / "metrics.json").read_text())
    arm_dir.mkdir(parents=True, exist_ok=True)
    # training / validation subsets (train folder only; the test folder is never used for training or selection)
    Xtr_np, ytr_np = Xtr[tr_idx], ytr[tr_idx]
    Xva_np, yva_np = Xtr[va_idx], ytr[va_idx]
    Xtr_t = torch.from_numpy(Xtr_np).to(DEVICE); ytr_t = torch.from_numpy(ytr_np).to(DEVICE)
    Xva_t = torch.from_numpy(Xva_np).to(DEVICE)
    Xte_t = torch.from_numpy(Xte).to(DEVICE)
    cw = class_weights(ytr_np)
    # CleanLab weights: reuse the v5 file only when this arm uses the same images (image split, 224 px, no preprocessing)
    same_as_v5 = EXP["split"] == "image" and EXP["preproc"] == "none" and IMG == 224
    sw_path = find_v5_artifact({"sample_weights (1).npy", "sample_weights.npy"}) if same_as_v5 else None
    if sw_path is not None:
        sw_np = np.load(sw_path)
        print(f"[reuse] CleanLab sample weights from {sw_path} (down-weighted: {(sw_np < 1).sum()})")
        if len(sw_np) != len(ytr_np):
            print("  length mismatch -> ignoring the file, weights = 1"); sw_np = np.ones(len(ytr_np), np.float32)
    else:
        sw_np = np.ones(len(ytr_np), np.float32)
        print("[CleanLab] not run in this notebook (sample weights = 1). Only the 224 px image-split arm can reuse v5 weights.")
    ssl_state = None
    if EXP["arch"] == "scratch":
        ssl_file = find_v5_artifact({"ssl_d (1).pt", "ssl_d.pt"}) if same_as_v5 else None
        if ssl_file is not None:
            ssl_state = torch.load(ssl_file, map_location="cpu", weights_only=True)
            print(f"[reuse] rotation backbone from {ssl_file}")
        else:
            probe = ScratchNet().to(DEVICE)
            ssl_state = rotation_pretrain(probe, Xtr_t, EXP_NAME)
            del probe
            print("[rotation] pretext pre-training run in this notebook (no v5 file reused)")
    P_val, P_te, hists, bests = [], [], {}, {}
    for seed in RUN_SEEDS:
        model, hist, best = train_seed(seed, Xtr_t, ytr_t, Xva_t, yva_np, cw, torch.tensor(sw_np, device=DEVICE), ssl_state)
        P_val.append(predict(model, Xva_t, EXP["arch"])); P_te.append(predict(model, Xte_t, EXP["arch"]))
        hists[seed] = hist; bests[seed] = best
        if EXP["arch"] == "vit" and EXP.get("pool") == "attn" and seed == RUN_SEEDS[0]:
            try:
                save_attention_maps(model, Xte_t, yte, arm_dir / "attn_maps.png")
                stage("attention maps saved", (arm_dir / "attn_maps.png").exists(), str(arm_dir / "attn_maps.png"))
            except Exception as e:
                stage("attention maps saved", False, repr(e))
        del model; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    return finish_arm(arm_dir, P_val, P_te, yva_np, bests, hists, weight_source)

# %%
# ---------------- ensemble, bias tuning on validation only, metrics on the official test folder ----------------
def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=list(range(NC)), zero_division=0)

def tune_bias(logp, y):
    b = np.zeros(NC)
    grid = np.arange(-1.5, 1.51, 0.1)
    best = macro_f1(y, (logp + b).argmax(1))
    for _ in range(3):
        for c in range(NC):
            for g in grid:
                bb = b.copy(); bb[c] = g
                s = macro_f1(y, (logp + bb).argmax(1))
                if s > best + 1e-9:
                    best, b = s, bb
    return b, best

def per_grade(y, p):
    rec = recall_score(y, p, average=None, labels=list(range(NC)), zero_division=0)
    f1 = f1_score(y, p, average=None, labels=list(range(NC)), zero_division=0)
    return {f"G{c}": {"recall": round(float(rec[c]), 4), "f1": round(float(f1[c]), 4)} for c in range(NC)}

def metrics(y, p):
    return {"acc": round(float(accuracy_score(y, p)), 4),
            "balanced_acc": round(float(balanced_accuracy_score(y, p)), 4),
            "kappa_quadratic": round(float(cohen_kappa_score(y, p, weights="quadratic")), 4),
            "macro_f1": round(float(macro_f1(y, p)), 4),
            "per_grade": per_grade(y, p),
            "confusion": confusion_matrix(y, p, labels=list(range(NC))).tolist()}

def bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); c = (y == p).astype(float); k = len(c)
    accs = [c[rng.integers(0, k, k)].mean() for _ in range(n)]
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]

def finish_arm(arm_dir, P_val, P_te, yva, bests, hists, src):
    w = np.array([max(0.0, bests[s]) for s in RUN_SEEDS]); w = w / w.sum() if w.sum() > 0 else np.ones(len(RUN_SEEDS)) / len(RUN_SEEDS)
    pv = sum(wi * p for wi, p in zip(w, P_val)); pt = sum(wi * p for wi, p in zip(w, P_te))
    lv, lt = np.log(pv + 1e-9), np.log(pt + 1e-9)
    bias, val_score = tune_bias(lv, yva)
    raw_te, tun_te = lt.argmax(1), (lt + bias).argmax(1)
    yte_np = yte
    m_raw, m_tun = metrics(yte_np, raw_te), metrics(yte_np, tun_te)
    m_raw["acc_ci95"] = bootstrap_ci(yte_np, raw_te); m_tun["acc_ci95"] = bootstrap_ci(yte_np, tun_te)
    stage("headline metrics computed on official test folder", len(yte_np) == len(raw_te))
    out = {"arm": EXP_NAME, "config": EXP, "weights_source": src, "smoke_test": SMOKE_TEST,
           "seeds": RUN_SEEDS, "seed_val_kappa": {str(s): round(float(bests[s]), 4) for s in RUN_SEEDS},
           "ensemble_weights": [round(float(x), 4) for x in w], "bias": [round(float(x), 2) for x in bias],
           "val_macro_f1_tuned": round(float(val_score), 4), "test_raw": m_raw, "test_bias_tuned": m_tun,
           "test_n": int(len(yte_np)), "history": {str(s): hists[s] for s in RUN_SEEDS}}
    (arm_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(arm_dir / "probs.npz", val=np.stack(P_val), test=np.stack(P_te), yval=yva, ytest=yte_np,
                        seeds=np.array(RUN_SEEDS), weights=w)   # per-seed probabilities, so arms can be ensembled later
    with open(arm_dir / "preds_test.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["file", "true", "pred_raw", "pred_tuned"] + [f"p_G{c}" for c in range(NC)])
        for i, n in enumerate(nte):
            wr.writerow([n, int(yte_np[i]), int(raw_te[i]), int(tun_te[i])] + [round(float(v), 5) for v in pt[i]])
    print(f"[done] {EXP_NAME}: raw acc {m_raw['acc']} | tuned acc {m_tun['acc']} | tuned kappa {m_tun['kappa_quadratic']} | bias {out['bias']}")
    return out

# %%
# ---------------- run ----------------
try:
    result = run_arm()
    stage("arm finished and saved", (RES / EXP_NAME / "metrics.json").exists(), str(RES / EXP_NAME / "metrics.json"))
except Exception as e:
    stage("arm finished and saved", False, repr(e))
    traceback.print_exc()

# %%
# ---------------- gap table (random vs participant-grouped), then results.zip ----------------
def build_gap_table():
    rows = []
    for d in sorted(p for p in RES.iterdir() if p.is_dir()):
        mj = d / "metrics.json"
        if not mj.exists():
            continue
        m = json.loads(mj.read_text())
        t = m["test_bias_tuned"]; r = m["test_raw"]
        rows.append({"arm": m["arm"], "split": m["config"]["split"], "arch": m["config"]["arch"], "wavelet": m["config"]["wavelet"],
                     "raw_acc": r["acc"], "tuned_acc": t["acc"], "tuned_bal_acc": t["balanced_acc"], "tuned_kappa": t["kappa_quadratic"],
                     "tuned_macro_f1": t["macro_f1"], "bias": m["bias"], "smoke": m["smoke_test"], "weights": m["weights_source"]})
    if not rows:
        return None
    with open(OUT / "gap_table.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print("arm | split | raw acc | tuned acc | tuned kappa | tuned bal acc")
    for r in rows:
        print(f"{r['arm']} | {r['split']} | {r['raw_acc']} | {r['tuned_acc']} | {r['tuned_kappa']} | {r['tuned_bal_acc']}")
    a = {r["arm"]: r for r in rows}
    if "participant_split" in a and "baseline224" in a:
        d = a["participant_split"]["tuned_acc"] - a["baseline224"]["tuned_acc"]
        print(f"GAP participant_split minus baseline224 (tuned acc): {d:+.4f}  (needs both arms with SMOKE_TEST=False)")
    return rows

try:
    rows = build_gap_table()
    if rows:
        stage("gap table written", (OUT / "gap_table.csv").exists(), f"{len(rows)} arm(s)")
    else:
        skip("gap table", "no finished arm yet")
except Exception as e:
    stage("gap table written", False, repr(e))

def make_zip():
    zp = OUT / "results.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in RES.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(OUT))
        for extra in ["gap_table.csv"]:
            if (OUT / extra).exists():
                z.write(OUT / extra, extra)
    return zp

zp = make_zip()
stage("results.zip written", zp.exists(), f"{zp} ({zp.stat().st_size/1e6:.2f} MB)")
import base64, textwrap
_b64 = base64.b64encode(zp.read_bytes()).decode()
print("==== RESULTS_ZIP_BASE64_BEGIN (if the session times out, decode this from the saved notebook with decode_zip_from_log.py) ====")
print(chr(10).join(textwrap.wrap(_b64, 200)))
print("==== RESULTS_ZIP_BASE64_END ====")
(OUT / "run_report.json").write_text(json.dumps([{"stage": n, "ok": o, "detail": d} for n, o, d in REPORT], indent=2))

# %%
# ---------------- final report ----------------
fails = [n for n, o, _ in REPORT if o is False]
print("\n==== STAGE REPORT ====")
for n, o, d in REPORT:
    print(f"{'PASS' if o else ('SKIP' if o is None else 'FAIL')}  {n}")
if SMOKE_TEST:
    if fails:
        raise RuntimeError(f"SMOKE TEST FAILED at: {fails}. Fix before setting SMOKE_TEST = False.")
    print("SMOKE TEST PASSED. Set SMOKE_TEST = False and run again for the real run.")
else:
    print("FULL RUN FINISHED" if not fails else f"FULL RUN finished with FAIL stages: {fails}")
