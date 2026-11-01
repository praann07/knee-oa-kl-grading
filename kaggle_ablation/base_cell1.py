# ==========================================================================================
# Knee OA KL-grade classification -- v5 RESNET-ONLY (KAGGLE edition, from scratch, no pretrained weights)
#
# RESNET-ONLY VARIANT: identical to the v5 notebook except that only the ResNet architecture is trained.
# In the 12-model v5 run ResNet had the best validation kappa (0.81 vs DenseNet 0.77, MixedKernelNet 0.69) and the
# validation-selected final ensemble was the 4 ResNet seeds anyway. Only change: MODELS = {"d": ResNet}.
# Expected time on a Kaggle T4: CleanLab ~50 min + SSL ~7 min + 4 seeds x ~26 min = about 2.7 h.
#
# v4 result to beat (same 4,008-image test set, same 5 classes, nothing pretrained):
#   raw ensemble   acc 54.47%  weighted-F1 0.464  macro-F1 0.482  kappa 0.625
#   bias-tuned     acc 55.31%  weighted-F1 0.536  macro-F1 0.548  kappa 0.681   (G1 F1 0.213)
#
# WHAT v5 CHANGES (each change targets something visible in the v4 logs):
#   1. EMA of the weights (decay 0.998). v4 val kappa jumped +-0.1 between epochs, so "best epoch" was
#      partly luck. Checkpoints are now picked on the smoothed EMA model.
#   2. Deeper ResNet / DenseNet. v4's ResNet downsampled only 4x (DenseNet 8x) and had the weakest
#      receptive field; MixedKernelNet (16x) was the best model. ResNet now has 4 stages (/16, ~5M params),
#      DenseNet gets a 3rd dense block (/16).
#   3. Ordinal soft labels instead of uniform label smoothing: a G2 image puts its smoothing mass on
#      G1/G3 first, not on G4. Focal weight now uses the true-class probability.
#   4. Stronger regularisation (train loss 0.57 vs val loss 1.13 in v4 = overfitting): gamma/contrast
#      jitter, light noise, random erasing, and real AdamW weight decay (no decay on BN/bias).
#   5. 3-epoch LR warm-up + per-step cosine (v4 sat at kappa 0 for ~10 epochs in the CleanLab probes),
#      80 fine-tune epochs instead of 50, 4 seeds per architecture (12 models).
#   6. Extra decoder: expected-grade thresholds tuned on val (reported next to raw and bias-tuned).
#   Not changed on purpose: 5 classes, from scratch, test set, CleanLab downweighting, rotation SSL.
#
# HOW TO RUN ON KAGGLE
#   1. New notebook -> "Add Input" -> search "knee osteoarthritis dataset with severity" (shashwatwork).
#   2. Settings -> Accelerator: GPU T4 x2 (or P100). Internet ON is only needed if cleanlab/onnx are
#      missing (the script installs them itself; without internet it falls back safely).
#   3. Paste this WHOLE file into ONE cell. Set QUICK_TEST = True first (about 3-5 minutes) to check
#      everything works, then set it back to False.
#   4. For the real run use  Save Version -> "Save & Run All (Commit)"  with the GPU on. A committed run
#      keeps going with the browser closed and keeps /kaggle/working as the notebook Output.
#      (An interactive session loses /kaggle/working files when it ends.)
#
# Kaggle-specific changes versus the local script:
#   * dataset folder is auto-detected under /kaggle/input; artifacts go to /kaggle/working/artifacts_v5
#   * T4/P100 have no bf16 -> uses fp16 autocast + GradScaler (checked by a self-test; falls back to fp32)
#   * one log line for EVERY epoch + a per-batch tqdm bar + the OVERALL bar with ETA
#   * models are trained seed-major (c,d,e seed1 -> c,d,e seed2 -> ...) and a TIME_BUDGET_H guard stops
#     cleanly before Kaggle's 12 h limit, then reports with the models finished so far
#   * cleanlab / onnx are auto-installed; if there is no internet a built-in fallback is used
#   * result plots are displayed inline at the end
#
# What is different from v3 (Kaggle):
#   BUG FIX   ColorJitter used to run on already-normalised [-1,1] pixels and clamped every pixel
#             darker than mid-gray to a constant (training images only). Augmentation now runs in
#             [0,1] space, on the GPU, and normalisation happens afterwards.
#   HYGIENE   ResBlock: add THEN ReLU. DenseNet: BN-ReLU in transitions + final BN-ReLU before GAP.
#             No conv bias before BatchNorm. BatchNorm1d in the classifier head. Kaiming init.
#   SPEED     whole dataset lives on the GPU as uint8; no DataLoader workers; bf16 autocast;
#             channels_last. (Windows-safe: no multiprocessing.)
#   SAFETY    every stage is saved to ART_DIR and skipped on re-run (resume after sleep/crash),
#             one global progress bar with ETA, ONNX export for all 9 models at the end.
#   REPORT    raw ensemble + per-class-bias-tuned ensemble (bias tuned on VAL only, then scored on
#             test), per-model test metrics, plots.
#
# Kept from v3: CleanLab OOF with DOWNWEIGHTING + per-class caps, rotation-prediction pretraining,
# focal loss, ramped ordinal term, kappa-based checkpointing, flip-TTA, 3 archs x 3 seeds.
# ==========================================================================================
import os, sys, json, math, copy, random, time, shutil, warnings, contextlib, subprocess, importlib
from pathlib import Path
from collections import Counter
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(line_buffering=True)      # Kaggle commit logs show lines immediately
except Exception:
    pass


def ensure_pkg(import_name, pip_name=None):
    """Import a package; if missing try a quiet pip install; return True/False (never raises)."""
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        pass
    try:
        print(f"installing {pip_name or import_name} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "1", "--timeout", "15",
                        pip_name or import_name], check=True, capture_output=True, timeout=240)
        importlib.invalidate_caches()
        importlib.import_module(import_name)
        return True
    except Exception as e:
        print(f"  could not install {pip_name or import_name} ({type(e).__name__}); a built-in fallback will be used.")
        return False


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from tqdm.auto import tqdm

# ============================== CONFIG (edit this block) ==================================
ON_KAGGLE = Path("/kaggle/working").exists()
DATA_DIR = None      # None = auto-detect. Or paste the exact folder that contains train/ test/ val/ auto_test/
DEFAULT_DATA = "/kaggle/input/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity"
BASE = None          # filled in by find_dataset() -- do not edit
ART_DIR = Path("/kaggle/working/artifacts_v5") if ON_KAGGLE else Path("artifacts_v5")
RESUME_FROM = None   # optional: folder of a previous v5 run's artifacts_v5 (added as a Kaggle input) to continue from
REUSE_WEIGHTS = None # optional: path to the v4 run's sample_weights.npy (skips ~45 min of CleanLab and keeps the exact
                     # same downweighted images as v4, so v4 vs v5 differ only in the model/training changes)
QUICK_TEST = False   # True = tiny end-to-end smoke run (a few minutes). DO THIS FIRST.
ALLOW_CPU = False    # leave False: refuse to start a multi-hour run without a working GPU
TIME_BUDGET_H = 11.0 # stop starting new models when this many hours of this session are used (Kaggle limit 12 h)
CACHE_DATA = False   # True = also save the decoded images as a ~500 MB .npz (not needed on Kaggle)

NC = 5
IMG = 224
BS = 64              # lower to 32 if you ever hit "CUDA out of memory" on 8 GB
LR = 1e-3
WD = 2e-2            # AdamW decoupled decay (applied to conv/linear weights only, not BN/bias). v4 used 1e-4 = almost none
WARMUP_EPOCHS = 3    # linear LR warm-up, then cosine to 0 (stepped per batch)
EMA_DECAY = 0.998    # weight EMA; ~500 steps (~6 epochs) horizon. Checkpoints are chosen on the EMA model
SEED = 42
SPLIT_VAL = 0.15
OOF_FOLDS = 5
OOF_EPOCHS = 35
SSL_EPOCHS = 15
EP_FT = 80
SEEDS_PER_ARCH = 4      # ResNet only: 4 seeds = 4 models (the validation-selected ensemble of the 12-model run was these 4)
DOWNWEIGHT_FACTOR = 0.30
MAX_FLAG_FRAC_SMALL = 0.10
MAX_FLAG_FRAC_LARGE = 0.30
MIN_CLASS_FOR_FULL_CAP = 500
FOCAL_GAMMA = 2.0
ORD_SMOOTH = 0.15    # soft-label mass spread to NEIGHBOURING grades (exp(-|k-y|) weights), replaces uniform smoothing
AUG_ERASE_P = 0.25   # probability of one random-erasing box per training image (side 10-30%)
ORD_LAMBDA_MAX = 0.05
ORD_WARMUP = 15
USE_AMP = True       # mixed precision: bf16 on Ampere+, fp16+GradScaler on T4/P100. False = plain fp32 (slower)
TUNE_OBJECTIVE = "macro_f1"   # what the per-class bias is tuned for on VAL: "macro_f1" or "kappa"
QUICK_N_TRAIN, QUICK_N_TEST = 480, 480

if QUICK_TEST:
    OOF_FOLDS, OOF_EPOCHS, SSL_EPOCHS, EP_FT, SEEDS_PER_ARCH = 2, 1, 1, 2, 1
    ART_DIR = Path(str(ART_DIR) + "_quicktest")
# ==========================================================================================

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_MODE = None                              # decided (and self-tested) in preflight(): "bf16", "fp16" or None
CL = DEV.type == "cuda"                      # channels_last only helps on GPU
CLASS_NAMES = ["Healthy", "Doubtful", "Minimal", "Moderate", "Severe"]
V_OLD = {  # your earlier runs, for the comparison chart
    "v1": {"acc": 0.4613, "f1w": 0.3165, "kappa": 0.4160},
    "v2": {"acc": 0.3114, "f1w": 0.2851, "kappa": 0.4597},
    "v3": {"acc": 0.5100, "f1w": 0.4482, "kappa": 0.5794},
    "v4 raw": {"acc": 0.5447, "f1w": 0.4643, "kappa": 0.6250},
    "v4 tuned": {"acc": 0.5531, "f1w": 0.5361, "kappa": 0.6812},
}

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def amp_ctx():
    if AMP_MODE == "bf16":
        return torch.autocast(device_type=DEV.type, dtype=torch.bfloat16)
    if AMP_MODE == "fp16":
        return torch.autocast(device_type=DEV.type, dtype=torch.float16)
    return contextlib.nullcontext()


def make_scaler():
    """GradScaler is only needed for fp16 (bf16 has fp32's exponent range)."""
    if AMP_MODE != "fp16":
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:
        return torch.cuda.amp.GradScaler()


def opt_step(loss, opt, params, scaler):
    """backward + gradient clipping (5.0) + optimizer step, with fp16 loss-scaling when needed."""
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)                                 # clip real gradients, not scaled ones
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()


def _amp_selftest(mode):
    """One tiny forward+backward+optimizer step in the given precision mode. True if it works and is finite."""
    global AMP_MODE
    old = AMP_MODE
    AMP_MODE = mode
    try:
        conv, lin = nn.Conv2d(3, 8, 3).to(DEV), nn.Linear(8, 5).to(DEV)
        params = list(conv.parameters()) + list(lin.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3)
        sc = make_scaler()
        x = torch.randn(8, 3, 64, 64, device=DEV)
        with amp_ctx():
            out = lin(conv(x).mean((2, 3)))
        loss = F.cross_entropy(out.float(), torch.zeros(8, dtype=torch.long, device=DEV))
        opt.zero_grad(set_to_none=True)
        opt_step(loss, opt, params, sc)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        return bool(torch.isfinite(loss).item())
    except Exception as e:
        print(f"  precision self-test '{mode}' failed: {type(e).__name__}: {str(e)[:120]}")
        return False
    finally:
        AMP_MODE = old


# ----------------------------------- dataset location --------------------------------------
def _is_dataset_root(d):
    return all((d / s).is_dir() for s in ("train", "test", "val"))


def find_dataset():
    for c in ([Path(DATA_DIR)] if DATA_DIR else []) + [Path(DEFAULT_DATA)]:
        if _is_dataset_root(c):
            return c
    root = Path("/kaggle/input")
    if root.is_dir():
        for dirpath, dirnames, _ in os.walk(root):
            d = Path(dirpath)
            if len(d.relative_to(root).parts) > 5:
                dirnames[:] = []
                continue
            if _is_dataset_root(d):
                return d
        tops = sorted(p.name for p in root.iterdir())
        raise FileNotFoundError(
            "Could not find the dataset (a folder containing train/, test/ and val/) under /kaggle/input.\n"
            f"/kaggle/input currently contains: {tops}\n"
            "Fix: use 'Add Input' on the right and add 'Knee Osteoarthritis Dataset with Severity' (shashwatwork), "
            "or set DATA_DIR at the top of the script to the exact folder.")
    raise FileNotFoundError("Dataset not found. Set DATA_DIR at the top of the script to the folder that contains "
                            "train/ test/ val/ (and auto_test/).")


# ----------------------------------- preflight ---------------------------------------------
def preflight():
    global BASE, AMP_MODE
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuda available: {torch.cuda.is_available()}")
    AMP_MODE = None
    if DEV.type == "cuda":
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"GPU: {name} | compute capability {cap[0]}.{cap[1]} | {total:.1f} GB VRAM | GPUs visible: {torch.cuda.device_count()} (using GPU 0)")
        if not _amp_selftest(None):                          # proves the installed PyTorch really has kernels for this GPU
            raise RuntimeError(
                "GPU kernel test FAILED (see message above). On Kaggle: Settings -> Accelerator -> choose 'GPU T4 x2' "
                "(the P100 can be incompatible with newer PyTorch builds), then restart the session and run again.\n"
                "On a local RTX 50-series card install PyTorch with CUDA 12.8+.")
        print("GPU kernel test (fp32): OK")
        if USE_AMP:
            for mode in (["bf16"] if cap[0] >= 8 else []) + ["fp16"]:
                if _amp_selftest(mode):
                    AMP_MODE = mode
                    break
        print(f"mixed precision: {AMP_MODE or 'OFF (fp32)'}")
    elif not ALLOW_CPU:
        raise RuntimeError("No GPU found. On Kaggle: Settings -> Accelerator -> GPU T4 x2, then restart the session. "
                           "(Set ALLOW_CPU = True only for a tiny QUICK_TEST.)")
    else:
        print("WARNING: running on CPU (ALLOW_CPU=True) -- only sensible for QUICK_TEST.")
    BASE = find_dataset()
    for sp in ["train", "test", "val"]:
        for c in range(NC):
            if not (BASE / sp / str(c)).is_dir():
                have = sorted(p.name for p in (BASE / sp).iterdir())[:10]
                raise FileNotFoundError(f"Expected class folder {BASE / sp / str(c)} but {BASE / sp} contains: {have}")
    if not (BASE / "auto_test").is_dir():
        print("NOTE: no auto_test/ folder in this dataset copy -> test set = test + val only.")
    print(f"Dataset folder OK: {BASE}")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    if RESUME_FROM and Path(RESUME_FROM).is_dir() and not QUICK_TEST:
        n = 0
        for f in Path(RESUME_FROM).iterdir():
            if f.is_file() and not (ART_DIR / f.name).exists():
                shutil.copy2(f, ART_DIR / f.name); n += 1
        print(f"RESUME_FROM: copied {n} saved files from {RESUME_FROM}")


# ------------------------------------- data ------------------------------------------------
def _resample():
    return Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def read_split(split):
    items = []
    for c in range(NC):
        files = sorted(p for p in (BASE / split / str(c)).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if QUICK_TEST:
            files = files[:120]                              # smoke test: don't read the whole dataset
        items += [(p, c) for p in files]
    xs, ys, bad = [], [], 0
    for p, c in tqdm(items, desc=f"loading {split:9s}", unit="img", leave=True):
        try:
            im = Image.open(p)
            if len(xs) < 20 and im.mode == "RGB":   # one-off sanity check: are the 3 channels identical?
                a = np.asarray(im)
                if np.abs(a[..., 0].astype(int) - a[..., 1].astype(int)).max() > 2:
                    print(f"WARNING: {p.name} has non-identical colour channels; converting to grayscale changes it.")
            im = im.convert("L").resize((IMG, IMG), _resample())
            xs.append(np.asarray(im, dtype=np.uint8))
            ys.append(c)
        except Exception as e:                               # one corrupt file must not kill a multi-hour run
            bad += 1
            print(f"  skipped unreadable image {p.name}: {type(e).__name__}")
    if not xs:
        raise RuntimeError(f"No images could be read from {BASE / split}")
    if bad:
        print(f"  {split}: skipped {bad} unreadable images")
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_data():
    cache = ART_DIR / "data_u8.npz"
    if CACHE_DATA and cache.exists() and not QUICK_TEST:
        z = np.load(cache)
        print(f"loaded cached data: train {z['train_x'].shape}, test {z['test_x'].shape}")
        return z["train_x"], z["train_y"], z["test_x"], z["test_y"]
    print("reading images from disk (about 2-3 minutes) ...")
    trx, try_ = read_split("train")
    parts = [read_split(s) for s in ("test", "auto_test", "val") if (BASE / s).is_dir()]   # same test composition as v3
    tex = np.concatenate([p[0] for p in parts]); tey = np.concatenate([p[1] for p in parts])
    if QUICK_TEST:
        from sklearn.model_selection import train_test_split
        if len(trx) > QUICK_N_TRAIN:
            _, trx, _, try_ = train_test_split(trx, try_, test_size=QUICK_N_TRAIN, stratify=try_, random_state=SEED)
        if len(tex) > QUICK_N_TEST:
            _, tex, _, tey = train_test_split(tex, tey, test_size=QUICK_N_TEST, stratify=tey, random_state=SEED)
    elif CACHE_DATA:
        np.savez(cache, train_x=trx, train_y=try_, test_x=tex, test_y=tey)
    print(f"train {trx.shape}, test {tex.shape}")
    return trx, try_, tex, tey


def to_gpu(a_u8):                      # (N,H,W) uint8 numpy -> (N,1,H,W) uint8 on device
    return torch.from_numpy(a_u8).to(DEV).unsqueeze(1)


# --------------------------------- GPU augmentation ----------------------------------------
def gpu_augment(x):
    """x: (B,1,H,W) float in [0,1]. Rotation +-15 deg, translation +-10%, zoom 0.85-1.15,
    horizontal flip p=0.5, gamma 0.74-1.35, brightness/contrast +-20%, noise up to 0.03, random erasing.
    Everything is done in [0,1] space (v3 clamped all dark pixels because it did this after normalisation)."""
    B, dev = x.size(0), x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(15)
    sc = 0.85 + torch.rand(B, device=dev) * 0.30
    tx = (torch.rand(B, device=dev) * 2 - 1) * 0.2          # 10% of the width = 0.2 in [-1,1] coordinates
    ty = (torch.rand(B, device=dev) * 2 - 1) * 0.2
    flip = 1 - 2 * (torch.rand(B, device=dev) < 0.5).float()   # draw < 0.5 -> -1 (mirror), else +1
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos * flip / sc; theta[:, 0, 1] = -sin / sc; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin * flip / sc; theta[:, 1, 1] = cos / sc;  theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.3)      # gamma 0.74-1.35 (X-ray exposure differences)
    x = x.clamp_min(1e-4) ** g
    b = 0.8 + torch.rand(B, 1, 1, 1, device=dev) * 0.4
    x = (x * b).clamp(0, 1)
    c = 0.8 + torch.rand(B, 1, 1, 1, device=dev) * 0.4
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * c + m).clamp(0, 1)
    x = (x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.03)).clamp(0, 1)   # light sensor noise
    if AUG_ERASE_P > 0:                                                    # random erasing: one box, side 10-30 %
        H, W = x.shape[-2:]
        eh = (0.10 + 0.20 * torch.rand(B, device=dev)) * H
        ew = (0.10 + 0.20 * torch.rand(B, device=dev)) * W
        cy, cx = torch.rand(B, device=dev) * H, torch.rand(B, device=dev) * W
        ys = torch.arange(H, device=dev).view(1, H, 1).float()
        xs = torch.arange(W, device=dev).view(1, 1, W).float()
        box = ((ys - cy.view(B, 1, 1)).abs() < eh.view(B, 1, 1) / 2) & ((xs - cx.view(B, 1, 1)).abs() < ew.view(B, 1, 1) / 2)
        box = box & (torch.rand(B, device=dev) < AUG_ERASE_P).view(B, 1, 1)
        x = torch.where(box.unsqueeze(1), x.mean(dim=(1, 2, 3), keepdim=True).expand_as(x), x)
    return x


def prep_batch(xu8, augment):
    x = xu8.float().div(255.0)
    if augment:
        x = gpu_augment(x)
    x = (x - 0.5) / 0.5                                      # normalise AFTER augmentation
    x = x.expand(-1, 3, -1, -1)
    return x.contiguous(memory_format=torch.channels_last) if CL else x


def iterate(X, y, w, bs, shuffle):
    n = X.size(0)
    idx = torch.randperm(n, device=X.device) if shuffle else torch.arange(n, device=X.device)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        if shuffle and j.numel() < 8:                        # BatchNorm needs more than a couple of samples
            continue
        yield X[j], y[j], (w[j] if w is not None else None)


# ------------------------------------- models ----------------------------------------------
def make_head(in_dim):
    return nn.Sequential(nn.Linear(in_dim, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(),
                         nn.Dropout(0.4), nn.Linear(256, NC))


class MixedKernelNet(nn.Module):
    FEAT_DIM = 256
    def __init__(self):
        super().__init__()
        def blk(ci, co, k):
            return nn.Sequential(nn.Conv2d(ci, co, k, padding=k // 2, bias=False), nn.BatchNorm2d(co),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.block1, self.block2 = blk(3, 64, 3), blk(64, 128, 5)
        self.block3, self.block4 = blk(128, 128, 3), blk(128, 256, 5)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = make_head(256)
    def extract_features(self, x):
        return self.pool(self.block4(self.block3(self.block2(self.block1(x)))))
    def forward(self, x):
        return self.classifier(self.extract_features(x))


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(c)
    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)                                 # add THEN activate (standard residual block)


def down(ci, co):                                            # stride-2 3x3 conv-BN-ReLU (downsampling between stages)
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(co), nn.ReLU())


class ResNet(nn.Module):
    """v5: four stages (64/128/256/256 channels, overall /16, ~5 M params). v4 had two stages and only /4."""
    FEAT_DIM = 256
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.stage1 = nn.Sequential(ResBlock(64), ResBlock(64))                              # 112x112
        self.stage2 = nn.Sequential(down(64, 128), ResBlock(128), ResBlock(128))             # 56x56
        self.stage3 = nn.Sequential(down(128, 256), ResBlock(256), ResBlock(256))           # 28x28
        self.stage4 = nn.Sequential(down(256, 256), ResBlock(256))                           # 14x14
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = make_head(256)
    def extract_features(self, x):
        return self.pool(self.stage4(self.stage3(self.stage2(self.stage1(self.entry(x))))))
    def forward(self, x):
        return self.classifier(self.extract_features(x))


class DenseBlock(nn.Module):
    def __init__(self, in_c, growth=16, n_layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.Sequential(nn.BatchNorm2d(in_c), nn.ReLU(), nn.Conv2d(in_c, growth, 3, padding=1, bias=False)))
            in_c += growth
        self.out_c = in_c
    def forward(self, x):
        for layer in self.layers:
            x = torch.cat([x, layer(x)], dim=1)
        return x


def transition(cin, cout):
    return nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False), nn.AvgPool2d(2))


class DenseNet(nn.Module):
    FEAT_DIM = 192
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.db1 = DenseBlock(32); self.t1 = transition(self.db1.out_c, 64)      # 112 -> 56
        self.db2 = DenseBlock(64); self.t2 = transition(self.db2.out_c, 128)     # 56 -> 28
        self.db3 = DenseBlock(128); self.t3 = transition(self.db3.out_c, 192)    # 28 -> 14   (v5: third dense block)
        self.final = nn.Sequential(nn.BatchNorm2d(192), nn.ReLU())
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = make_head(192)
    def extract_features(self, x):
        x = self.t3(self.db3(self.t2(self.db2(self.t1(self.db1(self.entry(x)))))))
        return self.pool(self.final(x))
    def forward(self, x):
        return self.classifier(self.extract_features(x))


MODELS = {"d": ResNet}          # RESNET-ONLY (v5 had {"c": MixedKernelNet, "d": ResNet, "e": DenseNet})
ARCH_NAMES = {"c": "MixedKernelNet", "d": "ResNet", "e": "DenseNet"}


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def build_model(cls):
    m = cls()
    m.apply(init_weights)
    m.classifier[-1].reset_parameters()                      # output layer keeps PyTorch's default (small) init
    return m


def to_dev(m):
    m = m.to(DEV)
    return m.to(memory_format=torch.channels_last) if CL else m


# ------------------------------------- losses / predict ------------------------------------
def soft_targets(y):
    """(B,) grades -> (B,NC) soft labels: 1-ORD_SMOOTH on the true grade, ORD_SMOOTH spread over the OTHER grades
    with weights exp(-|k-y|), so the neighbouring grades get most of it."""
    ks = torch.arange(NC, device=y.device, dtype=torch.float32).view(1, -1)
    d = (ks - y.float().view(-1, 1)).abs()
    nb = torch.exp(-d) * (d > 0).float()
    nb = nb / nb.sum(1, keepdim=True)
    return (1 - ORD_SMOOTH) * F.one_hot(y, NC).float() + ORD_SMOOTH * nb


def focal_loss(logits, targets, class_w):
    logp = F.log_softmax(logits, dim=1)
    ce = -(soft_targets(targets) * logp).sum(1)                       # cross-entropy against the soft labels
    pt = logp.gather(1, targets.view(-1, 1)).squeeze(1).exp()        # probability given to the TRUE grade
    out = ((1 - pt).clamp_min(0) ** FOCAL_GAMMA) * ce
    return out * class_w[targets] if class_w is not None else out


@torch.no_grad()
def predict_probs(model, Xu8, tta, bs=256):
    model.eval()
    outs = []
    for i in range(0, Xu8.size(0), bs):
        xb = Xu8[i:i + bs]
        with amp_ctx():
            p = model(prep_batch(xb, False)).float().softmax(1)
            if tta:
                p = (p + model(prep_batch(xb.flip(-1), False)).float().softmax(1)) / 2
        outs.append(p.cpu())
    return torch.cat(outs).numpy()


# ------------------------------------ SSL pretraining --------------------------------------
def pretrain_rotation(cls, Xu8, epochs, tag, master):
    model = to_dev(build_model(cls))
    rot_head = nn.Linear(cls.FEAT_DIM, 4).to(DEV)
    opt = make_opt([model, rot_head])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = make_scaler()
    model_params = list(model.parameters())
    n = Xu8.size(0)
    n_batches = math.ceil(n / BS)
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        loss_sum, correct, seen = torch.zeros((), device=DEV), torch.zeros((), device=DEV), 0
        idx = torch.randperm(n, device=DEV)
        bar = tqdm(total=n_batches, desc=f"[{tag}-SSL] ep {epoch:2d}/{epochs}", unit="batch", leave=False,
                   mininterval=2.0, dynamic_ncols=True)
        for i in range(0, n, BS):
            j = idx[i:i + BS]
            if j.numel() < 8:
                continue
            x = Xu8[j].float().div(255.0)
            k = torch.randint(0, 4, (x.size(0),), device=DEV)
            xr = x.clone()
            for kk in (1, 2, 3):
                m = k == kk
                if m.any():
                    xr[m] = torch.rot90(x[m], kk, dims=(2, 3))
            xr = ((xr - 0.5) / 0.5).expand(-1, 3, -1, -1)
            if CL:
                xr = xr.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = rot_head(model.extract_features(xr))
            logits = logits.float()
            loss = F.cross_entropy(logits, k)
            opt_step(loss, opt, model_params, scaler)
            loss_sum += loss.detach() * j.numel(); correct += (logits.argmax(1) == k).sum(); seen += j.numel()
            bar.update(1)
        bar.close()
        sched.step()
        master.update(1)
        master.set_postfix_str(f"{tag} SSL ep{epoch}/{epochs}")
        tqdm.write(f"  [{tag}-SSL] ep {epoch:2d}/{epochs} | loss {loss_sum.item()/max(seen,1):.4f} | "
                   f"rotation acc {correct.item()/max(seen,1):.4f} | {time.time()-t_ep:5.1f}s")
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("classifier")}


# ------------------------------------- supervised training ---------------------------------
def make_opt(modules):
    """AdamW with decoupled weight decay on conv/linear weights only (not on BatchNorm or biases)."""
    decay, no_decay = [], []
    for m in modules:
        for p in m.parameters():
            (decay if p.ndim > 1 else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}], lr=LR)


class WeightEMA:
    """Exponential moving average of ALL float tensors (weights + BatchNorm running stats). The EMA copy is what
    gets evaluated and checkpointed: it is much less noisy than the raw weights between epochs."""
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0
        self.e = [t for t in self.model.state_dict().values() if t.is_floating_point()]
        self.m = [t for t in model.state_dict().values() if t.is_floating_point()]   # share storage with live params

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))                     # fast start, then EMA_DECAY
        torch._foreach_mul_(self.e, d)
        torch._foreach_add_(self.e, self.m, alpha=1 - d)


@torch.no_grad()
def evaluate(model, Xva, yva, yva_np):
    model.eval()
    vl, vb, preds = torch.zeros((), device=DEV), 0, []
    for xb, yb, _ in iterate(Xva, yva, None, 256, False):
        with amp_ctx():
            lo = model(prep_batch(xb, False))
        lo = lo.float()
        vl += F.cross_entropy(lo, yb); vb += 1
        preds.append(lo.argmax(1))
    preds = torch.cat(preds).cpu().numpy()
    kap = float(cohen_kappa_score(yva_np, preds, weights="quadratic"))
    return vl.item() / max(vb, 1), float(accuracy_score(yva_np, preds)), (kap if np.isfinite(kap) else 0.0)


def train_model(model, Xtr, ytr, wtr, Xva, yva, epochs, tag, class_w, master):
    model = to_dev(model)
    opt = make_opt([model])
    n_batches = math.ceil(Xtr.size(0) / BS)
    total_steps = epochs * n_batches
    warm = max(1, min(WARMUP_EPOCHS * n_batches, total_steps // 4))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    ema = WeightEMA(model, EMA_DECAY)
    scaler = make_scaler()
    model_params = list(model.parameters())
    grades = torch.arange(NC, device=DEV, dtype=torch.float32)
    best_k, best_state = -1.0, None
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_kappa": [], "raw_val_kappa": []}
    yva_np = yva.cpu().numpy()
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        lr_now = opt.param_groups[0]["lr"]
        ord_l = ORD_LAMBDA_MAX * min(1.0, epoch / max(1, ORD_WARMUP))
        model.train()
        tl, nb = torch.zeros((), device=DEV), 0
        bar = tqdm(total=n_batches, desc=f"[{tag}] ep {epoch:2d}/{epochs}", unit="batch", leave=False,
                   mininterval=2.0, dynamic_ncols=True)
        for xb, yb, wb in iterate(Xtr, ytr, wtr, BS, True):
            wb = torch.ones(yb.size(0), device=DEV) if wb is None else wb
            xin = prep_batch(xb, True)                       # augmentation runs in fp32, outside autocast
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = model(xin)
            logits = logits.float()
            per = focal_loss(logits, yb, class_w)
            ce = (per * wb).sum() / wb.sum().clamp_min(1e-8)
            exp_grade = (logits.softmax(1) * grades).sum(1)
            loss = ce + ord_l * F.mse_loss(exp_grade, yb.float())
            opt_step(loss, opt, model_params, scaler)
            sched.step()
            ema.update()
            tl += loss.detach(); nb += 1
            bar.update(1)
            if nb % 10 == 0:
                bar.set_postfix(loss=f"{tl.item() / nb:.4f}")
        bar.close()

        _, _, raw_kap = evaluate(model, Xva, yva, yva_np)                  # live weights (for information only)
        v_loss, v_acc, v_kap = evaluate(ema.model, Xva, yva, yva_np)       # EMA weights: used for checkpointing
        t_loss = tl.item() / max(nb, 1)
        hist["train_loss"].append(t_loss); hist["val_loss"].append(v_loss)
        hist["val_acc"].append(v_acc); hist["val_kappa"].append(v_kap); hist["raw_val_kappa"].append(raw_kap)
        star = ""
        if v_kap > best_k:
            best_k, star = v_kap, " *best*"
            best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
        master.update(1)
        master.set_postfix_str(f"{tag} ep{epoch}/{epochs} ema_kappa {v_kap:.3f} best {best_k:.3f}")
        tqdm.write(f"  [{tag}] ep {epoch:2d}/{epochs} | train {t_loss:.4f} | val_loss {v_loss:.4f} | val_acc {v_acc:.4f} "
                   f"| kappa(EMA) {v_kap:.4f} raw {raw_kap:.4f} | best {best_k:.4f} | lr {lr_now:.1e} | "
                   f"{time.time() - t_ep:5.1f}s{star}")
    if best_state is None:                                   # cannot happen (best_k starts at -1), but never crash a long run
        best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
    model.load_state_dict(best_state)                        # the returned model carries the best EMA weights
    tqdm.write(f"  [{tag}] done in {(time.time() - t_start) / 60:.1f} min | best val kappa (EMA) {best_k:.4f}")
    return model, hist, best_k, best_state


# ----------------------------------------- CleanLab ----------------------------------------
def fallback_label_issues(y, oof):
    """Used only if the cleanlab package cannot be installed (no internet). Same idea as confident learning:
    flag a sample when its given label is less likely than that class's average self-confidence AND the model's
    top prediction disagrees with the label; rank most-suspicious first."""
    self_conf = oof[np.arange(len(y)), y]
    thr = np.array([self_conf[y == c].mean() if (y == c).any() else 0.5 for c in range(NC)])
    flagged = np.where((self_conf < thr[y]) & (oof.argmax(1) != y))[0]
    return flagged[np.argsort(self_conf[flagged])]


def get_label_issues(y, oof):
    if ensure_pkg("cleanlab"):
        try:
            from cleanlab.filter import find_label_issues
            return find_label_issues(labels=y, pred_probs=oof, return_indices_ranked_by="self_confidence")
        except Exception as e:
            print(f"  cleanlab call failed ({type(e).__name__}: {str(e)[:100]}) -> using built-in fallback")
    return fallback_label_issues(y, oof)


def run_cleanlab(Xtr, ytr_t, master):
    y = ytr_t.cpu().numpy()
    skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), NC), dtype=np.float32)
    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        set_seed(SEED + 100 + fold)
        tr_t, va_t = torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)
        tqdm.write(f"\n  OOF fold {fold+1}/{OOF_FOLDS} ({len(tr)} train / {len(va)} val)")
        model, _, _, _ = train_model(build_model(ResNet), Xtr[tr_t], ytr_t[tr_t], None, Xtr[va_t], ytr_t[va_t],
                                     OOF_EPOCHS, f"OOF{fold+1}", None, master)
        oof[va] = predict_probs(model, Xtr[va_t], tta=False)
        del model
    ranked = get_label_issues(y, oof)
    counts = Counter(y.tolist())
    cap = {c: max(1, int(n * (MAX_FLAG_FRAC_SMALL if n < MIN_CLASS_FOR_FULL_CAP else MAX_FLAG_FRAC_LARGE)))
           for c, n in counts.items()}
    kept, used = [], Counter()
    for idx in ranked:                                       # most-likely-mislabelled first
        c = y[idx]
        if used[c] < cap[c]:
            kept.append(idx); used[c] += 1
    tqdm.write(f"\n  CleanLab raw flags: {len(ranked)}/{len(y)} ({len(ranked)/len(y):.1%}) | after per-class caps: "
               f"{len(kept)} ({len(kept)/len(y):.1%}) DOWNWEIGHTED to {DOWNWEIGHT_FACTOR}x, none removed | caps {cap}")
    sw = np.ones(len(y), dtype=np.float32)
    sw[np.array(kept, dtype=int)] = DOWNWEIGHT_FACTOR
    return sw, oof


# ----------------------------------------- reporting ---------------------------------------
def metrics_of(y, pred):
    return {"acc": float(accuracy_score(y, pred)), "f1w": float(f1_score(y, pred, average="weighted")),
            "f1m": float(f1_score(y, pred, average="macro")),
            "kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "f1_per_class": [float(v) for v in f1_score(y, pred, average=None, labels=list(range(NC)))],
            "cm": confusion_matrix(y, pred, labels=list(range(NC))).tolist()}


def show_metrics(title, m):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(f"Accuracy {m['acc']*100:.2f}% | weighted F1 {m['f1w']:.4f} | macro F1 {m['f1m']:.4f} | quad. kappa {m['kappa']:.4f}")
    print("Per-class F1: " + "  ".join(f"G{i} {f:.3f}" for i, f in enumerate(m["f1_per_class"])))
    cm = np.array(m["cm"])
    print("Confusion matrix (rows = true, cols = predicted):")
    for i in range(NC):
        print(f"  G{i}: [" + "  ".join(f"{cm[i, j]:4d}" for j in range(NC)) + "]")


def tune_bias(logp_val, y_val, objective):
    def score(b):
        pred = (logp_val + b).argmax(1)
        return (f1_score(y_val, pred, average="macro") if objective == "macro_f1"
                else cohen_kappa_score(y_val, pred, weights="quadratic"))
    b, best = np.zeros(NC), score(np.zeros(NC))
    for _ in range(3):
        for c in range(NC):
            for g in np.arange(-1.5, 1.51, 0.1):
                b2 = b.copy(); b2[c] = g
                s = score(b2)
                if s > best + 1e-9:
                    best, b = s, b2
    return b, best


def tune_thresholds(P_val, y_val, objective):
    """Alternative decoder: grade = number of thresholds the expected grade E=sum(k*p_k) exceeds. The 4 thresholds are
    tuned on VAL only (coordinate ascent), then applied unchanged to test."""
    E = (P_val * np.arange(NC)).sum(1)
    def score(th):
        pred = np.digitize(E, th)
        return (f1_score(y_val, pred, average="macro") if objective == "macro_f1"
                else cohen_kappa_score(y_val, pred, weights="quadratic"))
    th = np.array([0.5, 1.5, 2.5, 3.5]); best = score(th)
    for _ in range(3):
        for i in range(4):
            lo = th[i - 1] + 0.02 if i > 0 else -0.5
            hi = th[i + 1] - 0.02 if i < 3 else 4.5
            for g in np.arange(max(lo, th[i] - 0.6), min(hi, th[i] + 0.6) + 1e-9, 0.02):
                t2 = th.copy(); t2[i] = g
                sc = score(t2)
                if sc > best + 1e-9:
                    best, th = sc, t2
    return th, best


def plot_confusion(cm, title, fname):
    cm = np.array(cm); pct = cm / cm.sum(1, keepdims=True).clip(min=1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(14, 6)); fig.suptitle(title)
    for ax, data, fmt, t in [(axes[0], cm, "d", "counts"), (axes[1], pct, ".1f", "row %")]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(NC)); ax.set_yticks(range(NC))
        ax.set_xticklabels([f"G{i}" for i in range(NC)]); ax.set_yticklabels([f"G{i}\n{CLASS_NAMES[i]}" for i in range(NC)])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(t)
        for i in range(NC):
            for j in range(NC):
                v = data[i, j]
                ax.text(j, i, f"{v:{fmt}}" + ("%" if fmt == ".1f" else ""), ha="center", va="center",
                        color="white" if v > data.max() / 2 else "black", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(ART_DIR / fname, dpi=150, bbox_inches="tight"); plt.close()


def plot_per_class(y, pred, title, fname):
    p = precision_score(y, pred, average=None, labels=list(range(NC)), zero_division=0)
    r = recall_score(y, pred, average=None, labels=list(range(NC)), zero_division=0)
    f = f1_score(y, pred, average=None, labels=list(range(NC)), zero_division=0)
    x, w = np.arange(NC), 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for off, vals, lab, col in [(-w, p, "Precision", "#4472C4"), (0, r, "Recall", "#ED7D31"), (w, f, "F1", "#70AD47")]:
        bars = ax.bar(x + off, vals, w, label=lab, color=col)
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"G{i}\n{CLASS_NAMES[i]}" for i in range(NC)])
    ax.set_ylim(0, 1.05); ax.set_title(title); ax.legend()
    plt.tight_layout(); plt.savefig(ART_DIR / fname, dpi=150, bbox_inches="tight"); plt.close()


def plot_curves(hists):
    n = len(hists); cols = 3; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.8 * rows)); axes = np.array(axes).reshape(-1)
    for ax, (tag, h) in zip(axes, sorted(hists.items())):
        ax.plot(h["train_loss"], label="train loss"); ax.plot(h["val_loss"], label="val loss")
        a2 = ax.twinx(); a2.plot(h["val_kappa"], color="purple", ls="--", label="val kappa")
        ax.set_title(f"{tag} ({ARCH_NAMES[tag[0]]})"); ax.set_xlabel("epoch"); ax.legend(loc="upper left", fontsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(ART_DIR / "training_curves_v5.png", dpi=150); plt.close()


def plot_versions(raw, tuned):
    rows = dict(V_OLD); rows["v5 raw"] = raw; rows["v5 tuned"] = tuned
    keys = [("acc", "Accuracy"), ("f1w", "Weighted F1"), ("kappa", "Quad. kappa")]
    cols = ["#B00020", "#B8860B", "#4472C4", "#8FA9D6", "#5B7DB8", "#2E7D32", "#1B5E20"]
    x, w = np.arange(len(keys)), 0.12
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, (name, m) in enumerate(rows.items()):
        bars = ax.bar(x + (i - 3) * w, [m[k] for k, _ in keys], w, label=name, color=cols[i])
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys]); ax.set_ylim(0, 1); ax.legend(); ax.set_title("All versions")
    plt.tight_layout(); plt.savefig(ART_DIR / "version_comparison_v5.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_predictions(test_x, y, pred, probs):
    fig, axes = plt.subplots(NC, 3, figsize=(12, NC * 3.5)); rng = np.random.RandomState(SEED)
    fig.suptitle("Test samples: true vs predicted (v5 ensemble, raw)", y=1.01)
    for c in range(NC):
        idx = np.where(y == c)[0]
        pick = rng.choice(idx, min(3, len(idx)), replace=False) if len(idx) else []
        axes[c, 0].set_ylabel(f"G{c} {CLASS_NAMES[c]}", fontweight="bold")
        for j in range(3):
            ax = axes[c, j]; ax.axis("off")
            if j < len(pick):
                i = pick[j]
                ax.imshow(test_x[i], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"true G{y[i]} | pred G{pred[i]} | {probs[i, pred[i]]:.0%}", fontsize=9,
                             color="green" if pred[i] == y[i] else "red")
    plt.tight_layout(); plt.savefig(ART_DIR / "test_predictions_v5.png", dpi=150, bbox_inches="tight"); plt.close()


def export_all_onnx(tags):
    if not ensure_pkg("onnx"):
        print("onnx is not available -> skipping ONNX export (the .pt checkpoints in the artifacts folder are enough).")
        return
    for tag in tags:
        try:
            model = build_model(MODELS[tag[0]])
            model.load_state_dict(torch.load(ART_DIR / f"ft_{tag}.pt", map_location="cpu")["state"])
            model.eval().cpu()
            path = ART_DIR / f"model_{tag}_v5.onnx"
            dummy = torch.randn(1, 3, IMG, IMG)
            kw = dict(input_names=["input"], output_names=["output"], opset_version=13,
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
            try:
                torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
            except TypeError:
                torch.onnx.export(model, dummy, str(path), **kw)
            print(f"  {path.name}: {path.stat().st_size / 2**20:.2f} MB")
        except Exception as e:
            print(f"  ONNX export failed for {tag}: {e}")


def show_images(names):
    """Display the saved PNGs inline when running in a notebook (silently skipped in a plain script)."""
    try:
        ip = sys.modules.get("IPython")
        if ip is None or ip.get_ipython() is None:
            return
        from IPython.display import display, Image as IPImage
        for n in names:
            p = ART_DIR / n
            if p.exists():
                print(f"\n--- {n} ---")
                display(IPImage(filename=str(p)))
    except Exception:
        pass


def report(test_x, test_y):
    """Everything below reads from saved artifacts, so it can be re-run any time without the GPU."""
    meta = json.load(open(ART_DIR / "models_index.json"))
    tags, kappas = meta["tags"], meta["val_kappa"]
    if not tags:
        print("No trained models found in the artifacts folder -> nothing to report.")
        return None, None
    y_val = np.load(ART_DIR / "val_labels.npy")
    print(f"\n{'=' * 60}\nPER-MODEL RESULTS (test numbers are for reporting only; nothing is selected on test)\n{'=' * 60}")
    for t in tags:
        pt = np.load(ART_DIR / f"probs_{t}_test.npy").argmax(1)
        print(f"  {t} ({ARCH_NAMES[t[0]]:14s}) best val kappa {kappas[t]:.4f} | test acc {accuracy_score(test_y, pt):.4f} "
              f"| test kappa {cohen_kappa_score(test_y, pt, weights='quadratic'):.4f}")
    w = np.clip(np.array([kappas[t] for t in tags]), 1e-3, None); w = w / w.sum()
    Pva = sum(wi * np.load(ART_DIR / f"probs_{t}_val.npy") for wi, t in zip(w, tags))
    Pte = sum(wi * np.load(ART_DIR / f"probs_{t}_test.npy") for wi, t in zip(w, tags))
    raw = metrics_of(test_y, Pte.argmax(1))
    show_metrics(f"ENSEMBLE of {len(tags)} models -- RAW (flip-TTA, kappa-weighted)", raw)

    bias, vbest = tune_bias(np.log(Pva + 1e-9), y_val, TUNE_OBJECTIVE)
    tuned_pred = (np.log(Pte + 1e-9) + bias).argmax(1)
    tuned = metrics_of(test_y, tuned_pred)
    print(f"\nPer-class bias tuned on VAL for {TUNE_OBJECTIVE}: {np.round(bias, 2).tolist()} (val score {vbest:.4f})")
    show_metrics("ENSEMBLE -- BIAS-TUNED (tuned on val, scored once on test)", tuned)

    th, tbest = tune_thresholds(Pva, y_val, TUNE_OBJECTIVE)
    thr_pred = np.digitize((Pte * np.arange(NC)).sum(1), th)
    thr = metrics_of(test_y, thr_pred)
    print(f"\nExpected-grade thresholds tuned on VAL for {TUNE_OBJECTIVE}: {np.round(th, 2).tolist()} (val score {tbest:.4f})")
    show_metrics("ENSEMBLE -- THRESHOLD-DECODED (tuned on val, scored once on test)", thr)

    print(f"\n{'=' * 60}\nv5 vs v4 (same 4,008 test images)\n{'=' * 60}")
    print(f"{'':14s}{'acc':>9s}{'wF1':>9s}{'kappa':>9s}")
    for name, m in [("v4 raw", V_OLD["v4 raw"]), ("v5 raw", raw), ("v4 tuned", V_OLD["v4 tuned"]), ("v5 tuned", tuned)]:
        print(f"{name:14s}{m['acc']*100:8.2f}%{m['f1w']:9.4f}{m['kappa']:9.4f}")
    print(f"{'v5 threshold':14s}{thr['acc']*100:8.2f}%{thr['f1w']:9.4f}{thr['kappa']:9.4f}")

    plot_confusion(raw["cm"], "Ensemble, raw", "confusion_matrix_raw_v5.png")
    plot_confusion(tuned["cm"], "Ensemble, bias-tuned", "confusion_matrix_tuned_v5.png")
    plot_per_class(test_y, Pte.argmax(1), "Per-class precision/recall/F1 -- raw", "per_class_raw_v5.png")
    plot_per_class(test_y, tuned_pred, "Per-class precision/recall/F1 -- bias-tuned", "per_class_tuned_v5.png")
    plot_versions(raw, tuned)
    plot_predictions(test_x, test_y, Pte.argmax(1), Pte)
    hists = {t: json.load(open(ART_DIR / f"hist_{t}.json")) for t in tags}
    plot_curves(hists)
    json.dump({"raw": raw, "tuned": tuned, "threshold": thr, "thresholds": th.tolist(), "bias": bias.tolist(), "tune_objective": TUNE_OBJECTIVE,
               "val_kappa": kappas}, open(ART_DIR / "metrics_v5.json", "w"), indent=2)
    print(f"\nPlots + metrics_v5.json saved in {ART_DIR.resolve()}")
    show_images(["confusion_matrix_raw_v5.png", "confusion_matrix_tuned_v5.png", "per_class_tuned_v5.png",
                 "version_comparison_v5.png", "test_predictions_v5.png", "training_curves_v5.png"])
    return raw, tuned


# ------------------------------------------ main -------------------------------------------
def main():
    t0 = time.time()
    if QUICK_TEST and ART_DIR.exists():
        shutil.rmtree(ART_DIR)
    print(f"{'QUICK TEST' if QUICK_TEST else 'FULL RUN'} | artifacts -> {ART_DIR}")
    preflight()
    set_seed(SEED)
    train_x, train_y, test_x, test_y = load_data()

    pos = np.arange(len(train_y))
    tr_pos, va_pos = next(StratifiedShuffleSplit(n_splits=1, test_size=SPLIT_VAL, random_state=SEED).split(pos, train_y))
    Xtr, ytr = to_gpu(train_x[tr_pos]), torch.as_tensor(train_y[tr_pos], device=DEV)
    Xva, yva = to_gpu(train_x[va_pos]), torch.as_tensor(train_y[va_pos], device=DEV)
    Xte = to_gpu(test_x)
    np.save(ART_DIR / "val_labels.npy", train_y[va_pos])
    counts = Counter(train_y[tr_pos].tolist())
    class_w = torch.tensor([len(tr_pos) / (NC * counts[i]) for i in range(NC)], dtype=torch.float32, device=DEV)
    print(f"train {len(tr_pos)} | val {len(va_pos)} | test {len(test_y)} | class counts {dict(sorted(counts.items()))}")
    print("class weights:", [round(float(v), 3) for v in class_w])
    print("parameters: " + " | ".join(f"{ARCH_NAMES[k]} {sum(p.numel() for p in build_model(c).parameters())/1e6:.2f} M"
                                   for k, c in sorted(MODELS.items())))

    total_epochs = OOF_FOLDS * OOF_EPOCHS + len(MODELS) * SSL_EPOCHS + len(MODELS) * SEEDS_PER_ARCH * EP_FT
    master = tqdm(total=total_epochs, desc="OVERALL", unit="epoch", dynamic_ncols=True)

    # ---- stage 1: CleanLab out-of-fold -> sample weights (downweight, never remove) ----
    sw_path = ART_DIR / "sample_weights.npy"
    if not sw_path.exists() and REUSE_WEIGHTS and Path(REUSE_WEIGHTS).is_file() and not QUICK_TEST:
        w_old = np.load(REUSE_WEIGHTS)
        if w_old.shape == (len(tr_pos),):
            np.save(sw_path, w_old.astype(np.float32))
            tqdm.write(f"[reuse] CleanLab weights copied from {REUSE_WEIGHTS} ({int((w_old < 1).sum())} downweighted)")
        else:
            tqdm.write(f"[reuse] {REUSE_WEIGHTS} has shape {w_old.shape}, expected ({len(tr_pos)},) -> running CleanLab instead")
    if sw_path.exists():
        sw = np.load(sw_path); master.update(OOF_FOLDS * OOF_EPOCHS)
        tqdm.write(f"[resume] CleanLab weights loaded ({int((sw < 1).sum())} downweighted)")
    else:
        sw, oof = run_cleanlab(Xtr, ytr, master)
        np.save(sw_path, sw); np.save(ART_DIR / "oof_probs.npy", oof)
    sw_t = torch.as_tensor(sw, device=DEV)

    # ---- stage 2: self-supervised rotation pretraining (train images only, no labels) ----
    ssl_states = {}
    for arch, cls in sorted(MODELS.items()):
        p = ART_DIR / f"ssl_{arch}.pt"
        if p.exists():
            ssl_states[arch] = torch.load(p, map_location="cpu"); master.update(SSL_EPOCHS)
            tqdm.write(f"[resume] SSL backbone {arch} loaded")
        else:
            set_seed(SEED + 7)
            ssl_states[arch] = pretrain_rotation(cls, Xtr, SSL_EPOCHS, arch, master)
            torch.save(ssl_states[arch], p)

    # ---- stage 3: fine-tune 3 archs x seeds on the FULL training split (seed-major order) ----
    # order c_s1, d_s1, e_s1, c_s2, ... so that if the time budget ever cuts the run short, the ensemble that
    # exists is still balanced across the three architectures.
    tags, kappas, model_hours = [], {}, []
    out_of_time = False
    for s in range(SEEDS_PER_ARCH):
        for arch, cls in sorted(MODELS.items()):
            tag = f"{arch}_s{s+1}"
            ck = ART_DIR / f"ft_{tag}.pt"
            if ck.exists() and (ART_DIR / f"probs_{tag}_test.npy").exists():
                kappas[tag] = float(torch.load(ck, map_location="cpu")["val_kappa"]); master.update(EP_FT)
                tags.append(tag)
                tqdm.write(f"[resume] {tag} already trained (val kappa {kappas[tag]:.4f})")
                continue
            used_h = (time.time() - t0) / 3600
            need_h = 1.15 * max(model_hours) if model_hours else 0.0
            if used_h + need_h > TIME_BUDGET_H:
                tqdm.write(f"\n[TIME BUDGET] {used_h:.2f} h used, next model needs ~{need_h:.2f} h, budget {TIME_BUDGET_H} h "
                           f"-> stopping here and reporting with the {len(tags)} finished models. "
                           f"Re-run (or use RESUME_FROM) to train the rest.")
                out_of_time = True
                break
            t_model = time.time()
            set_seed(SEED + s + 1)
            model = build_model(cls)
            missing, unexpected = model.load_state_dict(ssl_states[arch], strict=False)
            assert not unexpected and all(k.startswith("classifier") for k in missing), (missing, unexpected)
            tqdm.write(f"\n  training {tag} ({ARCH_NAMES[arch]}, seed {s+1}) -- model {len(tags)+1}/{len(MODELS)*SEEDS_PER_ARCH}")
            model, hist, best_k, best_state = train_model(model, Xtr, ytr, sw_t, Xva, yva, EP_FT, tag, class_w, master)
            np.save(ART_DIR / f"probs_{tag}_val.npy", predict_probs(model, Xva, tta=True))
            np.save(ART_DIR / f"probs_{tag}_test.npy", predict_probs(model, Xte, tta=True))
            json.dump(hist, open(ART_DIR / f"hist_{tag}.json", "w"))
            torch.save({"state": best_state, "val_kappa": best_k}, ck)
            kappas[tag] = best_k
            tags.append(tag)
            model_hours.append((time.time() - t_model) / 3600)
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            json.dump({"tags": tags, "val_kappa": kappas}, open(ART_DIR / "models_index.json", "w"))
            tqdm.write(f"  [{tag}] saved. elapsed {(time.time()-t0)/3600:.2f} h")
        if out_of_time:
            break
    master.close()
    json.dump({"tags": tags, "val_kappa": kappas}, open(ART_DIR / "models_index.json", "w"))

    # ---- stage 4: report + export (reads only saved artifacts) ----
    if not tags:
        print("No model was trained (time budget too small?). Nothing to report.")
        return
    report(test_x, test_y)
    print("\nONNX export (all models):")
    export_all_onnx(tags)
    print(f"\nTOTAL WALL TIME: {(time.time() - t0) / 3600:.2f} h")
    print("Reminder: 89-95% is not reachable from scratch on this dataset; published pretrained ensembles on larger data reach ~75-77%.")


if __name__ == "__main__":
    main()
