"""Builds run_experiment.py from base_cell1.py (your v5 ResNet training cell) by applying exact, counted edits.

Only the edits listed below are made. Everything else (data, model, losses, CleanLab, rotation pre-training,
reporting) is byte-for-byte your v5 code. Each edit must match exactly once or the build stops.

Edits:
  1. EXPERIMENT PRESETS block (choose one with EXP_NAME)
  2. gamma / ordinal / EMA values come from the preset
  3. CleanLab can be switched off (all sample weights = 1)
  4. rotation pre-training can be switched off (random init)
  5. participant-level train/val split (optional)
  6. reuse of CleanLab weights + rotation backbone from the v5 run (image split only)
  7. number of seeds comes from the preset
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = (HERE / "base_cell1.py").read_text(encoding="utf8")
OUT = HERE / "run_experiment.py"

EDITS = []


def edit(old, new, count=1):
    EDITS.append((old, new, count))


# 1. presets (inserted before the CONFIG block so the ART_DIR line can use EXP_NAME)
PRESET_BLOCK = '''# ============================ EXPERIMENT PRESETS (ablation study) ============================
# Each preset changes ONE thing against "baseline" (the v5 ResNet recipe). Change EXP_NAME to run one.
#   split     "image" = your v5 split (same as before);  "participant" = no participant in both train and val
#   cleanlab  True = CleanLab down-weighting on;  False = all sample weights 1
#   ssl       True = rotation pre-training;          False = random initialisation
#   gamma     focal gamma (0.0 = plain class-weighted cross-entropy)
#   ord_smooth / ord_lambda   ordinal soft labels and ordinal MSE weight (0.0 / 0.0 = off)
#   ema       weight-EMA decay (0.0 = no EMA, the live weights are evaluated)
#   seed_idx  which of the 4 seeds to run: [0, 1] = seeds 43 and 44 (same seeds as your v5 run)
PRESETS = {
    "baseline":          dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1]),
    "no_cleanlab":       dict(split="image",       cleanlab=False, ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1]),
    "no_ssl":            dict(split="image",       cleanlab=True,  ssl=False, gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1]),
    "no_ordinal":        dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.0,  ord_lambda=0.0,  ema=0.998, seed_idx=[0, 1]),
    "no_focal":          dict(split="image",       cleanlab=True,  ssl=True,  gamma=0.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1]),
    "no_ema":            dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.0,   seed_idx=[0, 1]),
    "participant_split": dict(split="participant", cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1]),
    # image-level ablations (one change each, same seeds). img / preproc / sampler are optional keys (defaults in EXP below)
    "clahe":             dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1], preproc="clahe"),
    "stretch":           dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1], preproc="stretch"),
    "img320":            dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1], img=320),
    # rare-grade ablations (step 4): sampler on top of the current loss, and an ordinal-heavy loss
    "balanced_sampler":  dict(split="image",       cleanlab=True,  ssl=True,  gamma=2.0, ord_smooth=0.15, ord_lambda=0.05, ema=0.998, seed_idx=[0, 1], sampler="balanced"),
    "ordinal_heavy":     dict(split="image",       cleanlab=True,  ssl=True,  gamma=0.0, ord_smooth=0.15, ord_lambda=0.5,  ema=0.998, seed_idx=[0, 1]),
}
EXP_NAME = "baseline"          # <- change this for each run
EXP = {"img": 224, "preproc": "none", "sampler": "loss", **PRESETS[EXP_NAME]}
# Folder of your v5 run's artifacts (add the old artifacts_v5 folder as a Kaggle input). It supplies the CleanLab weights
# and the rotation backbone for the image split. [VERIFY] the exact path after you add the input.
EXP_SHARED_DIR = "/kaggle/input/knee-oa-v5-artifacts/artifacts_v5"
# ==========================================================================================================
'''
edit("# ============================== CONFIG (edit this block)", PRESET_BLOCK + "# ============================== CONFIG (edit this block)")

# output folder per experiment
edit('ART_DIR = Path("/kaggle/working/artifacts_v5") if ON_KAGGLE else Path("artifacts_v5")',
     'ART_DIR = (Path("/kaggle/working/abl") if ON_KAGGLE else Path("abl")) / EXP_NAME')

# 2. preset values
edit("FOCAL_GAMMA = 2.0", 'FOCAL_GAMMA = EXP["gamma"]')
edit("ORD_SMOOTH = 0.15", 'ORD_SMOOTH = EXP["ord_smooth"]')
edit("ORD_LAMBDA_MAX = 0.05", 'ORD_LAMBDA_MAX = EXP["ord_lambda"]')
edit("EMA_DECAY = 0.998", 'EMA_DECAY = EXP["ema"]')

# read_split also returns the file names (needed for the participant split)
edit("    xs, ys, bad = [], [], 0", "    xs, ys, bad = [], [], 0\n    names = []")
edit("            ys.append(c)\n", "            ys.append(c)\n            names.append(p.name)\n")
edit("    return np.stack(xs), np.array(ys, dtype=np.int64)",
     "    return np.stack(xs), np.array(ys, dtype=np.int64), names")
edit("def load_data():\n", "def load_data():\n    global TRAIN_NAMES, TEST_NAMES\n")
edit('    trx, try_ = read_split("train")', '    trx, try_, TRAIN_NAMES = read_split("train")')
# quick-test subsampling must keep the file names aligned with the images (participant split reads them)
edit("            _, trx, _, try_ = train_test_split(trx, try_, test_size=QUICK_N_TRAIN, stratify=try_, random_state=SEED)",
     "            _, _keep = train_test_split(np.arange(len(try_)), test_size=QUICK_N_TRAIN, stratify=try_, random_state=SEED)\n"
     "            trx, try_ = trx[_keep], try_[_keep]\n"
     "            TRAIN_NAMES = [TRAIN_NAMES[i] for i in _keep]")
edit('    parts = [read_split(s) for s in ("test", "auto_test", "val") if (BASE / s).is_dir()]   # same test composition as v3',
     '    parts, TEST_NAMES = [], []\n'
     '    for s in ("test", "auto_test", "val"):                  # same test composition as v3\n'
     '        if (BASE / s).is_dir():\n'
     '            px, py, pn = read_split(s)\n'
     '            parts.append((px, py)); TEST_NAMES += pn')

# helper functions (before main)
HELPERS = '''# ------------------------------ experiment helpers (ablation study) ------------------------
import re
from sklearn.model_selection import StratifiedGroupKFold
TRAIN_NAMES, TEST_NAMES = [], []


def participant_id(name):
    """Participant ID taken from the file name: the first run of 5 or more digits.
    [VERIFY] run 00_audit_participants.py first; if the IDs look different, change this one function."""
    m = re.search(r"\\d{5,}", name)
    if not m:
        raise ValueError(f"no participant ID (5+ digits) in file name {name!r}")
    return m.group(0)


def participant_split(y, names):
    """Validation = one fold of a stratified, participant-grouped 6-fold split (about 1/6 of the images).
    No participant appears in both train and validation."""
    assert len(names) == len(y), "file names and labels are not aligned"
    groups = np.array([participant_id(n) for n in names])
    tr, va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))
    g_tr, g_va = set(groups[tr]), set(groups[va])
    test_ids = set(participant_id(n) for n in TEST_NAMES) if TEST_NAMES else set()
    print(f"[participant split] train {len(tr)} images / {len(g_tr)} participants | val {len(va)} images / "
          f"{len(g_va)} participants | train-val overlap {len(g_tr & g_va)} | "
          f"train-test overlap {len(g_tr & test_ids)} participants (not removed; see audit)")
    return tr, va


def preprocess(a):
    """Image-level preprocessing for the ablations. 'none' = v5 (unchanged). Applied to uint8 (H, W) arrays."""
    if EXP["preproc"] == "clahe":
        import cv2                                           # preinstalled on Kaggle; pip install opencv-python-headless locally
        return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(a)
    if EXP["preproc"] == "stretch":
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)  # per-image percentile intensity stretch (1st-99th)
        if hi <= lo:
            return a
        return np.clip((a.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return a


def reuse_shared_artifacts():
    """Copy the CleanLab weights and the rotation backbone from the v5 run. Only valid for the image split
    at 224 px with v5 preprocessing (same train images, same inputs); everything else recomputes both."""
    if QUICK_TEST or EXP["split"] != "image" or not EXP_SHARED_DIR or EXP["preproc"] != "none" or EXP["img"] != 224:
        return
    src_dir = Path(EXP_SHARED_DIR)
    wanted = (["sample_weights.npy"] if EXP["cleanlab"] else []) + (["ssl_d.pt"] if EXP["ssl"] else [])
    for name in wanted:
        src, dst = src_dir / name, ART_DIR / name
        if dst.exists():
            continue
        if src.is_file():
            shutil.copy2(src, dst)
            print(f"[reuse] {name} copied from {src_dir}")
        else:
            print(f"[reuse] {src} NOT FOUND -> {name} will be recomputed (about 50 min for CleanLab)")


'''
edit("# ------------------------------------------ main -------------------------------------------",
     HELPERS + "# ------------------------------------------ main -------------------------------------------")

# 5. participant split
edit("    tr_pos, va_pos = next(StratifiedShuffleSplit(n_splits=1, test_size=SPLIT_VAL, random_state=SEED).split(pos, train_y))",
     '    if EXP["split"] == "participant":\n'
     '        tr_pos, va_pos = participant_split(train_y, TRAIN_NAMES)\n'
     '    else:\n'
     '        tr_pos, va_pos = next(StratifiedShuffleSplit(n_splits=1, test_size=SPLIT_VAL, random_state=SEED).split(pos, train_y))')

# 6. reuse
edit("    preflight()\n    set_seed(SEED)", "    preflight()\n    reuse_shared_artifacts()\n    set_seed(SEED)")
edit('    print(f"{\'QUICK TEST\' if QUICK_TEST else \'FULL RUN\'} | artifacts -> {ART_DIR}")',
     '    print(f"{\'QUICK TEST\' if QUICK_TEST else \'FULL RUN\'} | artifacts -> {ART_DIR}")\n'
     '    print(f"EXPERIMENT {EXP_NAME}: {EXP}")')

# 3. CleanLab off
edit("    if sw_path.exists():\n",
     '    if not EXP["cleanlab"] and not sw_path.exists():\n'
     '        np.save(sw_path, np.ones(len(tr_pos), dtype=np.float32))\n'
     '        tqdm.write("[ablation] CleanLab OFF: every sample weight = 1")\n'
     "    if sw_path.exists():\n")

# 4. rotation pre-training off
edit('        p = ART_DIR / f"ssl_{arch}.pt"\n        if p.exists():\n',
     '        p = ART_DIR / f"ssl_{arch}.pt"\n'
     '        if not EXP["ssl"]:\n'
     '            ssl_states[arch] = {k: v.detach().cpu().clone() for k, v in to_dev(build_model(cls)).state_dict().items()\n'
     '                                if not k.startswith("classifier")}\n'
     '            master.update(SSL_EPOCHS)\n'
     '            tqdm.write(f"[ablation] rotation pre-training OFF for {arch}: random initialisation")\n'
     '        elif p.exists():\n')

# 7. seeds from the preset
edit("    for s in range(SEEDS_PER_ARCH):", '    for s in EXP["seed_idx"]:')
edit("len(MODELS) * SEEDS_PER_ARCH * EP_FT", 'len(MODELS) * len(EXP["seed_idx"]) * EP_FT')


edit("IMG = 224", 'IMG = EXP["img"]')
edit("            xs.append(np.asarray(im, dtype=np.uint8))",
     "            xs.append(preprocess(np.asarray(im, dtype=np.uint8)))")
edit("    idx = torch.randperm(n, device=X.device) if shuffle else torch.arange(n, device=X.device)",
     '    if shuffle and EXP["sampler"] == "balanced":          # class-balanced sampler: draw each class ~equally often\n'
     '        cnt = torch.bincount(y, minlength=NC).float().clamp(min=1)\n'
     '        idx = torch.multinomial((1.0 / cnt)[y], n, replacement=True)\n'
     '    else:\n'
     '        idx = torch.randperm(n, device=X.device) if shuffle else torch.arange(n, device=X.device)')


def build():
    text = SRC
    for old, new, count in EDITS:
        found = text.count(old)
        if found != count:
            raise SystemExit(f"EDIT FAILED: expected {count} match(es), found {found}:\n{old[:200]!r}")
        text = text.replace(old, new)
    header = (
        "# ==========================================================================================\n"
        "# GENERATED by make_run_experiment.py from base_cell1.py (your v5 training cell). Do not edit by hand:\n"
        "# change base_cell1.py or the edits in make_run_experiment.py, then rebuild.\n"
        "# Choose the experiment with EXP_NAME in the PRESETS block below.\n"
        "# ==========================================================================================\n"
    )
    OUT.write_text(header + text, encoding="utf8")
    print(f"wrote {OUT} ({len(EDITS)} edit sites applied)")


if __name__ == "__main__":
    build()
