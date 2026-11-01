# ==========================================================================================
# STEP 0 (run first, CPU only, about 10 seconds). Reads FILE NAMES only; no training.
# Answers: do the file names contain participant IDs, and do participants appear in more than one folder?
# If "no participant IDs found" appears, the participant split cannot be run as written.
# ==========================================================================================
import re
from pathlib import Path
from collections import defaultdict

DATA_DIR = None   # None = auto-detect under /kaggle/input. Or the folder that holds train/ test/ val/ auto_test/
DEFAULT_DATA = "/kaggle/input/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity"
NC = 5
FOLDERS = ["train", "val", "test", "auto_test"]


def find_base():
    cands = [Path(DATA_DIR)] if DATA_DIR else []
    cands.append(Path(DEFAULT_DATA))
    for c in cands:
        if all((c / s).is_dir() for s in ("train", "test", "val")):
            return c
    for dp in Path("/kaggle/input").rglob("train"):
        if (dp.parent / "test").is_dir() and (dp.parent / "val").is_dir():
            return dp.parent
    raise FileNotFoundError("dataset folder not found; set DATA_DIR")


def pid(name):
    m = re.search(r"\d{5,}", name)
    return m.group(0) if m else None


base = find_base()
print("dataset:", base)
ids = {}                      # folder -> set of participant IDs
where = defaultdict(set)      # participant ID -> set of folders
no_id = []
for sp in FOLDERS:
    if not (base / sp).is_dir():
        continue
    ids[sp] = set()
    for c in range(NC):
        for p in sorted((base / sp / str(c)).glob("*")):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            i = pid(p.name)
            if i is None:
                no_id.append(p.name)
            else:
                ids[sp].add(i); where[i].add(sp)
    print(f"{sp:10s}: {len(ids[sp])} distinct participant IDs")

print("\nfirst file names (check the ID pattern):")
sample = sorted((base / "train" / "0").glob("*"))[:8]
for p in sample:
    print("   ", p.name, "->", pid(p.name))

if no_id:
    print(f"\n!! {len(no_id)} files have no 5+ digit ID, e.g. {no_id[:5]}")
    print("   -> change participant_id() in run_experiment.py to match the real pattern before the participant run.")
else:
    print("\nall files contain a 5+ digit ID")

shared = {i: f for i, f in where.items() if len(f) > 1}
print(f"\nparticipants found in more than one folder: {len(shared)}")
for pair in [("train", "test"), ("train", "auto_test"), ("train", "val"), ("test", "auto_test")]:
    if pair[0] in ids and pair[1] in ids:
        n = len(ids[pair[0]] & ids[pair[1]])
        print(f"   {pair[0]} & {pair[1]}: {n} shared participants")
print("\nIf train & test share participants, the official test set is not independent of training.")
print("Report this in the paper (it is a finding) even if the participant run is not done.")
