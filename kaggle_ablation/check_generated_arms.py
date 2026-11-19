"""Runs the ARMS section of every generated script (up to `assert EXP_NAME in ARMS`) so a KeyError like the Kaggle one is caught locally.
    python -I check_generated_arms.py ."""
import sys, glob, re
from pathlib import Path
d = Path(sys.argv[1]); bad = 0
for f in sorted(d.glob("KNEE_OA_*RUN*.py")):
    if f.name == "KNEE_OA_FINAL_RUN.py": continue
    lines = f.read_text(encoding="utf8").splitlines()
    cut = next(i for i, l in enumerate(lines) if l.startswith("assert EXP_NAME in ARMS"))
    ns = {}
    try:
        exec(compile("\n".join(lines[:cut + 1]), str(f), "exec"), ns)
        names = [k for k in ns["ARMS"] if k.startswith("convnext_s22k_") or k.endswith("_se")]
        print("OK  ", f.name, "EXP_NAME=", ns["EXP_NAME"], "| new arms:", {k: {kk: ns["ARMS"][k][kk] for kk in ("llrd","loss","fusion","views","batch") if kk in ns["ARMS"][k]} for k in names})
    except Exception as e:
        bad += 1; print("FAIL", f.name, repr(e))
print("failures:", bad)
