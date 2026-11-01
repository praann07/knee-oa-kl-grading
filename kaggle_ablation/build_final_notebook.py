"""Builds KNEE_OA_FINAL_RUN.ipynb from KNEE_OA_FINAL_RUN.py. Cells are split at lines starting with '# %%'.
A '# %% [markdown]' cell becomes a markdown cell (leading '# ' removed). Run: python build_final_notebook.py"""
import json
from pathlib import Path
import nbformat
HERE = Path(__file__).resolve().parent
src = (HERE / "KNEE_OA_FINAL_RUN.py").read_text(encoding="utf8").splitlines(keepends=True)
cells, cur, kind = [], [], None
def flush():
    if cur is None:
        return
    body = "".join(cur).rstrip("\n") + "\n"
    if kind == "markdown":
        lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines(keepends=True)]
        cells.append(nbformat.v4.new_markdown_cell("".join(lines)))
    elif body.strip():
        cells.append(nbformat.v4.new_code_cell(body))
for line in src:
    if line.startswith("# %%"):
        flush(); cur = []; kind = "markdown" if "[markdown]" in line else "code"
    else:
        if cur is None:
            cur = []; kind = "code"
        cur.append(line)
flush()
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.validate(nb)
out = HERE / "KNEE_OA_FINAL_RUN.ipynb"
nbformat.write(nb, out)
print("wrote", out, "cells:", len(cells), "| validated")
