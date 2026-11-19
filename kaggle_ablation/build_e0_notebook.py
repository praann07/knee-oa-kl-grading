"""Build E0_label_noise_analysis.ipynb from e0_label_noise_source.py (cells split on '# %%' markers).

Usage (from the repo root):  python -I kaggle_ablation\\build_e0_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "e0_label_noise_source.py"
OUT = HERE / "E0_label_noise_analysis.ipynb"


def split_cells(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if cur:
                cells.append((kind, cur))
            kind = "markdown" if "[markdown]" in line else "code"
            cur = []
        else:
            cur.append(line)
    if cur:
        cells.append((kind, cur))
    return cells


def to_nb_cell(kind, lines):
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if kind == "markdown":
        lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
    src = [ln + "\n" for ln in lines]
    if src:
        src[-1] = src[-1].rstrip("\n")
    base = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


def main():
    cells = [to_nb_cell(k, l) for k, l in split_cells(SRC.read_text(encoding="utf-8")) if k]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", OUT, "cells:", len(cells))


if __name__ == "__main__":
    main()
