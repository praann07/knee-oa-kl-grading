# Number trace: paper.tex -> source file

Status key: OK = matches a file on disk; MISMATCH = file exists but differs; NO SOURCE = no file on disk. Every NO SOURCE and MISMATCH number is replaced by the Kaggle re-run output (PLAN_FINAL step 1).

| Paper number | Paper value | Source on disk | Status | Action |
|---|---|---|---|---|
| Split sizes 4,911 / 867 / 4,008 | as stated | reproduced from file names | OK | keep |
| Official test size | 1,656 | folder count | OK | keep |
| Raw acc, all 4,008 | 65.82% | `metrics_v5.json` 0.656; recomputed 2-seed 65.62% | MISMATCH | re-run |
| Raw kappa, all 4,008 | 0.819 | `metrics_v5.json` 0.821 | MISMATCH | re-run |
| Tuned acc, all 4,008 | 65.67% | `metrics_v5.json` 0.6564 | MISMATCH | re-run |
| Tuned kappa | 0.813 | `metrics_v5.json` 0.811 | MISMATCH | re-run |
| Bias vector | (0.2, 0.1, -0.1, 0.2, -1.4) | `metrics_v5.json` (0.1, 0, 0, 0.5, -1.0) | MISMATCH | re-run |
| Seed 1 test acc | 65.54% | recomputed 64.92% | MISMATCH | re-run |
| Seed 2 test acc | 64.87% | recomputed 65.89% | MISMATCH | re-run |
| Seed 2 best val kappa | 0.823 | `models_index.json` 0.8105 | MISMATCH | re-run |
| Official test acc, final | 65.94% | not recomputable (4-seed files absent) | NO SOURCE | re-run |
| Official test kappa, final | 0.825 | not recomputable | NO SOURCE | re-run |
| G1 F1 | 0.31 (text) / 0.33 (table) | `metrics_v5.json` 0.338 raw, 0.319 tuned | MISMATCH | re-run, one value |
| CleanLab down-weighted | 988 | `sample_weights (1).npy` 965 | MISMATCH | re-run, report the file count |
| EfficientNetB5 66.36% | 66.36% | Momenpour 2025 (external, paper line 328) | external | cite, check original labels |
| Tiulpin 2018 66.71%, kappa 0.83 | external | Sci Rep abstract; trained on MOST | external | cite, not comparable, state the difference |
| Chen 2019 69.7% | external | ImageNet-pretrained VGG-19 | external | cite, not from scratch |
| Afzall003 balanced acc 0.644 | external | GitHub repo, single author | external | cite with caveat |
| Architecture table (12 models, MixedKernelNet, DenseNet) | Table IV | not in Downloads | NO SOURCE | re-run or drop |
| Hardware T4, 2.71 h | 2.71 h | no log on disk | NO SOURCE | re-run logs the time |
| Chart raw acc (v5) | 0.666 | `metrics_v5.json` 0.656 | MISMATCH | regenerate chart |

Rule for the rewrite: every results number in the paper comes from one run's output folder, named in this table.
