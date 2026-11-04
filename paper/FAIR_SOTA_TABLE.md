# Fair-SOTA table (Step 1), dated 2026-11-04

Target set: the official Chen/Mendeley OAI test split, 1,656 images (5,778 / 826 / 1,656; DOI 10.17632/56rmx5bjcr.1).
Metric: 5-class KL accuracy (Kellgren-Lawrence grade, 0 to 4).

Labels:
- **CLEAN**: the paper says selection used validation data only.
- **TEST-TUNED**: code or text shows selection on the test labels.
- **UNCLEAR**: the paper does not say how the headline was picked, or says conflicting things.
- **NOT COMPARABLE**: different test set or different task.
- **UNVERIFIABLE**: no source found. Excluded from any comparison.

## A. Own results (this repo)

| Method | Test acc | 95% CI | QWK | Protocol | Source file |
|---|---|---|---|---|---|
| ConvNeXt-S, 448 px, 3 seeds | **72.77%** | 70.53-74.94 | 0.884 | CLEAN: participant-grouped split, ckpt and weights chosen on val | `results/kaggle_runs/convnext_s_448_3seed/metrics.json` `test_raw` |
| EfficientNetV2-S, 448 px, 3 seeds | 72.16% | 69.99-74.52 | 0.880 | CLEAN | `results/kaggle_runs/effnet_v2s_448_3seed/metrics.json` `test_raw` |
| Ensemble of the two, equal weights | 72.95% | 70.71-75.12 | 0.884 | CLEAN: no weight search (equal weights) | `paper/scripts/make_v3_assets.py` (reads both arms' `preds_test.csv`) |
| DINOv2 ViT-B/14 (attention pooling), 280 px, 3 seeds | 71.50% | 69.32-73.67 | 0.876 | CLEAN: participant-grouped split, ckpt chosen on val; headline = raw | `results/kaggle_runs/dinov2_attn_280_3seed/metrics.json` `test_raw` |
| Equal-weight ensemble ConvNeXt-S + EffNetV2-S + DINOv2 | 72.89% | 70.7-75.1 | 0.887 | CLEAN: pre-declared equal weights, not chosen by test accuracy | `paper/scripts/dinov2_assets.py` -> `paper/trace/dinov2_output.txt` |
| Equal-weight ensemble ConvNeXt-S + DINOv2 | 71.80% | 69.6-74.0 | 0.884 | CLEAN (pre-declared) | same |

What "3 seeds" means: every `3 seeds` row is ONE ensemble, not a mean of single runs. Each seed's softmax probabilities are averaged over the image and its horizontal flip (flip TTA), then the three seeds are combined by a weighted average of probabilities (weights proportional to best validation kappa, e.g. ConvNeXt-S 0.3343 / 0.3341 / 0.3316). Not a logit average. Code: `kaggle_ablation/KNEE_OA_FINAL_RUN.py` `predict()` and `finish_arm()`; weights in `metrics.json` `ensemble_weights`; text in `paper/paper.tex` line 136. Per-seed test accuracies were not saved, so no mean-of-singles figure exists.

Ensemble vs ConvNeXt-S alone: McNemar p = 0.82 (40 vs 37 discordant). Vs EfficientNetV2-S alone: p = 0.20. The ensemble gain is not significant.
Bias-tuned variants (bias fitted on val) were slightly worse for ConvNeXt-S and EfficientNetV2-S and higher for DINOv2 (72.58% vs 71.50% raw). The headline stays `test_raw` for all arms, fixed before the DINOv2 run; the tuned DINOv2 figure is not used because it is higher on test.
DINOv2 vs ConvNeXt-S: McNemar p = 0.19 (106 vs 127 discordant), no difference. Three-model equal-weight ensemble vs ConvNeXt-S: p = 0.92. DINOv2 was still improving slowly at epoch 12 (validation kappa 0.849-0.858 vs about 0.853-0.860 for ConvNeXt-S), so its number is not a converged ceiling for that backbone.

## B. Published numbers on the same test set

| Paper | Test acc | Label | What I verified | Source |
|---|---|---|---|---|
| Chen et al. 2019, VGG-19 + ordinal loss | 69.7% (MAE 0.344) | CLEAN (as far as the abstract says) | Abstract only. Test-set size not re-checked. | PubMed 31238184; doi 10.1016/j.compmedimag.2019.06.002 |
| KneeXNeT 2024 (arXiv 2412.07526) | best single 70% (DenseNet-161, +/-0.01); shallow-NN ensemble 72% (+/-0.01) | UNCLEAR | 7:1:2 = 5,778/826/1,656, 4,796 participants. Single checkpoints chosen on val accuracy. How the headline ensemble was picked is not stated. Participant-level split not stated. | arXiv 2412.07526 |
| Sekhri et al. 2023, Swin (arXiv 2307.04442) | 70.17% (F1 0.671) | UNCLEAR | Table 3 experiment 5. Five experiments compared on the test set; selection set not stated. Random image split. | arXiv 2307.04442 |
| VL-OrdinalFormer 2025 (arXiv 2601.00879) | 70.29% (macro-F1 70.19) | UNCLEAR, leaning TEST-TUNED | Own table 4 says 69.80. Folds called "subject level", "image level" and "patient-level" in different sections. Best-fold selection not stated. Preprint. | arXiv 2601.00879 |
| Pi et al. 2023, ensemble (Sci Rep 13:22887) | 76.93% (F1 0.7665) | **TEST-TUNED** | Six-model mix-voting ensemble (Table 6 per earlier fetch). Code read from the raw files on 2026-11-04 (repo sunwxxpi/Knee-KL-Grade-Classification, commit 460ba09): `ensemble_combinations.py` scores every 2-8 model combination under hard/soft/mix voting by accuracy + macro-F1 against `./KneeXray/test/test_correct.csv`; folds come from `StratifiedKFold` on grade labels (`main.py`, `main_optuna.py`); `make_csv.py` has no participant id. Not read: `write_performance.py` (final pick). The 76.93 figure itself was not re-read from the full text (PMC blocked). | `paper/BENCHMARK_PROTOCOL.md`; Nature s41598-023-50210-4 |
| Pi et al. 2023, 224 px | 74.21% | UNVERIFIED number | Not re-confirmed today. Do not cite until read in the full text. | n/a |

## C. Excluded

| Claim | Why excluded |
|---|---|
| AGE-Net 78.39% (ACC 0.7839 +/- 0.0056, QWK 0.9017; arXiv 2601.17336 v3, Table 3) | **NOT COMPARABLE.** Read 2026-11-04: the authors built their own OAI cohort split at patient level (2,891 / 619 / 620 patients; 5,782 / 1,238 / 1,240 images), not the official 5,778 / 826 / 1,656. Model selection is not stated. Their own baselines on that split score ConvNeXt-Base 71.32%, VGG16 71.54%. Earlier note "no such paper found" was wrong: the paper exists. |
| SAM-Swin 78.80% | Abstract only, per the older report. Searches found no such paper. UNVERIFIABLE (not re-searched after the AGE-Net correction). |
| ConvNeXt-Tiny 83.1%, EfficientNetB5 82.07% (CleanLab relabelling, Momenpour) | Labels were changed, so not the official labels. Snippet only. |
| Inception-ResNet-V2 + sharpening 91.03% | Enhanced images. Its own original-image number is 72.03%. Snippet only. MDPI Appl. Sci. 13(3):1658. |
| ResNet-18 94.48% (arXiv 2605.05731) | Implausibly high; protocol unread. |
| CLIP ViT 76.94% (J. Pers. Med. 2026, doi 10.3390/jpm16060314) | Described as trained on 8,260 and tested on 1,650 images: not the standard split. Snippet only. |
| Tiulpin 2018, 66.71% (kappa 0.83) | Trained on OAI, tested on MOST: a different test set. |
| ST-BiFPN Swin 71.14% (Springer 10.1007/978-3-032-07904-6_8) | Not read. |

## D. Step-1 gate

- **Result:** our clean 72.77% (CI 70.5-74.9) sits at the top of the clean-or-unclear published numbers (69.7-72%), but the CI overlaps KneeXNeT's 72% ensemble. The honest statement is "on par with the best published numbers we could verify", not "better".
- **We cannot write "SOTA".** The strongest published number (Pi 76.93%) is test-tuned, so it is not a fair target. No clean number above 72.95% has been verified.
- **Gate decision:** continue to Step 2 and Step 3. Accuracy alone will not carry a top-venue paper. The clean-vs-tuned comparison itself (and the leakage question) is the stronger angle.
- **Still open:**
  1. Read Pi 2023 full text (Table 5, image-size table) to confirm 76.93 and 74.21 (needs a browser; PMC blocks plain fetch).
  2. ~~Check whether the official test images share participants with train.~~ **Answered 2026-11-04.** File-name IDs: train 2,889, test 828, 0 shared; every ID has exactly two images (`paper/trace/participant_split_log.txt`, `paper/CROSS_EXAM.md` section C, MD5 check of 9,786 PNGs, 0 duplicates). The official test is participant-disjoint from train. Leakage can enter only through folds or validation splits built inside train+val. Measured in this repo: the old 867-image validation split was a random image split (737 of 867 = 85.0% of validation images had the other knee in train, `paper/CROSS_EXAM.md` section D). The scratch-ResNet image-split vs participant-split test difference is 0.48 pts raw / 0.91 pts tuned, participant split slightly better, i.e. no measurable effect on official-test accuracy at 2 seeds (`results/kaggle_runs/baseline224`, `participant_split`).
  3. Check whether the other papers' 7:1:2 splits are at participant level (KneeXNeT and Sekhri state only a random split).
