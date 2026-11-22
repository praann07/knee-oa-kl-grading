# Number trace: paper.tex (v3) -> source file

Checked 2026-11-04. Status key: OK = matches a file on disk; FIXED = was wrong, corrected in paper.tex; NO FILE = consistent but no saved file holds it; external = from a cited paper (bib entries verified separately).
Regenerate the results numbers with `python paper/scripts/make_v3_assets.py`; it reads only `results/kaggle_runs/*/metrics.json` and `preds_test.csv`.

| Paper number | Source on disk | Status |
|---|---|---|
| Table II, all 8 arm rows (acc raw, CI, acc tuned, kappa, macro F1, bal. acc, G1 F1) | `results/kaggle_runs/<arm>/metrics.json` via make_v3_assets.py | OK |
| Ensemble 72.95%, CI 70.7--75.1, p=0.82 vs ConvNeXt | make_v3_assets.py from both arms' preds_test.csv | OK |
| McNemar: R50 vs R50+wavelet 89/80, chi2 0.38, p 0.54; tuned p 1.0 | make_v3_assets.py | OK |
| McNemar: ConvNeXt vs +wavelet p 0.66 raw / 0.42 tuned | make_v3_assets.py | OK |
| McNemar: R50 vs ConvNeXt 152/90, p 0.0001; tuned 1.14 pts, p 0.27 | make_v3_assets.py | OK |
| ConvNeXt 1 vs 3 seeds p 0.90 | make_v3_assets.py | OK |
| Split ablation 0.48 / 0.91 pts | baseline224, participant_split metrics.json | OK |
| Per-class recall G0 81.2, G1 51.0, G2 67.1, G3 85.2, G4 88.2; G1 98->G0, 47->G2 | convnext_s_448_3seed metrics.json confusion | OK |
| Test class counts 639/296/447/223/51 = 1,656 | confusion row sums, test_n | OK |
| Early 2-seed R50+wavelet 71.44% raw | `pretrained_r50_wavelet/metrics.json` 0.7144 | OK |
| Seeds 43-44 / 43-46 / 43-45 / 43; epochs 80/25/20/12; lr 3e-4 EffNet | metrics.json `seeds`, history lengths; KNEE_OA_FINAL_RUN.py | OK |
| Epoch times 52 / 56 / 82 / 184 / 106 s | median `history[*].sec` of the table arms | FIXED (was 65 / 90 / 183, taken from the 2-seed runs) |
| 737 of 867 (85.0%) validation images with other knee in training; 4,911 / 867 | paper/CROSS_EXAM.md line 36 (reproduced from file names) | OK |
| 828 test participants, 0 shared with train | paper/CROSS_EXAM.md lines 27-28 | OK |
| Participant split 4,814 / 964 images, 2,407 / 482 participants | `paper/trace/participant_split_log.txt` (copied from the Kaggle cell output; sums match 5,778 images / 2,889 IDs, CROSS_EXAM line 27) | OK |
| Scratch ResNet 5,309,765 parameters | paper/NOTES.md line 41 (paper/scripts/params.py) | OK |
| Earlier report 65.67% / 65.94% | stated as unverifiable in the paper itself | NO FILE (by design) |
| 595 M, kappa 0.56, 66.71%/0.83, 69.7%/0.344, 70.2%, 71.74%/0.311, 71.86%, 66.36%/82.07%, 76.93%/0.7665, 76.3% (71.6--80.8), 0.644/0.753 | cited papers | external |

## Added 2026-11-04 (competitor rows and Pi code check; details in paper/FAIR_SOTA_TABLE.md)

| Paper number | Source | Status |
|---|---|---|
| Pi code: combinations scored on `test_correct.csv`; folds `StratifiedKFold` on labels; no participant id in `make_csv.py` | raw files of github.com/sunwxxpi/Knee-KL-Grade-Classification, commit 460ba09 (`OAI-KL/ensemble_combinations.py`, `main.py`, `main_optuna.py`, `make_csv.py`), read 2026-11-04; recorded in `paper/BENCHMARK_PROTOCOL.md` | OK (file read); `write_performance.py` not read |
| Pi 76.93% / F1 0.7665 (six models, mix voting) | Pi et al. 2023 abstract and Table 6 via earlier web fetch; full text not re-read | external, TEST-TUNED, number not re-read |
| Pi 74.21% at 224 px | none | UNVERIFIED, not in paper |
| KneeXNeT 0.70 single / 0.72 ensemble | arXiv 2412.07526 | external, protocol UNCLEAR (not in paper yet) |
| Sekhri et al. Swin 70.17% | arXiv 2307.04442 Table 3 | external, protocol UNCLEAR (not in paper yet) |
| VL-OrdinalFormer 70.29% (own table 4: 69.80) | arXiv 2601.00879 | external, preprint, UNCLEAR (not in paper yet) |
| AGE-Net ACC 78.39%, QWK 0.9017 | arXiv 2601.17336 v3 Table 3, html read 2026-11-04; own patient-level split 2,891/619/620 patients | external, NOT COMPARABLE to the official test; paper.tex already cites it only for its own split |
| SAM-Swin 78.80% | none found | UNVERIFIABLE, not in paper |
| DINOv2 ViT-B/14 attn, 280 px, 3 seeds: raw acc 71.50%, CI 69.32--73.67, QWK 0.8764, macro-F1 0.7367, bal. acc 0.7419; tuned acc 72.58% (not headline) | `results/kaggle_runs/dinov2_attn_280_3seed/metrics.json` (from user's Kaggle results.zip, run log in the notebook output) | OK |
| DINOv2 vs ConvNeXt-S McNemar p 0.19; equal-weight ensembles 72.89% (3 models, p 0.92 vs ConvNeXt), 71.80% (ConvNeXt+DINOv2) | `paper/trace/dinov2_output.txt` via `paper/scripts/dinov2_assets.py` | OK |

## Added 2026-11-04 (Step 3 literature check; details in paper/LITERATURE_CHECK.md)

| Paper number | Source | Status |
|---|---|---|
| P(true KL left = right) 0.531, within 1 grade 0.821; model acc 78.1% (both knees same grade) / 66.8% (different); both wrong 9.8% vs 7.4% independent; 193 of 451 errors would match the other knee's true grade | `paper/trace/contralateral_descriptive_output.txt` via `paper/scripts/contralateral_descriptive.py` (ConvNeXt-S 3-seed `preds_test.csv`, test only, exploratory) | OK, not for the paper headline |
| Image-split vs participant-split effect +0.48 raw / +0.91 tuned (67.27/66.18 vs 67.75/67.09) | `results/kaggle_runs/baseline224/metrics.json`, `results/kaggle_runs/participant_split/metrics.json` | OK (2 seeds, scratch ResNet, within CI +-2.2) |
| Alkhatatbeh 2026: patient-wise split, 70.3-70.4%, QWK 0.881, '10-20 pt overestimate' claim | PMC12988769 / doi 10.1111/nyas.70254, search snippets only | external, SNIPPET, not read in full |
| Dual-Stream Wavelet Network fixed Haar 72.8% | doi 10.3390/fi18060304, snippet | external, SNIPPET |

## Added 2026-11-06 (convnext_s22k push run, results.zip lost)

| Paper number | Source on disk | Status |
|---|---|---|
| ConvNeXt-S ImageNet-22k (timm, 448 px, 3 seeds) raw acc 0.7325, tuned 0.7295, tuned kappa 0.8862 | results/kaggle_runs/convnext_s22k_448_3seed/notebook_log.txt (printed log only) | LOG ONLY. results.zip lost to a Kaggle timeout: no metrics.json, probs.npz or predictions, so no CI and no McNemar. Dataset mount was tommyngx/kneeoa (same counts). Not for use as a headline until reproduced with saved predictions. Difference from the audited 72.77: +0.48 pt, within the +-2.2 pt CI half-width. |

## Added 2026-11-06 (dinov2_attn_long, 25 epochs, 3 seeds, files saved)

| Paper number | Source on disk | Status |
|---|---|---|
| DINOv2 ViT-B/14 attn-pool 25 epochs, 280 px: raw acc 71.68 (CI 69.44-74.03), QWK 0.8754, macro-F1 0.7379, tuned acc 72.22 (not headline) | results/kaggle_runs/dinov2_attn_long_3seed/metrics.json, probs.npz, preds_test.csv | Clean (best-val-kappa checkpoints, probability-averaged 3-seed ensemble; test evaluated once). Per-seed test acc 72.34/70.53/69.44 (computed from probs.npz). vs the 12-epoch run (71.50): +0.18, exact McNemar p 0.84 (51/48). Doubling the epochs did not help. |

## Added 2026-11-08 (convnext_s22k re-run, files saved)

| Paper number | Source on disk | Status |
|---|---|---|
| ConvNeXt-S ImageNet-22k (timm, 448 px, 3 seeds): raw acc 0.7325 (CI 0.7107-0.7542), QWK 0.8862, balanced acc 0.7467, macro-F1 0.7471; tuned acc 0.7295 (not headline) | results/kaggle_runs/convnext_s22k_448_3seed/metrics.json, probs.npz, preds_test.csv, gap_table.csv | VERIFIED from saved files; supersedes the LOG ONLY row of 2026-11-06 (same 0.7325). Not yet in paper.tex. |
| convnext_s22k vs ConvNeXt-S (fb_in1k, 72.77): +0.48 pts, exact McNemar p = 0.5195 (55 base-only-correct, 63 s22k-only-correct, n = 1656) | computed from results/kaggle_runs/convnext_s_448_3seed/preds_test.csv and results/kaggle_runs/convnext_s22k_448_3seed/preds_test.csv (column pred_raw) | VERIFIED, not significant. Ad-hoc inline script; not saved under paper/scripts. |

## Added 2026-11-08 (Step-4 leftovers: limitations wording, results table tool)

| Paper number | Source on disk | Status |
|---|---|---|
| All 13 saved runs: raw acc, 95% CI, QWK, balanced acc, macro-F1, G1 recall, exact McNemar p against ConvNeXt-S 3-seed (72.77) and ConvNeXt-S 22k (73.25) | results/RESULTS_TABLE.md, generated by kaggle_ablation/collect_results.py (reads results/kaggle_runs/*/metrics.json and preds_test.csv); script commit 1563189 | VERIFIED (run 2026-11-08; convnext_s22k p=0.519 63/55 equals the earlier ad hoc value) |
| DINOv2 12 ep 71.50 vs 25 ep 71.68, McNemar p=0.84 (limitation (v) in paper.tex) | results/kaggle_runs/dinov2_attn_280_3seed and dinov2_attn_long_3seed; see section "Added 2026-11-06 (dinov2_attn_long ...)" above | VERIFIED earlier; note collect_results.py table gives p=0.266 vs 72.77 for the 25-ep run, a different comparison |
| Limitations (iii)/(iv): DINOv2 runs saved per-seed outputs and validation probabilities (probs.npz val (3,964,5)); ConvNeXt-S, EfficientNetV2-S, ResNet-50 runs did not | results/kaggle_runs/*/ (probs.npz present only in convnext_s22k_448_3seed, dinov2_attn_280_3seed, dinov2_attn_long_3seed) | VERIFIED by directory listing 2026-11-08 |

## Added 2026-11-22 (LLRD and multi-view runs, validation-only selection; final table in paper/RESULTS_FINAL.md)

| Paper number | Source on disk | Status |
|---|---|---|
| ConvNeXt-S 22k + LLRD 0.85 (3 seeds): raw acc 73.49 (CI 71.4-75.5), QWK 0.8846, bal. acc 0.7523, macro-F1 0.7506, G1 recall 0.527; McNemar vs 22k p 0.699 (32/28), vs 72.77 p 0.335 (71/59); tuned acc 74.09 (not headline), tuned McNemar vs 22k p 0.078 | results/kaggle_runs/convnext_s22k_llrd/ (metrics.json, preds_test.csv, probs.npz, gap_table.csv); table row in results/RESULTS_TABLE.md (collect_results.py, run 2026-11-22). Tuned p from an ad hoc script, not saved. | VERIFIED. Source: results.zip decoded from the user's notebook output (notebookb535922ff1.ipynb). |
| ConvNeXt-S 22k + multi-view (full image + central joint band, shared backbone, gated fusion; 3 seeds): raw acc 73.61 (CI 71.5-75.7), QWK 0.8864, bal. acc 0.7481, macro-F1 0.7464, G1 recall 0.490; McNemar vs 22k p 0.637 (59/53), vs 72.77 p 0.239 (68/54); tuned acc 73.19 (not headline), tuned McNemar vs 22k p 0.789 | results/kaggle_runs/convnext_s22k_mv/ (same four files); results/RESULTS_TABLE.md. Tuned p from an ad hoc script, not saved. | VERIFIED. Source: results.zip decoded from notebook92e62133c0 (1).ipynb. A duplicate extraction folder `convnext_s22k_mv/x/` was left behind (a safety hook blocked deleting it); delete it by hand. |
| Params: ConvNeXt-S 22k and 22k+LLRD 49.459 M; multi-view 50.639 M (+1.18 M) | paper/trace/params_llrd_mv.txt (build-stage log lines copied from the two notebooks) | VERIFIED for these arms only. EfficientNetV2-S, DINOv2, ResNet-50 and plain ConvNeXt-S (fb_in1k) counts are NOT traced. |
| Per-seed validation QWK (seeds 43/44/45): 22k 0.8699/0.8623/0.8646; LLRD 0.8675/0.8594/0.8620; multi-view 0.8637/0.8619/0.8598 | `seed_val_kappa` in each arm's metrics.json | VERIFIED. LLRD and multi-view are lower than 22k in all 3 seeds. |
| select_on_val.py (metric NLL fixed in advance, `--exclude dinov2_attn_280_3seed` and the duplicate `\x\` folder; 4 arms, val n 964, test n 1,656): validation acc / QWK / NLL: 22k 72.51 / 0.8702 / 0.6994; LLRD 71.99 / 0.8672 / 0.7074; multi-view 71.58 / 0.8610 / 0.7121; DINOv2-long 70.54 / 0.8603 / 0.7510. Greedy ensemble picked only convnext_s22k_448_3seed. Test (once): A (headline) = B = 73.25 (CI 71.1-75.4), QWK 0.8862; C equal-weight all arms 73.13 (CI 71.0-75.2), QWK 0.8856, McNemar vs B p 0.901 (31/33) | results/final_selection.json (written 2026-11-22; run once, the script refuses a second run without --force) | VERIFIED. The test folder is now used for the headline: no further selection. |
