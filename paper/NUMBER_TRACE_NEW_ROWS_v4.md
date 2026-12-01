# NUMBER_TRACE: new rows needed for paper_v4 (2026-12-02)

Rows to append to `paper/NUMBER_TRACE.md` (this file does not edit it). R = repo root `resnet_only_kaggle`.
Status: OK = read from a file; DERIVED = arithmetic on file values, working shown; UNVERIFIED = no file; keep out of the paper or flag.

## A. Headline model, from `results/kaggle_runs/convnext_s22k_448_3seed/metrics.json`

| Number in paper_v4 | Source | Status |
|---|---|---|
| Headline acc 73.25, CI 71.1-75.4, QWK 0.8862, bal acc 0.7467, macro F1 0.7471 | metrics.json `test_raw` (acc .7325, ci [.7107,.7542], kappa_quadratic .8862, bal .7467, mF1 .7471); also RESULTS_FINAL.md Table 1 | OK |
| G1 recall 0.540 (0.5405) | metrics.json per_grade G1 recall | OK |
| Per-class recall G0 .803, G1 .541, G2 .694, G3 .834, G4 .863; G1 F1 .474 | metrics.json per_grade (recall .8028/.5405/.6935/.8341/.8627; G1 f1 .4741) | OK |
| Confusion matrix [[513,116,10,0,0],[89,160,46,1,0],[9,96,310,32,0],[0,7,24,186,6],[0,0,0,7,44]] | metrics.json confusion (rows reference G0..G4, cols predicted) | OK |
| 1,213 correct; 443 errors | sum of diagonal 513+160+310+186+44 = 1213; 1656-1213 = 443; 1213/1656 = .7325 matches `test_raw` | DERIVED |
| 416 errors off by one grade (93.9%) | 116+89+46+96+32+24+6+7 = 416; 416/443 = .939 | DERIVED |
| 27 errors off by two grades; 0 off by three or four | G0->G2 10, G2->G0 9, G1->G3 1, G3->G1 7 = 27; entries (0,3),(0,4),(1,4),(2,4),(3,0),(4,0),(4,1),(4,2) and mirror are all 0; 416+27 = 443 | DERIVED |
| Within one grade 1,629/1,656 = 98.4% | 1213+416 = 1629; 1629/1656 = .9837 | DERIVED |
| One-grade errors by boundary: G0-G1 205, G1-G2 142, G2-G3 56, G3-G4 13 | 116+89; 46+96; 32+24; 6+7; total 416 | DERIVED |
| 296 G1 images: 89 predicted G0, 46 predicted G2 (and 1 G3) | confusion row 2 (89,160,46,1,0) | OK |
| Seeds 43/44/45; per-seed val QWK .8699/.8623/.8646; ensemble weights .335/.3321/.3329 | metrics.json `seeds`, `seed_val_kappa`, `ensemble_weights` | OK |
| Checkpoint `convnext_small.fb_in22k_ft_in1k_384` (fallback `convnext_small.fb_in22k_ft_in1k`); img 448, gamma 2.0, ord_lambda 0.05, lr 1e-4, batch 16, epochs 20, split participant | metrics.json `weights_source`, `config` | OK |
| Head lr 1e-3, EMA 0.998, warm-up 3 epochs, weight decay 2e-2 for the timm arms | NOT in metrics.json. Assumed equal to the 1k ConvNeXt script. | UNVERIFIED: read `kaggle_ablation/KNEE_OA_PUSH_RUN.py` before submission (marked `% VERIFY` in paper_v4.tex) |
| Bias-tuned test acc: headline 72.95 (metrics.json says .7295), LLRD 74.09, mv 73.19 | `test_bias_tuned` in each arm's metrics.json; secondary only | OK (check LLRD/mv files before quoting) |

## B. Differences and paired tests

| Number | Source | Status |
|---|---|---|
| 73.25 - 67.75 = 5.50 (headline vs scratch participant) | arithmetic on RESULTS_TABLE rows | DERIVED |
| 73.25 - 69.02 = 4.23 (headline vs R50 4-seed) | arithmetic | DERIVED |
| 72.77 - 69.02 = 3.75 (ConvNeXt-S 1k vs R50 4-seed) | arithmetic; p .0001, discordant 152/90 (NUMBER_TRACE line 12; RESULTS_TABLE) | DERIVED / OK |
| 73.25 - 72.77 = 0.48 (22k vs 1k) | arithmetic; p .519, discordant 63 (22k only) / 55 (1k only) = RESULTS_TABLE `(63/55)` | DERIVED / OK |
| Split effect 0.48 = 67.75 - 67.27 | NUMBER_TRACE lines 14, 47 | OK (same number as 22k vs 1k by coincidence) |
| p vs headline: scratch participant <.001 (119/210), R50 4-seed <.001 (85/155), EffNetV2-S .195 (77/95), DINOv2 25 ep .090, 1k .519, LLRD .699 (32/28), mv .637 (59/53) | RESULTS_TABLE.md McNemar column and bracket pairs; RESULTS_FINAL.md Table 1 | OK for the pairs seen in RESULTS_TABLE (lines 5-8, 14, 15-17); `.090` DINOv2 25 ep, `.195` and `<.001` for scratch image split and R50+wavelet: re-read column before submission |
| LLRD vs mv p .922 | RESULTS_FINAL.md | OK |
| Supplementary p: R50 2-seed vs headline <.001, R50+wavelet 2-seed .048, DINOv2 12 ep .053, CNX-1k 1-seed .661, CNX-1k+wavelet 1-seed .375 | RESULTS_TABLE.md / RESULTS_FINAL.md supplementary rows | OK (re-read column) |
| McNemar form: p vs headline = exact (binomial); the 2026-11 audit p-values (.54, .66, .42, .90, .0001, .82, .92, .17) = chi-square with continuity correction | RESULTS_TABLE.md header line 21 (exact); NUMBER_TRACE earlier rows | UNVERIFIED: confirm which form each saved script used; text states both |
| "About fourteen pairwise tests, not corrected" | count of p-values reported against the headline and in the audit | DERIVED (approximate; recount) |
| Candidate C (equal-weight 4 arms): 73.13, CI 71.0-75.2, QWK .8856, mF1 .7434, G1 .5203, p .9007 (31/33) vs B | `results/final_selection.json`; RESULTS_FINAL.md | OK (re-read G1/mF1 in final_selection.json) |
| Table val: 22k 72.51/.8702/.6994; LLRD 71.99/.8672/.7074; mv 71.58/.8610/.7121; DINOv2 25 ep 70.54/.8603/.7510. Macro F1 and G1 recall columns of this table | `results/final_selection.json`, RESULTS_FINAL.md Table 2 | acc/QWK/NLL OK; mF1 .7499/.7493/.7379/.7361 and G1 .6114/.5714/.5829/.5657: UNVERIFIED here, re-read RESULTS_FINAL.md Table 2 and `final_selection.json` |
| Per-seed val QWK LLRD .8675/.8594/.8620; mv .8637/.8619/.8598; 22k .8699/.8623/.8646 | NUMBER_TRACE lines 78-86; arm metrics.json `seed_val_kappa` | OK |
| 964 validation images; 4,814 training images from 2,407 participants; 482 validation participants | NUMBER_TRACE (participant split rows) | OK (earlier audit) |
| 1,656 test images, class counts 639/296/447/223/51 | RESULTS_TABLE / NUMBER_TRACE; confusion row sums match | OK |

## C. Parameter counts

| Number | Source | Status |
|---|---|---|
| Scratch ResNet 5,309,765 | NUMBER_TRACE line 23; `paper/NOTES.md` line 41 | OK |
| 22k and LLRD 49.459 M; mv 50.639 M (gate +1.180 M) | `paper/trace/params_llrd_mv.txt`; NUMBER_TRACE lines 78-86 | OK |
| EffNetV2-S, DINOv2, R50, ConvNeXt-S 1k parameter counts | none | UNVERIFIED (table shows "---") |
| mv "1.43x compute" | removed from paper_v4 (it was an estimate) | removed |
| Compute / GPU of 22k, LLRD, mv arms | not recorded in the files read | UNVERIFIED (stated as such in the paper) |

## D. Comparison table and literature (all from `paper/FAIR_SOTA_TABLE.md`, dated 2026-11-04, plus the cited papers)

| Number | Source | Status |
|---|---|---|
| Momenpour 66.36 (orig labels) / 82.07 (relabelled) | FAIR_SOTA_TABLE; read from a search snippet | UNVERIFIED (flagged in table) |
| Chen 2019 69.7; KneeXNeT 70/72; Yong 70.2; Sekhri 70.17; VL-OrdinalFormer 70.29 (own table 69.80); Jain 71.74; Jeong 71.86 | FAIR_SOTA_TABLE | OK as reported; none re-run |
| Pi 2023 76.93 (F1 .7665), repository commit 460ba09, files `OAI-KL/ensemble_combinations.py`, `main.py`, `main_optuna.py`, `make_csv.py` | FAIR_SOTA_TABLE / earlier code read (commit listing) | OK for what was read; final-selection script not read |
| Ben Ammar 76.3 (CI 71.6-80.8), AGE-Net 78.39 (own baseline 71.32) | FAIR_SOTA_TABLE | OK as reported |
| **Tiulpin 66.71, kappa .83: trained OAI, tested on external cohort (MOST)** | FAIR_SOTA_TABLE + web search 2026-12; **old `paper.tex` said "3,000 OAI subjects"; v4 drops the 3,000 count** | CORRECTION; human to confirm |
| Excluded/unverified: SAM-Swin 78.80, ConvNeXt-Tiny 83.1 (relabelled), Inception-ResNet-V2 91.03 (original-image 72.03), ResNet-18 94.48 (omitted) | FAIR_SOTA_TABLE | OK as reported |
| Afzall003 balanced acc .644, QWK .753 | FAIR_SOTA_TABLE | OK |
| Alkhatatbeh 2026: ~70% internal; "10-20 points" overestimate | search-result summary only, full text not read | UNVERIFIED (stated in text and Limitation ix) |
| Reader-agreement kappa 0.56 (Gossec 2008) | cited paper; verify the exact figure | UNVERIFIED here |
| GBD 595 million OA 2020 | cited paper | UNVERIFIED here |

## E. Other-knee numbers

| Number | Source | Status |
|---|---|---|
| 53.1% same grade, 82.1% within one grade (828 participants) | label-only, earlier audit (NUMBER_TRACE) | OK |
| 78.1% (880 images same grade) / 66.8% (776 differ), 9.8% both wrong vs 7.4% independent | from the earlier 72.77 ConvNeXt-1k predictions (not the headline); NUMBER_TRACE | OK for the old model; NOT recomputed for the headline |

## F. Things to confirm before submission
1. `% VERIFY` training hyper-parameters of the three 22k arms (A, row 12).
2. Exact vs chi-square McNemar per quoted p-value (B).
3. Table 2 (validation) macro F1 and G1 columns (B).
4. Per-seed test accuracies for 22k arms (not saved in the files read).
5. Any "3 seeds" row is one ensemble; no seed spread exists for it.
6. Tiulpin correction (D).
