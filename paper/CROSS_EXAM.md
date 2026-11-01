# Cross-examination (Reviewer 2 against our own work)

Evidence sources: `Downloads\kneeoadataset` (dataset), `Downloads\*.npy/json` (v5 outputs), `kaggle_ablation\base_cell1.py` (v5 code), `paper\paper.tex`, `RESULTS (1).md`. Checks run on 2026-10-31. Where a check could not be completed, it is marked UNVERIFIED.

## A. What is the claim?

Our training recipe (rotation pretraining, ResNet, focal loss, ordinal labels, CleanLab down-weighting) is not novel on its own. The only contribution a reviewer may accept is a **measured evaluation-protocol effect**: the validation split used for model selection and bias tuning shares participants with training (see D). This is not yet measured. Until the participant-split run finishes, the claim is a hypothesis.

Closest prior work: not verified. I did not search for prior papers on participant-grouped splits for KL grading. UNVERIFIED.

## B. Benchmark

- Official 1,656-image split, final (bias-tuned) ensemble: **65.94%** accuracy, kappa 0.825, 95% CI 63.65–68.18 (paper Table VI).
- EfficientNetB5 (pretrained, Momenpour 2025): **66.36%**, original labels (paper line 328).
- Difference: **-0.42 points**. We do not beat it. Raw (no bias) official: 66.61%, +0.25, which is inside the CI. No test (McNemar or bootstrap difference) has been run against EfficientNetB5. Not run.
- Kappa: EfficientNetB5 kappa is not reported in its source as far as I checked, so 0.825 cannot be compared with it. UNVERIFIED.
- Tiulpin 2018 (Sci Rep, verified via abstract search): accuracy 66.71%, quadratic kappa 0.83, trained on **MOST** and tested on 3,000 OAI subjects (5,960 knees), annotations from expert committee. Different training cohort and test set, so not comparable with our numbers. Whether it was trained from scratch was **not verified**; the abstract does not say. The god message's "from scratch on OAI" is not supported by what I read.
- Chen 2019 (verified via two sources): VGG-19 with ordinal loss, **69.7%** accuracy, MAE 0.344, YOLOv2 knee crop first, ImageNet-pretrained VGG-19 fine-tuned. Pretrained; test protocol differs from ours (knee localisation step).
- Afzall003 (from scratch, per paper): balanced accuracy 0.644, kappa 0.753 on official split. Our balanced accuracy 0.657, kappa 0.825 are higher. This is the only from-scratch comparison we have, and it uses different metrics for its headline. It is a single-author GitHub repo, not peer reviewed.

**Verdict on B:** we do not beat any pretrained accuracy on the official split. We beat one from-scratch baseline on balanced accuracy and kappa, on a single author's repo.

## C. Test set

- Hash check (MD5 of all 9,786 PNGs): **0 duplicate images**, within or across folders. auto_test is not a copy of test.
- Participant IDs (file name prefix; each participant has two knees):
  - train 2,889 IDs (5,778 images, exactly 2 per ID); val 413; test 828; auto_test 811.
  - train and val share **0** IDs. train and test share **0**. train and auto_test share **0**. val and test share 0, val and auto_test 0.
  - test and auto_test share **811** IDs: the auto_test participants also appear in the test folder, with their other knee.
- Conclusion: the 4,008 set is clean with respect to training at participant level. Inside the 4,008 set, participants are shared (test/auto_test), which inflates the independence of the 4,008 number. **Headline should be the official 1,656 (test folder only).** The 4,008 number can be reported as secondary.
- Naming: the 4,008 set includes the `val` folder, which is different from our 867-image validation split. Paper should rename one of them to avoid confusion.

## D. Leakage (our validation split)

- Our 867-image validation split is a random stratified 15% of the 5,778 train folder (StratifiedShuffleSplit, random_state=42, by image).
- Reproduced the split from file names and labels (same class-wise sorted order as the code): **737 of 867 (85.0%)** validation images have their other knee in the 4,911 training images. 737 of 802 validation participants are also in training.
- Caveat: reproduced from file names, not checked against the saved split indices from the Kaggle run. The 4,911 / 867 counts match.
- Effect on our results: validation was used for checkpoint choice (EMA kappa) and per-class bias tuning. Both can be optimistic. Size of the effect: **not measured yet**. That is what the participant-split run does.
- Does the official test share participants with train? **No** (0 shared IDs). So the official 1,656 test result is not affected by this leakage. Only the validation-based choices are.
- `kaggle_ablation/00_audit_participants.py` was run only on synthetic data earlier. On the real dataset I ran the equivalent check in Python above, with the same result for train/test/val. It did not print the 85% figure, which came from a separate reproduction.

## E. Self-supervised step

- Checked in code: `base_cell1.py` passes `Xtr` (the 4,911 training images, from `tr_pos`) into `pretrain_rotation`, and CleanLab OOF uses `Xtr` too. Validation and test images are not passed to rotation pretraining.
- Labels are not used in rotation pretraining (rotation labels are generated from the images).
- Verdict: **no leak from validation or test into rotation pretraining**. The claim is supported by code reading, not by a run.

## F. Numbers: paper vs files

| Item | Paper says | Files say | Status |
|---|---|---|---|
| Ensemble size | 4 seeds (43–46) | 2 seeds in Downloads (`d_s1`, `d_s2`); `RESULTS (1).md` lists d_s1–d_s4 | **Mismatch**: seeds 3–4 files not found |
| Raw ensemble, all 4008 | 65.82% | 65.62% (2-seed average, recomputed from `probs_*_test.npy`, sorted order) and `metrics_v5.json` raw 0.656 | **Mismatch** |
| Raw kappa, all 4008 | 0.819 | 0.821 (`metrics_v5.json`), 0.8209 (recomputed) | **Mismatch** (small) |
| Tuned ensemble, all 4008 | 65.67% | `metrics_v5.json` tuned 65.64% | **Mismatch** |
| Tuned kappa | 0.813 | 0.811 (`metrics_v5.json`) | **Mismatch** |
| Bias vector | (0.2, 0.1, −0.1, 0.2, −1.4) | (0.1, 0.0, 0.0, 0.5, −1.0) in `metrics_v5.json` | **Mismatch** |
| Per-seed test accuracy, seed 1 | 65.54 | 64.92 (recomputed, TTA probs) | **Mismatch** (may be no-TTA; unverified) |
| Per-seed test accuracy, seed 2 | 64.87 | 65.89 (recomputed) | **Mismatch** |
| Per-seed best val kappa, seed 2 | 0.823 | 0.8105 (`models_index.json`, `d_s2`) | **Mismatch** |
| Chart raw accuracy (v5) | — | `version_comparison_v5` shows 0.666; `metrics_v5.json` 0.656 | **Mismatch** in the chart |
| G1 F1 (raw) | 0.31 (text) / 0.33 (RESULTS table) | 0.338 raw, 0.319 tuned (`metrics_v5.json`) | **Mismatch** between paper and RESULTS |
| CleanLab down-weighted images | 988 | 965 (from `sample_weights (1).npy`) | **Mismatch** |
| Architecture comparison (12 models, MixedKernelNet, DenseNet) | Table IV | Files for those models not in Downloads | UNVERIFIED |
| Official split, final | 65.94% / κ 0.825 | Not recomputable: 4-seed final run files absent | UNVERIFIED |
| Test set composition | 4,008 = val + test + auto_test | Folder counts match (826+1656+1526 = 4008) | OK |
| Split 4,911 / 867 | as stated | Reproduced exactly | OK |
| Hardware / time | T4, 2.71 h | No log in Downloads | UNVERIFIED |

Conclusion: **no number in the paper's results section can be traced to a file on disk**, except the 2-seed recomputation, which does not match the paper's 4-seed numbers. Every results number needs a source before publication.

## G. What would beat the benchmark?

- Honest probability that from-scratch reaches 69.7% on the official split: **about 10%** (revised down from 20% after the recomputation above). Basis: our best official raw is 66.6% (4 seeds, paper) and about 66.2% (2 seeds, recomputed). Gap is 3–4 points. No from-scratch method in the deep-research results closes it.
- Cheapest test: 320px input, 4 seeds, same recipe, validation-only selection. Cost ~3–4 Kaggle GPU hours (about 2–3× the 224 run per model). Expected gain: small.
- Mixup, TTA, ensembling: TTA and ensembling already in place. Mixup untested on this dataset; one preprint (DisMix) reports it but uses pretrained weights.
- Ordinal loss: already in place. CORAL/CORN: one single-author run where QWK rose but balanced accuracy fell; not from-scratch verified.
- Deep-research (two workflows) found **no verified from-scratch method** above 70% on this dataset. For G1 specifically, no from-scratch improvement found.

**Verdict on G:** we cannot beat 69.7% from scratch with the current evidence. The cheapest test is 320px with 4 seeds, about 3–4 GPU hours.

## H. Fallback framing

Publishable claim that remains: **a participant-grouped evaluation protocol for the Kaggle knee OA dataset, with a measured effect on from-scratch results, plus a clean from-scratch baseline on the official split.** Requires the participant-split run to finish.

Venue fit (honest): workshop or a regional/conference track. Not Q2/Q1 on current evidence. Q3 journal is plausible if the leakage effect is large and the protocol is clearly described. I have not checked venue lists, so this is a judgement, not a verified fit.

## I. Kill list (most likely rejection causes, in order)

1. **Headline claim does not match the files.** 4-seed numbers in the paper have no source on disk, and the 2-seed files give different numbers. Fix first: find the 4-seed outputs or re-run and rewrite every number from one source.
2. **Validation leakage (85% of validation shares participants with training) and bias tuning on that validation.** Reviewers will ask for a participant-grouped split. Fix second: run the participant-split experiment and report both.
3. **No beat of the benchmark, and no ablations.** The paper claims "comes within 0.5 points" of pretrained, but reviewers will read it as "does not beat". Fix third: reframe the claim, and add the ablation presets (the notebook already exists).

## Decisions needed from the human

- Approve Kaggle GPU time: participant-split run ~2 h; 320px 4-seed run ~3–4 h.
- Decide which framing the paper takes (see H).
- Locate the 4-seed run outputs (seeds 3–4 and the 4-seed `ft_*.pt`), or agree to re-run.

## J. Two leads from the WaveFusion-Net paper (human's other paper, under review at IEEE NIGERCON 2026)

Read: `UPLOAD_334\334.pdf` (full) and `APP\LATEX_PAPER\PAPER.pdf` (pages 1–6 only). No text copied.

**Lead 1: SHA256-verified leakage-free split proofs**
- Dataset gives participant IDs: yes (5+ digit ID in file name, R/L knee; 4,130 R, 4,130 L).
- Doable: hash the sorted file list of each participant-grouped split. CPU only, minutes, 0 GPU hours.
- Novelty: low. Hashing split lists is reproducibility practice; a reviewer will not count it as a contribution.
- Their leakage point is useful for us: their validation is a random 10% of training pairs, so frames from the same GoPro sequence can sit in train and val. Same pattern as our 85% participant leakage. Cite this as the analogy, not the hashes.
- Recommendation: **adopt as a reproducibility appendix.** Do not claim it as novel.

**Lead 2: dual-branch spatial + Haar wavelet, gated fusion, NAFBlock backbone, from scratch**
- Closest prior work: MWCNN (Liu 2018) and SDWNet (Zou 2021), both wavelet CNNs for restoration; CogSENet (arXiv 2606.30030, cited in their paper) for explicit frequency fusion. One knee-OA search found no wavelet + CNN KL-grading paper (UNVERIFIED: one search only).
- Their own evidence is weak: the wavelet branch adds +0.14 dB (GoPro) and +0.04 dB (RealBlur-J), single runs. Their paper says the high-frequency path gets no gradient (3.72M of 9.48M parameters, 39%).
- Cost (estimate, not measured): 19.57 GMACs at 192 px, versus our 5.3M-parameter ResNet. Expect 2–4× our per-seed time, about 6–12 Kaggle GPU hours for 4 seeds.
- Realistic knee gain: at most about 0.5 points. Our two seeds already differ by about 1 point (64.9% vs 65.9%), so 2 seeds cannot show it.
- Recommendation: **drop as the main model.** Run as an ablation only if GPU time remains after the participant-split run.

**Overlap risk:** 334.pdf is under review. Reusing its text or figures in the knee paper risks a double-submission issue. Cite it where the method is referenced.
