---
title: "Participant-Grouped Evaluation of Knee Osteoarthritis Severity Grading: Measuring Leakage, Comparing Scratch and Pretrained Models, and Testing a Wavelet-Gated Fusion Module"
author: "Som Praneeth (CB.SC.U4AIE24029), Amrita Vishwa Vidyapeetham"
date: "Mini paper proposal, 31 October 2026"
---

# 1. Title, abstract and contributions

**Status legend used throughout.** Every claim carries one label:
`VERIFIED` = checked in a file or a fetched source; `PRIOR EXISTS` = found in prior work; `NOT FOUND` = not found after the search named; `PLANNED` = a hypothesis to be tested, never a result; `VERIFY` = still to be checked.

**Abstract.** Kellgren-Lawrence (KL) grading assigns a knee X-ray to one of five severity grades (G0 to G4). The public Kaggle knee-OA dataset (9,786 radiographs, derived from the Osteoarthritis Initiative, OAI) contains two knees per participant. Most published work, including our own earlier runs, splits images at random. That places the same participant on both sides of a split. We propose to (i) measure how much this inflates validation-based model selection and bias tuning, using a participant-grouped split; (ii) compare a from-scratch ResNet with an ImageNet-pretrained ResNet-50 under the same grouped protocol; (iii) test whether the contralateral (other) knee of the same participant helps grade the knee in question; and (iv) test a Haar-wavelet gated fusion module, adapted from the authors' own WaveFusion-Net work, as an ablation. We do not claim to beat published benchmarks. The headline metric is accuracy, balanced accuracy and quadratic kappa on the official 1,656-image test folder, which shares no participant with training. Results will be reported as measured, with bootstrap confidence intervals and paired McNemar tests.

**Contributions, ranked.** Each is labelled with its evidence status. The full prior-art table is in Section 3.

1. **Measured effect of participant leakage** on validation-based model selection and bias tuning for from-scratch and pretrained KL grading. `PRIOR EXISTS` for the practice of grouping by patient (one arXiv paper states it, Section 3.2). `NOT FOUND` for a measured effect size. Our reproduction shows 737 of 867 validation images (85%) have their other knee in training. The effect size is `PLANNED`.
2. **Contralateral-knee model at test time.** A grading model that receives the other knee of the same participant as a second input. `PRIOR EXISTS` for contralateral input for *progression* (BikNet). `NOT FOUND` for *KL grading* after one targeted search. Feasible on the test folder: it has 1,656 images from 828 participant IDs. Exact pairing is `VERIFY`.
3. **Wavelet-gated fusion on a pretrained backbone (ablation only).** A Haar wavelet branch with gated fusion, adapted from WaveFusion-Net. `PRIOR EXISTS` for wavelet CNNs in general (MWCNN, SDWNet, WaveCNet) and for wavelet inputs on radiographs (McIntosh et al. 2022). `NOT FOUND` for gated Haar fusion on knee radiographs for KL grading. The gain in the source paper is small and from single runs (Section 5.3). Status: weak. Keep as an ablation, not a headline claim.

**Dropped.** A conformal-prediction contribution and a label-noise soft-label contribution were in the earlier brief. Both overlap with prior work (Section 3.4), so they are optional checks only.

# 2. Problem and gap

**Task.** Five-class KL grading (G0 to G4) from a single knee radiograph. KL grading is ordinal and subjective. Inter-reader disagreement is large, and grades G1 and G2 are the hardest to separate (`PRIOR EXISTS`: the difficulty is noted in the 2026 cascade deep-metric-learning paper cited in Section 3.2).

**Data.** The Kaggle knee-OA dataset holds 9,786 grayscale 224 x 224 PNG files in four folders (`VERIFIED`, our folder count):

| Folder | Images | Participant IDs | Note |
|---|---|---|---|
| train | 5,778 | 2,889 | exactly 2 images per ID |
| val | 826 | 413 | |
| test | 1,656 | 828 | official test; shares 0 IDs with train |
| auto_test | 1,526 | 811 | all 811 IDs also appear in test (other knee) |

Participant IDs come from the file name (a run of five or more digits; each file ends in R or L for the knee side). Checks run on this session: 0 duplicate images by MD5 hash across all 9,786 files; 0 participant overlap between train and val, test or auto_test.

**The gap.** Two gaps are open.

- *Protocol gap.* Random image-level validation puts a participant's two knees on opposite sides of the split. We measured this for our own pipeline: 737 of 867 validation images (85.0%) have their other knee in training (`VERIFIED` from file names; a reproduction, not the saved split indices). No published KL paper we checked states the size of this effect. Section 3.2 gives the search.
- *Comparison gap.* The published pretrained numbers and our from-scratch numbers are not measured under one protocol. Section 7 lists the protocols we could read.

**Why it matters.** Validation is used for checkpoint choice (EMA kappa) and for per-class bias tuning. Both can be optimistic when validation shares participants with training. The official test folder is not affected by this specific leak, because it shares no participant with train. The protocol question therefore matters most for model selection, not for the headline test number.

# 3. Prior work and novelty check

## 3.1 Search log

Searches were run on 31 October 2026 with the web search tool (standard mode). Search terms are quoted so the work can be repeated.

- S1: "knee osteoarthritis KL grading deep learning patient-level split data leakage same patient both knees"
- S2: "bilateral knee contralateral image deep learning Kellgren-Lawrence osteoarthritis grading"
- S3: "conformal prediction ordinal knee osteoarthritis grading prediction sets"
- S4: "Northcutt confident learning estimating uncertainty in dataset labels soft labels"
- S5: "wavelet CNN knee X-ray osteoarthritis classification frequency domain" and a repeat with "wavelet transform CNN knee osteoarthritis Kellgren-Lawrence grading X-ray"
- S6: "wavelet attention radiograph classification pretrained CNN Haar wavelet gated fusion medical image"
- S7: "WaveCNet wavelet convolutional neural network image classification Haar pretrained backbone medical radiograph"
- S8: "Scientific Reports 2023 knee osteoarthritis Kellgren-Lawrence ensemble 76.9% accuracy 5-fold cross-validation"
- S9: "Momenpour 2025 EfficientNetB5 knee osteoarthritis Kellgren-Lawrence 66.36% accuracy"
- S10: "RadImageNet pretrained weights knee radiograph license download availability"
- Page reads (web-fetch): Momenpour 2025 full text (PMC12154171); Pi 2023 (Nature, login wall, not read); Chen 2019 code repository (GradingKneeOA).

Search engines return abstracts and snippets. Where a claim rests on a snippet, it is marked.

## 3.2 Participant leakage and grouped splits (contribution 1)

- *Practice exists.* One arXiv paper on OAI baseline radiographs states that both knees of one patient were kept in the same split "to prevent any data leakage" (S1). The paper is not identified in the snippet (`VERIFY`).
- *Not found:* a measured effect size of leakage on KL accuracy (S1, S2). No paper we read reports one.
- *Clinical cross-cohort testing exists.* A study trained on OAI and tested on MOST, which avoids shared participants by design (S1). This is a cohort split, not a within-dataset grouped split.
- *Unclear splits in the protocols we read.* Momenpour 2025 uses a "pre-split" train/validation/test partition and does not say whether participants are grouped (`VERIFIED` by fetch). Chen 2019's code provides no split files and gives no patient-level information (`VERIFIED` by fetch). Pi 2023 could not be read (publisher login wall).

## 3.3 Contralateral knee (contribution 2)

- BikNet pairs a target knee with its contralateral knee as an auxiliary view. Its stated aim is progression prediction, not KL grading (S2). Venue and year are `VERIFY`.
- A 2016 study used 4,446 OAI baseline images with KL grades for both knees (S2). It used bilateral images, but the snippet does not show a bilateral model.
- A 2025 bilateral radiograph CAD system uses DenseNet-121 on raw bilateral images (S2). Its task is not stated in the snippet.
- `NOT FOUND`: a test-time model that grades one knee using both knees for KL grading (S2).

## 3.4 Conformal and ordinal methods (dropped as contributions)

- The SSC (University of Toronto) work "Conformal Ordinal Prediction under Noisy Labels for Radiographic Knee Osteoarthritis Severity Grading" builds conformal prediction sets on ordinal KL grades with a noise model across adjacent grades (S3). It is a conference abstract; we read no full text. `PRIOR EXISTS`.
- AGE-Net (arXiv 2601.17336, January 2026) uses an evidential ordinal head with selective prediction on KL grading (S3). `PRIOR EXISTS`.
- Yong et al. (2022) added an ordinal regression module with cut-points for KL grading (S3). `PRIOR EXISTS`.
- Confident learning (Northcutt, Jiang and Chuang, JAIR 2021) estimates label noise and supports cleaning (S4). We already use it (CleanLab). Turning its output into soft labels is an ablation, not a contribution.

## 3.5 Wavelets in radiographs and in CNNs (contribution 3)

- *General wavelet CNNs (`PRIOR EXISTS`).* MWCNN (Liu et al., CVPR Workshops 2018) uses multi-level wavelets for restoration, as listed in the WaveFusion-Net reference list. SDWNet (Zou et al., ICCV Workshops 2021) uses wavelets only in reconstruction. WaveCNet (Li et al., CVPR 2020) replaces down-sampling with a DWT and is evaluated on ImageNet, with a public code repository (S7).
- *Radiographs (`PRIOR EXISTS`).* McIntosh et al. (2022, arXiv) feeds DWT high-frequency components into CNNs for chest radiographs and reports gains (S6). `VERIFY` the title and venue.
- *Radiograph dual-stream wavelet fusion (`PRIOR EXISTS`).* Ammar (ETASR 2026) proposes a dual-stream wavelet-fusion network with adaptive wavelet selection for rheumatoid arthritis radiographs (S6). `VERIFY` the details. Its selector chooses among wavelets; ours uses a fixed Haar basis.
- *Knee KL grading with wavelet CNNs (`NOT FOUND`).* Searches S5 found only wavelet-plus-classical-classifier work on knee X-rays, for example a wavelet-plus-random-forest study on 50 OAI images (88% accuracy, a small and unreplicated result).
- *Human's own work (under review).* WaveFusion-Net (Mamidala et al., IEEE NIGERCON 2026, under review) combines a spatial branch with a Haar branch and gated fusion for deblurring. We cite it as the source of the module. No text is copied.

## 3.6 Pretrained knee models and their protocols

See Section 7.2 for the full comparison table.

# 4. Data and protocol

**Source.** The Kaggle "knee osteoarthritis dataset with severity grading" (9,786 images). Momenpour et al. describe it as a public Kaggle dataset with a pre-split train, validation and test partition, 5,780 / 826 / 1,656 images (`VERIFIED` by fetch; their train count is 5,780, ours is 5,778, a difference of two images to be explained in the reproduction, `VERIFY`).

**Splits we use.**

- *Official test (headline):* the 1,656-image test folder, 828 participant IDs, 0 shared with train. Used once, at the end, for each arm. No tuning on it.
- *Image-level validation (current v5 pipeline):* a random stratified 15% of the 4,911 images of train-minus-validation (4,911 training images, 867 validation images). Reproduced from file names. 85% of validation participants appear in training.
- *Participant-grouped validation (new):* `StratifiedGroupKFold` with 6 folds, one fold as validation, both knees of a participant kept on the same side. Fold choice is fixed by seed. Validation size is about one sixth of the training folder.
- *Duplicates:* checked by MD5; none.

**Leakage checks.** Participant overlap is counted for every split that is used. Overlap between train and test is reported as 0 in every run; overlap between train and validation is reported for the image-level and grouped splits, so the effect can be read directly from the logs.

**Metrics.** Accuracy, balanced accuracy, quadratic-weighted kappa, macro F1, per-grade recall and F1, and the confusion matrix. Bootstrap 95% confidence intervals over the test folder (2,000 resamples, `PLANNED`). Paired McNemar test between arms on the official test. No test-set tuning: bias vectors are chosen on validation only (the tuning objective is macro F1, as in the v5 code).

# 5. Model architecture

## 5.1 Current from-scratch model (code-verified)

Read from `kaggle_ablation/base_cell1.py` (the v5 training cell):

- Input: 224 x 224 grayscale, replicated to 3 channels. GPU augmentation in [0, 1] space (`VERIFIED` in code): rotation ±15°, translation ±10%, zoom 0.85–1.15, horizontal flip (p = 0.5), gamma 0.74–1.35, brightness and contrast ±20%, light noise up to 0.03, random erasing. The final intensity normalisation range is `VERIFY` in `prep_batch`.
- Stem: 3x3 convolution to 64 channels, batch norm, ReLU, 2x2 max-pool. Output 112 x 112.
- Stage 1: two residual blocks at 64 channels, 112 x 112.
- Stage 2: stride-2 3x3 convolution to 128 channels, then two residual blocks, 56 x 56.
- Stage 3: stride-2 convolution to 256 channels, then two residual blocks, 28 x 28.
- Stage 4: stride-2 convolution to 256 channels, then one residual block, 14 x 14.
- Global average pool, then a head: linear 256 to 256 (no bias), batch norm, ReLU, dropout 0.4, linear 256 to 5.
- Parameters: **5,309,765**. We re-counted this by transcribing the architecture into a standalone script (`VERIFIED`; the earlier v5 log was not on disk).

Training recipe (code-verified constants):

- Rotation-prediction pretext task, 15 epochs, on training images only (no labels).
- CleanLab label-issue detection (5-fold out-of-fold, 35 epochs per fold). Flagged images are down-weighted to 0.3 and none are removed. The number of down-weighted images is `VERIFY`: the v5 weights file has 965, the paper says 988.
- Focal loss with gamma 2, inverse-frequency class weights, ordinal soft labels (0.15 of the mass spread to neighbouring grades), and an ordinal mean-squared term whose weight ramps to 0.05.
- AdamW, learning rate 1e-3, weight decay 2e-2, 3 warm-up epochs then cosine decay, weight EMA decay 0.998, 80 fine-tuning epochs, 4 seeds.
- Inference: flip test-time augmentation; ensemble weighted by validation kappa; per-class bias tuned on validation.

## 5.2 Track A: from-scratch baseline (kept as an arm)

Same architecture and recipe as 5.1, trained on the grouped split. This is the baseline for every from-scratch comparison.

## 5.3 Track B: ImageNet-pretrained backbone (new)

- Backbone: **torchvision ResNet-50, ImageNet weights**, replacing the from-scratch trunk. Chosen over EfficientNet-B5 (the Momenpour baseline, heavier) and ConvNeXt-Tiny because (a) it is the same family as our from-scratch model, so the comparison isolates pretraining; (b) it fits a Kaggle T4 at 224 px with batch size 32 (`VERIFY` on Kaggle); (c) its weights are standard and their licence is clear (`VERIFY` the exact weight file on Kaggle).
- Head: global average pool, dropout, linear to 5 grades; the same loss and ordinal terms as 5.1.
- Input: grayscale replicated to 3 channels, ImageNet mean and standard deviation (not the [-1, 1] range).
- Training: 20 to 30 epochs, learning rate 1e-4 for the backbone and 1e-3 for the head, same ensemble and bias procedure.
- *Medical encoders.* RadImageNet has ResNet-50 weights, but the published models cover CT, MRI and ultrasound, not radiographs. Its licence is reported as MIT on one mirror and CC BY 4.0 on another (S10), so the licence is `VERIFY`. We do not use it in the primary track. It is an optional arm only if the weights load on Kaggle and the licence is confirmed.

## 5.4 Wavelet-gated fusion module (contribution 3, ablation)

Source of the method: the authors' WaveFusion-Net (NIGERCON 2026, under review). The module is described here in our own words; no text is copied.

- *Haar decomposition.* A fixed, non-trainable 2D Haar transform with stride 2 gives four sub-bands per channel: LL (coarse structure), LH (horizontal edges), HL (vertical edges), HH (diagonal detail). The four filters are stored as buffers, not learned.
- *Wavelet branch.* The LL band goes through a residual pair of 3x3 convolutions and a 1x1 projection to match the backbone's channel count at that scale.
- *Gated fusion (CrossBranchFusion).* Backbone features F and wavelet features W are projected by 1x1 convolutions to s and w. A sigmoid gate g = sigmoid(conv1x1(concat[s, w])) decides, per channel and per location, how much to keep from each branch. The output is conv1x1(g * s + (1 - g) * w). Applied at two scales of the backbone (stride 8 and stride 16).
- *Optional NAF-style block.* The source paper also uses a block with layer norm, depthwise convolution and a SimpleGate (element-wise product of two channel halves). Not used in the first pass; add only if the gated fusion shows any gain.
- *Known weakness in the source (`VERIFIED` from the paper's limitations section).* The high-frequency sub-bands are computed but not passed to the fusion. About 39% of that model's parameters get no gradient. We fix this in our version by routing HL, LH and HH through the wavelet branch, or drop them and say so. The ablation must state which.

The module adds roughly 0.1 to 0.5 million parameters on top of the backbone (`PLANNED`; count when built).

## 5.5 Diagram

Figure 1 (`paper/figures/fig_proposal_architecture.png`) shows Track A (solid) and the four proposed variants (dashed). A second figure for Track B and the wavelet module is planned for the final draft.

# 6. Experiments

## 6.1 Ablation matrix

The full matrix is {scratch, pretrained} x {plain, wavelet-gated} x {random split, participant-grouped split} = 8 cells. Each cell is one arm. Image arms and loss arms change one factor at a time from the baseline cell.

| ID | Arm | Change (one factor) | Hypothesis | Metric | Seeds | GPU h (estimate) | Feeds |
|---|---|---|---|---|---|---|---|
| A0 | scratch, random split | none (v5 recipe) | baseline reference | all | 2 (have v5 outputs for 2) | 0 (re-use) or ~1.5 | Gate 1 |
| A1 | scratch, grouped split | split | selection on grouped validation changes test-independent metrics by a measurable amount | acc, kappa, bias shift | 4 | ~2 | Gate 1 |
| B0 | pretrained, random split | ResNet-50 ImageNet | pretrained improves over scratch | acc, kappa | 2 | ~1.5 | Gate 2 |
| B1 | pretrained, grouped split | split | leakage effect is also present for pretrained models | acc, kappa, bias shift | 4 | ~2 | Gate 2 |
| C1 | pretrained + wavelet, grouped | Haar gated fusion | gated fusion adds accuracy | acc, balanced acc, per-grade recall | 4 | ~2 | ablation only |
| I1 | CLAHE (clip 3, 8x8) | input contrast | helps G1 recall | per-grade recall, bal acc | 2 | ~1 | Gate 3 |
| I2 | percentile stretch (1-99) | input contrast | helps dark images | same | 2 | ~1 | Gate 3 |
| I3 | 320 px input (resize from 224; no new pixels) | input size | none expected from resizing alone | same | 2 | ~1.5 | Gate 3 |
| L1 | rare grades: class-balanced sampler | sampler on current loss | helps G1 | per-grade recall, F1 | 2 | ~1 | Gate 4 |
| L2 | ordinal-heavy loss (weight 0.5, gamma 0) | loss | helps ordinal consistency | QWK, G1 F1 | 2 | ~1 | Gate 4 |
| X1 | contralateral pair model (grouped) | second input = other knee | other knee adds information | acc, kappa | 4 | ~3 | Contribution 2 |

**Hours are estimates, not measurements.** The earlier 2.7-hour run time for four scratch seeds is `VERIFY`: no log exists on disk. The first pilot measures real times; the table is then updated.

## 6.2 Budget and cuts (Kaggle free quota only)

Kaggle's free GPU allowance is commonly cited as about 30 GPU hours per week (`VERIFY` on the account page). Plan within that:

- Pretrained arms are cheaper than the from-scratch recipe: no CleanLab run and no rotation pretraining. Reuse the CleanLab weights (computed on the 224 px v5 split) only for the random-split arms; recompute for the grouped split if time allows, or drop CleanLab in the grouped arms and say so.
- Cut first: L2 (ordinal-heavy) and I3 (320 px). Their expected gains are small and I3 adds no information.
- Keep: A1, B0, B1 and the headline arms. These carry the paper.
- Seeds: 2 seeds for screening arms, 4 seeds for arms that enter the final table.

## 6.3 Statistics

- Bootstrap 95% CI for each metric on the official test (2,000 resamples over images). `PLANNED`.
- Paired McNemar test between arms on the official test, with the arm's seeds averaged into one ensemble prediction per image.
- Grad-CAM for 20 test images per grade, as a sanity check that the model looks at the joint (not at text or borders). `PLANNED`.

# 7. Baselines and an honest comparison

## 7.1 Our numbers

| Source | Setting | Accuracy | Kappa | Status |
|---|---|---|---|---|
| v5 scratch, 2-seed recompute from `probs_*_test.npy` | official test, raw | 65.62% | 0.821 | `VERIFIED` from files |
| `metrics_v5.json`, raw | all 4,008 | 65.6% | 0.821 | `VERIFIED` |
| Paper (`paper.tex`) | official test, bias-tuned | 65.94% | 0.825 | `NO SOURCE`: the four-seed files are absent. To be re-run. |

The numbers in the paper do not trace to files (earlier cross-examination). The re-run replaces them.

## 7.2 Published comparisons and their protocols

| Work | Model, data | Reported | Protocol we could read | Comparable to us? |
|---|---|---|---|---|
| Momenpour and Abu Mallouh, *Diagnostics* 2025 (DOI 10.3390/diagnostics15111332) | EfficientNetB5, ImageNet-pretrained; Kaggle dataset | 66.36% on original test labels (baseline); 82.07% after CleanLab relabelling | Pre-split 5,780 / 826 / 1,656; patient grouping not stated | Yes for the 66.36% (same official test size and labels). **No** for 82.07%: test labels were changed. |
| Chen et al., *CMIG* 2019 (DOI 10.1016/j.compmedimag.2019.06.002) | YOLOv2 knee detection, then VGG-19 with ordinal loss; ImageNet initialisation (as reported) | 69.7% accuracy, MAE 0.344 | Code gives no split files; dataset on Mendeley (56rmx5bjcr); split not described in the code | Not verified. Includes a detection step. |
| Pi et al., *Scientific Reports* 2023 (DOI 10.1038/s41598-023-50210-4) | ensemble of CNNs; 8,260 OAI images | 76.93% accuracy, F1 0.7665 | Could not be read (publisher login). Cross-validation mentioned in the brief, not confirmed. | No: different image set (8,260 vs 9,786) and unknown split. |
| ResNet-101 result cited to Mohammed et al., *Diagnostics* 2023 | ResNet-101 on Kaggle set | 69% (as cited in Momenpour) | Not read | Not verified. |
| Xception transfer-learning study (snippet) | Xception, ImageNet-based, dataset unclear | 67.8% accuracy, kappa 0.55 | Not read | Not verified (dataset unclear). |
| Tiulpin et al., *Scientific Reports* 2018 (DOI 10.1038/s41598-018-20132-7) | Siamese CNN trained on MOST, tested on 3,000 OAI subjects (5,960 knees) | 66.71% accuracy, quadratic kappa 0.83 | Different training cohort and test set | Not directly; cross-cohort. |
| Afzall003 GitHub repo (single author; from scratch) | ResNet-style, Kaggle data | balanced accuracy 0.644, kappa 0.753 | Not peer reviewed | Yes for from-scratch comparison, with that caveat. |

**What the table says.**

- The 66.36% EfficientNetB5 baseline is the only pretrained number on the same official test folder with the same 1,656 images. It is the most direct comparison we have.
- The 82.07% figure is not a fair comparison: the labels of the test set were changed.
- The 76.93% (Pi 2023) and 69% (ResNet-101) figures cannot be compared without their split protocols.

## 7.3 The protocol re-evaluation claim (checked, does not survive for the headline test)

We set out to test whether published pretrained numbers were inflated by participant leakage. The check:

- Momenpour 2025 uses the official pre-split test folder. Our check shows that folder shares 0 participant IDs with train. So its official-test number is not inflated by train-to-test participant leakage.
- Their validation selection is not described. If their validation is random, validation-based selection could be optimistic. This cannot be shown from the text (`VERIFY` from full text).
- Chen 2019 and Pi 2023 do not state their split. We could not verify either.

**Verdict.** The claim that published pretrained headline numbers are inflated by leakage does **not** survive. The claim that *validation-based selection* in published work may be inflated is open and not checked. Our own measurement (Contribution 1) is the way to test that.

## 7.4 Our honest position

We do not claim to beat 69.7% (Chen 2019), 76.93% (Pi 2023) or any pretrained result under a different protocol. We will compare on the official test folder against the 66.36% baseline, and against our own from-scratch arm under the same protocol.

# 8. Goals and gates

**Success tiers.**

- **Tier A (must have):** the leakage effect on validation-based selection and bias tuning is measured, with a confidence interval, for the from-scratch arm (A0 vs A1) and the pretrained arm (B0 vs B1).
- **Tier B (target):** Tier A, plus one method contribution with a significant gain (paired McNemar, p < 0.05, on the official test) over its matched baseline. Candidates: the contralateral pair model (X1), or the wavelet-gated module (C1).
- **Tier C (stretch):** Tier B, plus at least 68% accuracy on the official test folder, with the protocol stated.

**Gates.**

- **Gate 1 (after A0, A1):** if the grouped-split gap is below about 1 accuracy point, stop the leakage claim and report a course-level study. Otherwise continue.
- **Gate 2 (after B0, B1):** compare pretrained and scratch under the same grouped protocol. If pretrained does not beat scratch, the pretrained track is reported as a negative result.
- **Gate 3 (after the image arms):** report which contrast arm, if any, improves G1 recall with a CI that excludes zero.
- **Gate 4 (final):** if official-test accuracy is at least 68%, say so with the CI. If not, keep the protocol framing.

**Probability statement (no precision invented).** The only comparable pretrained number on the same official test is 66.36%. Our from-scratch headline is 65.94% (unverified, to be re-run). Reaching 68% would need a gain of about 1.6 points over the best pretrained baseline reported under this protocol. Nothing in the evidence above shows that gain, and the pretrained arm has not been run. We rate reaching 68% as unlikely until the pretrained arm is measured, and we do not state a number beyond that judgement. The gate is the measured arm (Gate 4).

# 9. Risks and threats to validity

1. **Protocol risk.** Our validation split may change the final numbers. Mitigation: report both splits and the gap.
2. **Labels.** Grades are expert-assigned and disagree between readers. The test labels are the dataset's labels. Mitigation: report per-grade metrics and a confusion matrix; do not describe the labels as ground truth.
3. **Single dataset.** Results apply to this Kaggle dataset only (derived from OAI). No external validation. Mitigation: state this as a limit.
4. **Compute.** Kaggle quota could block the eight-cell matrix. Mitigation: the cut order in 6.2.
5. **Module adaptation.** The wavelet module comes from a deblurring model whose high-frequency path receives no gradient. Mitigation: fix the routing and report the change.
6. **Reporting.** Numbers in the earlier paper draft do not trace to files. Mitigation: re-run everything and trace each number to a file before submission.

# 10. Timeline and compute

| Week | Work | Output |
|---|---|---|
| 1 | Freeze v5 facts; build grouped split; pilot A1 (timing) | number trace table; pilot timing |
| 2 | A0, A1 (4 seeds); gate 1 | leakage gap with CI |
| 3 | B0, B1; C1 if gate 2 passes | pretrained vs scratch table |
| 4 | Image arms I1, I2; loss arms L1 | contrast and rare-grade results |
| 5 | X1 (contralateral pair) | contribution 2 result |
| 6 | Statistics, Grad-CAM, final tables; write-up | draft |

Compute: Kaggle free quota only, as in Section 6.2. No paid compute.

# 11. Venue targets

- **Course report or workshop track (fit: high).** Matches a leakage-measurement study with honest limits.
- **Regional or conference track on medical imaging (fit: medium, `VERIFY`).** Depends on Gate 1 and Gate 2.
- **Journal (fit: low now).** Needs Tier B results and a second dataset or external validation.

Venue lists were not checked (`VERIFY`).

# 12. References

Verified by search or fetch in this session unless marked.

1. Tiulpin A, et al. (author list `VERIFY`). Automatic knee osteoarthritis diagnosis from plain radiographs: a deep learning-based approach. *Scientific Reports*, 8:1727, 2018. doi:10.1038/s41598-018-20132-7.
2. Chen P, Gao L, Shi X, Allen K, Yang L. Fully automatic knee osteoarthritis severity grading using deep neural networks with a novel ordinal loss. *Computerized Medical Imaging and Graphics*, 75:84-92, 2019. doi:10.1016/j.compmedimag.2019.06.002.
3. Momenpour S, Abu Mallouh A. Optimizing CNN-based diagnosis of knee osteoarthritis: enhancing model accuracy with CleanLab relabeling. *Diagnostics*, 15(11):1332, 2025. doi:10.3390/diagnostics15111332.
4. Pi Y, et al. Ensemble deep-learning networks for automated osteoarthritis grading in knee X-ray images. *Scientific Reports*, 13:22887, 2023. doi:10.1038/s41598-023-50210-4. (Title and DOI verified; protocol not read.)
5. Northcutt CG, Jiang L, Chuang IL. Confident learning: estimating uncertainty in dataset labels. *Journal of Artificial Intelligence Research*, 70, 2021. (Verified by search; arXiv:1911.00068.)
6. Li Q, Shen L, Guo S, Lai Z. Wavelet integrated CNNs for noise-robust image classification. *CVPR*, 2020. (Verified by search; first author as listed; `VERIFY` author list.)
7. Liu P, Zhang H, Zhang K, Lin L, Zuo W. Multi-level wavelet-CNN for image restoration. *CVPR Workshops*, 2018, pp. 773-782. (Taken from the WaveFusion-Net reference list; not searched.)
8. Zou W, Jiang M, Zhang Y, Chen L, Lu Z, Wu Y. SDWNet: a straight dilated network with wavelet transformation for image deblurring. *ICCV Workshops*, 2021, pp. 1895-1904. (Taken from the WaveFusion-Net reference list; not searched.)
9. Mamidala SPB, Reghunath LC, Imoize AL, Tomazzoli C, Randieri C. Dual-branch spatial-wavelet fusion for blind image deblurring. *IEEE NIGERCON 2026*. Under review. (Source of the module in Section 5.4. No text copied.)
10. McIntosh et al. Discrete wavelet transform inputs to CNNs for chest radiographs. arXiv, 2022. `VERIFY` title and venue.
11. Ammar. Dual-stream wavelet-fusion network for rheumatoid arthritis radiographs. *ETASR*, 2026. `VERIFY` details.
12. AGE-Net: evidential ordinal regression for knee OA grading. arXiv:2601.17336, 2026. `VERIFY` authors.
13. Conformal ordinal prediction under noisy labels for radiographic knee OA severity grading. Conference abstract, SSC, undated. `VERIFY` venue and authors.
14. BikNet: bilateral knee network for OA progression. `VERIFY` venue and year.
15. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*, 2016. (Standard reference; not searched.)
16. Deng J, et al. ImageNet: a large-scale hierarchical image database. *CVPR*, 2009. (Standard reference; not searched.)
17. RadImageNet: an open radiologic deep learning research dataset for effective transfer learning. Found in search S10 (`VERIFY` authors and venue).
