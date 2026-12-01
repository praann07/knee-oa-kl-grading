# Knee Osteoarthritis Grading from X-rays: a Careful Audit

**Authors:** M. Som Praneeth, Charith Dasari. Department of Artificial Intelligence and Engineering, Amrita Vishwa Vidyapeetham, Coimbatore.

This page explains, in plain language, what was done in this repository, what the results are, and what they do and do not show.

---

## 1. The problem in one paragraph

Knee osteoarthritis (OA) is wear of the knee joint. Doctors grade it on an X-ray with the **Kellgren-Lawrence (KL) scale**: five grades, from **G0** (no OA) to **G4** (severe OA). Doctors often disagree by a grade, so the labels themselves are noisy. We train neural networks to predict the KL grade from a knee X-ray, using the public knee dataset of Chen (2018) with its official split. The official test folder has **1,656 images**. The official training folder (5,778 images) is split by us into 4,814 training and 964 validation images, keeping both knees of one person on the same side of the split.

## 2. What we set out to do (and what we did not)

Many papers report higher and higher accuracy on this dataset, but they change several things at once (network, image size, ensembling, how the data is split), and some choose their final model using the **test** labels. That makes the numbers hard to compare.

So this work is an **audit under one clean recipe**, not a new method:

- The test set is used **once**, only to report the final number. Nothing was tuned on it.
- Model choice is made on a separate **validation** set only. The validation split is "participant-grouped": both knees of the same person stay together, so the same patient never appears in both training and validation.
- Every number in the paper is traced to a file in this repository (`paper/NUMBER_TRACE.md`).
- We do **not** claim a state-of-the-art result, a best result, or an efficient model. Section 5 explains why.

## 3. Main result

On the official test set of 1,656 images, the model chosen on validation data alone is **ConvNeXt-Small pretrained on ImageNet-22k, an ensemble of 3 training runs (seeds), input size 448 px**:

| | Value |
|---|---|
| Test accuracy | **73.25%** (95% confidence interval 71.1 to 75.4) |
| Quadratic weighted kappa (QWK) | 0.8862 |
| Balanced accuracy / macro F1 | 0.7467 / 0.7471 |
| Parameters | 49.46 million |
| Errors that are only one grade off | 416 of 443 (94%) |

Accuracy is the share of images where the predicted grade equals the doctors' grade. QWK is a score from 0 to 1 that gives partial credit for being close (predicting G2 when the truth is G3 is a smaller mistake than predicting G0). Higher is better for both.

### All models we trained (official test set, 1,656 images)

The last column is a paired significance test (McNemar) against the headline model. A value above 0.05 means the test set cannot tell the two models apart.

| Model | Params (M) | Seeds | Acc. % | 95% CI | QWK | Bal. acc | Macro F1 | G1 recall | p vs headline |
|---|---|---|---|---|---|---|---|---|---|
| ResNet from scratch, image split | 5.31 | 2 | 67.27 | 64.9-69.5 | 0.8399 | 0.6720 | 0.6762 | 0.365 | <0.001 |
| ResNet from scratch, participant split | 5.31 | 2 | 67.75 | 65.4-70.0 | 0.8426 | 0.6830 | 0.6841 | 0.378 | <0.001 |
| ResNet-50 pretrained | not traced | 4 | 69.02 | 66.8-71.1 | 0.8606 | 0.7124 | 0.7206 | 0.503 | <0.001 |
| ResNet-50 + Haar wavelet, gated | not traced | 4 | 69.57 | 67.3-71.9 | 0.8686 | 0.7244 | 0.7237 | 0.527 | <0.001 |
| DINOv2 ViT-B/14, 25 epochs | not traced | 3 | 71.68 | 69.4-74.0 | 0.8754 | 0.7427 | 0.7379 | 0.534 | 0.090 |
| EfficientNetV2-S | not traced | 3 | 72.16 | 70.0-74.5 | 0.8804 | 0.7388 | 0.7382 | 0.507 | 0.195 |
| ConvNeXt-S, ImageNet-1k | not traced | 3 | 72.77 | 70.5-74.9 | 0.8837 | 0.7456 | 0.7502 | 0.510 | 0.519 |
| **ConvNeXt-S, ImageNet-22k (headline, chosen on validation)** | 49.46 | 3 | **73.25** | 71.1-75.4 | 0.8862 | 0.7467 | 0.7471 | 0.540 | reference |
| ConvNeXt-S 22k + layer-wise learning-rate decay | 49.46 | 3 | 73.49 | 71.4-75.5 | 0.8846 | 0.7523 | 0.7506 | 0.527 | 0.699 |
| ConvNeXt-S 22k + multi-view (full image + joint band) | 50.64 | 3 | 73.61 | 71.5-75.7 | 0.8864 | 0.7481 | 0.7464 | 0.490 | 0.637 |

How to read this:

- The three top rows (73.25, 73.49, 73.61) are **statistically indistinguishable** (p between 0.64 and 0.92). The last two scored slightly higher on the test set but were **not** chosen, because the choice was made on validation data first, and on validation they were slightly worse. Switching to them after seeing the test score would be selecting on the test set.
- "G1 recall" is the share of true G1 (doubtful OA) images found. G1 is the hardest grade for every model we tried.
- Validation selection (four candidate arms, validation negative log-likelihood, a script run once; lowest wins): 22k 0.6994, 22k+LLRD 0.7074, 22k+multi-view 0.7121, DINOv2 0.7510. Details: `paper/RESULTS_FINAL.md`, `results/final_selection.json`.

## 4. Other findings

- **The participant-grouped split made almost no difference.** Training the same small ResNet with an image-level versus a participant-grouped validation split changed test accuracy by 0.48 points (67.27 to 67.75), which is inside the noise. This is a small check (one small network, two seeds) and does not settle the question for other models.
- **Wavelet fusion gave no measurable gain.** A gated Haar-wavelet branch looked helpful after two seeds, but once the control had the same number of seeds there was no real gain, on two networks. We report it as a null result.
- **Where the errors are.** 94% of the headline model's errors are one grade off, mostly between G0/G1 and G1/G2. This fits noisy labels, not necessarily a weak model.
- **The official test folder shares no participant with training** (checked).
- **Other knee of the same person.** Descriptive only, from the test labels: the two knees of one person have the same grade 53.1% of the time and are within one grade 82.1% of the time. We drew no conclusion from it.

## 5. Where we stand against published work (Table V of the paper)

**Table V. Published accuracies on the 5-class KL task and what we verified. Accuracies are as reported by the cited sources and were not reproduced. †: preprint identified by arXiv number only; numbers read from the abstract or tables and not otherwise checked.**

| Source | Acc. (%) | Model type | Status (our verification) |
|---|---|---|---|
| *Reported on the official or the standard split; protocol documented or unclear* | | | |
| Momenpour and Abu Mallouh 2025 | 66.36 | single EfficientNetB5 | Original labels; read from a search snippet only |
| Chen et al. 2019 | 69.7 | single VGG-19 | Abstract read; OAI baseline images; full protocol not checked |
| KneeXNeT† (arXiv:2412.07526) | 70 / 72 | single DenseNet-161 / ensemble | 7:1:2 split; test and selection protocol unclear |
| Yong et al. 2022 | 70.2 | single DenseNet-161 | Number as reported by Pi et al. 2023 and Jeong and Lee 2025; original not re-read |
| Sekhri et al.† (arXiv:2307.04442) | 70.17 | single Swin transformer | Protocol unclear |
| VL-OrdinalFormer† (arXiv:2601.00879) | 70.29 | vision-language model | Protocol unclear; its own table lists 69.80 |
| Jain et al. 2024 | 71.74 | single OsteoHRNet | Split not checked |
| Jeong and Lee 2025 | 71.86 | single CLIP ViT-B/16 | Split not checked |
| **This work, validation-selected headline** | **73.25** | ConvNeXt-S 22k, 3-seed ensemble | Official test; validation-only selection; one evaluation |
| This work, ImageNet-1k ConvNeXt-S | 72.77 | ConvNeXt-S, 3-seed ensemble | Official test; validation-only selection |
| *Not comparable to an official-test number* | | | |
| Pi et al. 2023 | 76.93 | six-model ensemble | Public code scores model combinations on the test labels; final selection script not read; not used as a target |
| Ben Ammar et al. 2026 | 76.3 | two-stream network | Own five-fold patient-isolated cross-validation |
| Li et al. 2026 (AGE-Net) | 78.39 | ConvNeXt-Base with Fourier module | Own patient-wise split of OAI; its own ConvNeXt-Base baseline is 71.32 |
| Momenpour and Abu Mallouh 2025 | 82.07 | EfficientNetB5 | Relabelled and outlier-filtered data, scored against relabelled test labels |
| Tiulpin et al. 2018 | 66.71 | Siamese CNN | Trained on OAI, tested on an external cohort (MOST); kappa 0.83 |

What this table says, honestly:

1. Among published numbers we could trace on the official or standard split (66.4 to 72%), our 73.25% sits at or just above the top. The gap to the nearest ones is smaller than the width of our own confidence interval (about 2.2 points each way), many of their protocols are unverified, and several are single networks while ours is a 3-network ensemble. We therefore say "on par with", not "better than".
2. The only higher number on the official task that we examined, 76.93% (Pi et al. 2023), comes from code that scores model combinations against the **test labels**. We do not claim to match or beat it, and we do not claim it is wrong, because we did not read their final selection script.
3. Other high numbers use their own splits, cross-validation or relabelled data, so they cannot be compared with an official-test number.
4. We did not re-run any published method. No row is fully verified.

**Why no "state-of-the-art" or "efficient" claim:** accuracy differences of this size are not resolvable on this test set, and our only small model (the 5.31 M-parameter ResNet from scratch) is 5.5 points below the headline. We have no evidence that a smaller model can close that gap.

## 6. Honest limits

- One dataset, no external validation. The test confidence interval is about plus or minus 2.2 points.
- Each run prints its test score when it finishes, so the order in which we tried arms was not blind to earlier test scores. Only the final choice among the four candidates used validation data alone.
- "3 seeds" means one averaged ensemble. We did not save per-seed test scores for several runs, so we cannot show seed-to-seed spread for them.
- Parameter counts are traced for the scratch ResNet and the three 22k ConvNeXt-S models only. Other counts are marked "not traced".
- The full list (14 items) is in the "Limitations and Future Work" section of the paper. The items to double-check before submission are at the top of `paper/PAPER_DRAFT_2026-12-02.md`.
- This is a research study, not a medical device.

## 7. Where to find things

| What | Where |
|---|---|
| **The paper (PDF, 9 pages)** | `paper/paper_v4.pdf` (source: `paper/paper_v4.tex`) |
| Paper in the MIDL conference format (PDF) | `paper/midl/paper_midl_v4.pdf` |
| The paper as a Markdown draft with the check list | `paper/PAPER_DRAFT_2026-12-02.md` |
| Final results table (all numbers, with the validation selection) | `paper/RESULTS_FINAL.md` |
| Results of every run, with paired tests | `results/RESULTS_TABLE.md` |
| Where every number in the paper comes from | `paper/NUMBER_TRACE.md` and `paper/NUMBER_TRACE_NEW_ROWS_v4.md` |
| Survey of published accuracies and what we could verify | `paper/FAIR_SOTA_TABLE.md` |
| A plain list of all work done and the status of each item | `paper/WORK_AND_RESULTS_LIST.txt` |
| Raw outputs of each Kaggle run (predictions, metrics) | `results/kaggle_runs/<run name>/` |
| Training code and Kaggle notebooks | `kaggle_ablation/` (notebooks are `KNEE_OA_RUN_<arm>.ipynb`) |
| Figures used in the paper | `paper/figures/` |
| Remaining plan and experiments not yet run | `ROADMAP.md` |

Training was done on free Kaggle GPUs. The test set is the official 1,656-image folder of the dataset.

## 8. Status

- The headline result, the comparison table and the paper draft are complete and use only numbers traced to files.
- **The paper text in this repository was drafted with an LLM assistant.** The target conference (MIDL 2027) does not allow LLM-written substantive text, so the authors must rewrite the abstract, introduction, related work, discussion, limitations and conclusion in their own words before submitting. The numbers, tables and figures can be reused as they are.
- The MIDL body length (about 16 to 17 pages in the conference template) has to be cut to the page limit during that rewrite.
