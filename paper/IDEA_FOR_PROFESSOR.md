# Knee X-ray severity grading: a plan to push past 73%, and an honest 80% estimate

Draft for discussion with the supervisor. Written 2026-11-18. Planning document only: no training was run for it, `paper.tex` was not touched, nothing was pushed.
Note on MIDL 2027: its policy bans LLM-written substantive text in submissions. This file is an internal planning note, not submission text. Any paper text must be written by the authors.

Terms: **KL** = Kellgren-Lawrence grade (0 healthy … 4 severe). **QWK** = quadratic weighted kappa (agreement score that punishes far-off grades more). **OAI** = Osteoarthritis Initiative (US knee cohort). **MOST** = Multicenter Osteoarthritis Study. **JSN** = joint-space narrowing. **LLRD** = layer-wise learning-rate decay. **EMD** = earth-mover distance loss. **CORN** = rank-consistent ordinal regression loss.

Source tags: **[read]** = I read the abstract or page; **[snippet]** = search-result summary only; **[memory]** = from my own background knowledge, not re-checked this session. Anything tagged only [memory] must be verified before it goes into a paper.

---

## 1. Problem

Grading knee X-rays on the KL scale is the standard in osteoarthritis research. Public deep-learning papers on the Chen/Kaggle benchmark (5,778 training and 1,656 official-test images, 5 grades) report anywhere from ~66% to ~77% test accuracy, but the numbers are not comparable:

- The highest published figure we checked, Pi et al. 2023 (76.93%), picked its ensemble using the test labels (`ensemble_combinations.py:111`) and used image-level folds. It is not a fair target. (Verified in our own audit, `paper/FAIR_SOTA_TABLE.md`.)
- Our clean result (model and ensemble chosen on a participant-grouped validation split only, test scored once): ConvNeXt-S 448 px **72.77%** (95% CI 70.5–74.9, QWK 0.884); ConvNeXt-S with ImageNet-22k weights **73.25%** (CI 71.07–75.42, QWK 0.886; McNemar p = 0.52 against 72.77, i.e. the same). EfficientNetV2-S 72.16%, DINOv2 ViT-B 71.50–71.68%, ensembles 72.89–72.95%. Wavelet fusion: no gain. Numbers: `paper/NUMBER_TRACE.md`, `results/RESULTS_TABLE.md`.

So ten different networks and recipes land in a 71–74% band. That plateau is the problem to explain or break.

## 2. What the 80% target means in numbers (derived from our confusion matrix)

Confusion matrix of the 73.25% model (rows = true grade, `results/kaggle_runs/convnext_s22k_448_3seed`): `[[513,116,10,0,0],[89,160,46,1,0],[9,96,310,32,0],[0,7,24,186,6],[0,0,0,7,44]]`.

- 80% of 1,656 = 1,325 correct. Today 1,213 are correct, so **112 more of the 443 errors (25%) must be fixed**.
- 416 of 443 errors (94%) are off by one grade. 347 (78%) sit on the grade 0↔1 (205) and 1↔2 (142) boundaries, the boundaries readers disagree on most.
- Grade 1 recall is only about 54%.

Fixing a quarter of all errors, mostly on boundaries that humans themselves disagree on, is the whole job.

## 3. What reader agreement tells us (the "ceiling")

- Swiecicki et al. 2022 (MOST, 5 radiologists): average pairwise QWK between readers **0.748**; model-vs-reader **0.769**; model accuracy 71.90% against MOST grades, QWK 0.907. arXiv 2207.12521 **[read]**.
- Gu et al. 2022: "remarkably high inter-reader variability" in KL grading. arXiv 2203.08914 **[read]**.
- A 2025 external-dataset study of KL deep learning reports mean weighted kappa 0.75 between all human reader pairs and 0.77 between model and each radiologist (Osteoarthritis and Cartilage Open; same figures as Swiecicki, may be the same data) **[snippet]**. Grade 1 and 2 are the weak points: one study cites kappa of only 0.08–0.18 for intermediate grades among orthopaedic surgeons and radiologists **[snippet]**. A summary cites a mean agreement of 0.72 over 24 studies **[snippet, secondary]**.
- Important limit of this argument: **our model's QWK on the Chen test set is 0.886, already well above the 0.75 reader-pair figure.** The Chen/OAI labels come from central readers (Boston University, OAI project 15) **[snippet]** and may be more self-consistent than a random pair of clinic readers. I found **no source giving exact-agreement or kappa for the OAI central readers themselves**. So the ceiling for this dataset is unknown. The QWK numbers do not prove a ceiling at 73%; they only say a ceiling below 100% exists and that boundary grades are noisy.

## 4. Evidence on what helps (and what probably does not)

| Lever | Evidence | My expectation here |
|---|---|---|
| Stronger / medical foundation encoders (RAD-DINO, BiomedCLIP, DINOv2-L, DINOv3, SKELEX, OrthoFoundation) | RAD-DINO: image-only self-supervised pretraining matches language-supervised models, scales with data (2401.10815 **[read]**). OrthoFoundation (2601.18250) and SKELEX (2602.03076) claim gains on knee-OA grading but give **no KL accuracy in the abstracts** **[read]**. Against: Rajamohan 2026 (2603.24903) found self-supervised pretraining on OAI/MOST did **not** beat ImageNet initialisation **[read]**. Our own DINOv2-B: 71.5–71.7%, below ConvNeXt-S. | 0 to +1 point |
| Ordinal / soft-label / uncertainty heads | ClinNet (2601.17315): evidential ordinal head, QWK 0.892, acc 0.768, protocol unchecked. AGE-Net (2601.17336): evidential ordinal regression on ConvNeXt, own split. Soft labels for KL (2605.28176). CLIP-KOA (2504.19443): 71.86%. All **[read]**. | 0 to +1 point |
| Noise-robust training (sample selection, label relaxation) | Self-Relaxed Joint Training (2410.21885): ordinal noisy-label method, tested on colitis and retinopathy, **not on knee KL** **[read]**. | 0 to +1 point, untested on knee |
| Anatomy-aware features (JSN, osteophytes) | Knee-xRAI (2604.23435): JSN is the dominant feature, hybrid QWK 0.844 on 8,260 OAI images **[read]**. Gu: localisation + CNN + JSN segmentation reaches radiologist level **[read]**. | small; our crops are only 224 px |
| Multi-scale / both-knee context | Jain 2021 attentive multi-scale CNN (2106.14292) **[read]**; Swiecicki uses PA + lateral views of the same knee **[read]**. Our descriptive test: copying the other knee's grade gives only 53.1% accuracy (oracle), so the contralateral knee alone is a weak signal (`paper/LITERATURE_CHECK.md` §3b). | 0 to +0.5 point |
| Ensembling | Measured by us: +0.2 point (72.89–72.95 vs 72.77, p ≥ 0.17). | ~0 |
| **More training data from OAI** (other visits, all participants) | Not measured by anyone I found for this benchmark. Four times more knees is the only lever that attacks the data limit rather than the architecture. | 0 to +2 points, optimistic; needs access approval |

Caveat for resolution: the benchmark images are pre-cropped to 224×224. Feeding 448 px is upsampling and adds no pixels of information. "Higher-resolution joint-space crops" can only help by matching the pretrained networks' input scale, not by adding detail. A real resolution gain needs the full OAI radiographs (extra data, section 8).

## 5. Proposed approach (working name: *Ceiling-aware multi-view ordinal model*)

What we do, exactly:

1. Keep the clean protocol: participant-grouped validation split (train 4,814 / val 964 images; 2,407 / 482 participants), all choices made on validation, the 1,656 test images scored once.
2. Replace the backbone question with a controlled comparison under that protocol: ConvNeXt-S/B/V2 (ImageNet-22k), Swin-B, DINOv2-L, RAD-DINO, BiomedCLIP vision tower.
3. Add a noise-aware ordinal head and a multi-view input, tested one change at a time.
4. **Quantify the label-noise ceiling** (new analysis, section 7, step E0) and report accuracy next to it.

Architecture:

```
                      one knee crop (224x224, grayscale -> 3ch)
                                      |
        +-----------------------------+-----------------------------+
        |                             |                             |
   V1: full crop                V2: central joint-band        V3 (optional): other knee of
   resized to 448               (middle ~50% of height,       the same participant,
                                 full width), resized to 448   flipped to same orientation
        |                             |                             |
        +-------- shared backbone (ConvNeXt / DINOv2-L / RAD-DINO; LLRD fine-tune) -----+
                                      |
                        per-view feature vectors f1, f2, (f3)
                                      |
                     gated attention fusion  (weights from [f1;f2;f3])
                                      |
                                  fused feature
                      +---------------+----------------+
                      |                                |
             ordinal head (CORN or EMD)        evidential head (uncertainty)
                      |                                |
          soft-label loss: Gaussian smoothing      "uncertain" flag for boundary
          over neighbouring grades (sigma 0.5)     grades (0/1, 1/2)
                      \_______________ total loss ______/
inference: horizontal-flip TTA, 3 seeds, probability averaging,
           ensemble weights picked by greedy search on VALIDATION log-loss
```

Why each part is there:
- Soft neighbouring-grade labels and ordinal losses match the error structure in section 2 (94% of errors are off by one).
- The joint-band view feeds the network the area readers actually use (JSN, osteophytes) at the scale the pretrained model expects.
- The contralateral view is optional and only enters after the 53.1% oracle result says it carries a little signal.
- The uncertainty head is for the noise-ceiling analysis (are errors concentrated where the model is unsure and readers disagree?), not for accuracy.

## 6. What is new compared with prior work

| Work | What it does | Gap relative to ours |
|---|---|---|
| Pi et al. 2023 (76.93%) | Eight-network ensemble | Ensemble chosen on test labels; image-level folds; not a fair target (verified) |
| ClinNet 2601.17315; AGE-Net 2601.17336 | Evidential ordinal heads, medial-lateral asymmetry, anatomical graph | Reported own protocols; ordinal/evidential idea is **not new**, we should not claim it |
| CLIP-KOA 2504.19443 | Vision-language model with flip-symmetry loss, 71.86% | Backbone comparison without a joint clean protocol |
| Swiecicki 2207.12521; Gu 2203.08914 | Reader-comparable KL models on MOST; PA + lateral views | Different cohort and input; give the reader-agreement figures we cite |
| Belton 2407.11500 | Continuous severity via self-supervised anomaly detection; argues KL labels are imperfect | Supports the noise argument; different method |
| Takezaki 2410.21885 | Ordinal noisy-label training | Not applied to knee KL |
| SKELEX 2602.03076; OrthoFoundation 2601.18250 | Musculoskeletal foundation models | No KL accuracy in abstracts; not evaluated on the clean Chen protocol (as far as ~19 fetches showed) |
| **Ours (what may be new)** | (a) Clean-protocol comparison of medical foundation encoders on this benchmark, all selection on validation. (b) A measured estimate of how much of the remaining error is label noise, reported as ceiling-normalised accuracy. (c) Noise-aware ordinal training tested on knee KL. (d) Participant-leakage audit and the wavelet null result (already done). (e) Optional: extra OAI data with test participants excluded | (a), (b), (c) not found in ~19 fetches, **search was not exhaustive**; (a)/(c) are incremental, (b) is the most defensible |

Honest rating: method novelty is **low to moderate**; ordinal, evidential and multi-view ideas all exist. The defensible contribution is an *evaluation* contribution: fair numbers, a noise-ceiling estimate, and a documented null result for foundation encoders if that is what the data show.

## 7. Experiment plan (validation-only selection)

Rule set, fixed before any run: the list of arms is frozen below; no arm is added or dropped after seeing test results; one selection run of `kaggle_ablation/select_on_val.py` (greedy ensemble on validation log-loss); test is read once per candidate; if the selected ensemble is not significantly above 72.77% (McNemar p > 0.05) it is reported as "no resolvable gain" and the audit paper stays the headline. Free Kaggle GPU quota only; a 3-seed 448 px ConvNeXt run takes ~3.3 h.

| Step | What | Cost | Gate |
|---|---|---|---|
| **E0** | Noise-ceiling analysis on **existing** validation probabilities (`probs.npz` of convnext_s22k, dinov2_attn_long, …): confident-joint estimate of label-noise rate, error concentration on boundary grades, suspect list and blinded re-read sample (`kaggle_ablation/E0_label_noise_analysis.ipynb`). **Correction after running it:** the confident-joint rate (0.27 on validation) is about equal to the model's own error rate (0.275), so it is only an upper bound on label noise and cannot show that 80% is out of reach; the ceiling must come from the radiologist re-read | no GPU, ~1 day | none; reported either way |
| **E1** | Already-built notebooks, in order: `convnext_s22k_llrd`, `convnextv2_b22k`, `convnext_s22k_emd`, `convnext_s22k_corn` (`kaggle_ablation/`, never GPU-run; smoke test first) | ~14 GPU-h | stop if llrd and emd both fail to improve validation log-loss |
| **E2** | Foundation encoders: linear probe (~20 min each) for RAD-DINO, DINOv2-L, BiomedCLIP; fine-tune only if the probe is within 3 points of ConvNeXt on validation. Hugging Face / open_clip model IDs must be re-checked before the run **[memory]** | ~6 GPU-h | as stated |
| **E3** | Multi-view joint-band + soft-label ordinal head on the best backbone from E1/E2 (chosen on validation). **Built:** `kaggle_ablation/KNEE_OA_RUN_convnext_s22k_mv.ipynb` (V1+V2, shared ConvNeXt-S, gated fusion, ~4.7 GPU-h) and `..._mv_emd.ipynb` (+ EMD loss); evidential head and V3 not included; never GPU-run | ~7 GPU-h | validation gain ≥ 0.02 log-loss over the plain head, else drop |
| **E4** | Contralateral view (V3), same participant, same split | ~3.5 GPU-h | only after E3 |
| **E5** | Extra OAI data (post-MIDL). Register at NDA for the OAI data archive; exclude the 828 test and 413 validation participant IDs (IDs recovered from file names like `9003175L.png`, zero overlap train/val/test, `paper/CROSS_EXAM.md` 27–28); replicate the Chen preprocessing (knee localisation, 224 px); must be reported as a **different protocol** (external training data) | weeks (approval), plus GPU | needs human + institution; no time before the 30 Nov / 4 Dec MIDL deadlines |
| Optional | Two local radiologists re-read ~300 validation images: direct reader-vs-Chen-label agreement, a measured ceiling instead of an inferred one | clinician time | needs supervisor; public de-identified images |

Timeline against MIDL 2027 (abstract 30 Nov, full paper 4 Dec 2026 **[read earlier]**): E0 and E1 fit before 30 Nov; E2–E4 are tight; E5 is not feasible by then.

## 8. Datasets

- **Chen (2018), Knee Osteoarthritis Severity Grading Dataset**, Mendeley Data V1, doi 10.17632/56rmx5bjcr.1, <https://data.mendeley.com/datasets/56rmx5bjcr/1>. OAI-derived, KL 0–4, 8,260 images, pre-cropped 224×224 grayscale. Companion paper: Chen, Gao, Shi, Allen, Yang, "Fully automatic knee osteoarthritis severity grading using deep neural networks with a novel ordinal loss", Computerized Medical Imaging and Graphics 2019. Kaggle mirror (what we ran): <https://www.kaggle.com/datasets/tommyngx/kneeoa>. A CC BY 4.0 licence is stated by one GitHub project **[snippet]**; check the Mendeley page. Grades by three MSK radiologists per a Scientific Reports paper <https://www.nature.com/articles/s41598-023-50210-4> **[snippet]**.
- **OAI** (full radiographs and central KL readings, 4,796 participants): NIMH Data Archive, <https://nda.nih.gov/oai/>. Central readings: Boston University, project 15, variable family `kxr_sq_bu`, description <https://nda.nih.gov/static/docs/ImageAssessmentDataOverview.pdf> **[snippet]**. Access appears to need an NDA account and a data-use agreement; **I did not verify the exact steps**.
- **MOST**: different cohort, application-based access; not checked.

## 8b. How likely is 80%? (my judgement, not a measurement)

- Evidence for a plateau: ten architectures and recipes, four seeds, 22k vs 1k pretraining, ensembles, wavelet fusion: all 67–73.3% (clean best 73.25%, CI ±2.1; the 67–69% rows are the weak scratch/ResNet-50 baselines, every modern backbone is 71.5–73.3%). Every extra idea so far moved the result by less than the noise of the test set.
- Sum of plausible gains from section 4 (0–1 foundation, 0–1 ordinal/noise, 0–0.5 multi-view, 0–2 extra data): about **+1 to +3 points, reaching roughly 74–76%** if most things work.
- 80% needs +7 points on the same labels. I put the probability of reaching ≥ 80% on the official test under a clean protocol at **about 2%** (range 1–5%); ≥ 75% at about **10–15%**; ≥ 74% at about **25–30%**.
- Why not lower: the reader-agreement ceiling for these labels is unmeasured (section 3), our QWK is already above the cited reader-pair level, and extra OAI data is untested.
- Why not higher: the clean published and measured results cluster at 71–74%; the only published figures above 76% are test-tuned (Pi) or protocol-unchecked (ClinNet 76.8%). Any paper reporting ≥ 80% on this split should be checked for test-set selection or leakage before being believed.

## 9. Recommendation

- Do not promise 80% to anyone. A realistic outcome is "clean 73–75%, within test noise of today's 72.77–73.25%".
- The defensible paper is the one we have, strengthened: clean baselines, split audit, null results for wavelet fusion and foundation encoders (if E2 confirms), plus the noise-ceiling analysis (E0), which is new and cheap.
- Realistic venue for that framing: a MIDL short or Clinical Translation track, or a workshop / application journal, not a top-tier method conference. If E5 (extra data) or the radiologist re-read gives a surprising gain, revisit.

## 10. Source list

arXiv papers (all <https://arxiv.org/abs/ID>): 2207.12521, 2203.08914, 2601.17315, 2601.17336, 2504.19443, 2605.28176, 2604.23435, 2407.11500, 2410.21885, 2603.24903, 2401.10815, 2602.03076, 2601.18250, 2106.14292, 2412.07526 (KneeXNeT). Not individually re-opened this session: BiomedCLIP 2303.00915, DINOv3 2508.10104, MedSAM 2304.12306, DINOv2 2304.07193. Reader-agreement snippets: <https://www.oarsiopenjournal.com/article/S2665-9131(25)00016-0/fulltext>, <https://link.springer.com/article/10.1186/s13018-025-06057-8>. Other web pages: see section 8.

Fetch budget: about 19 of 40 used.
