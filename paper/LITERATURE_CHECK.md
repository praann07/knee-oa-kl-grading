# MIDL 2027 facts and policy warning (read 2026-11-04, 5 page fetches; re-check before submitting)

Pages: https://2027.midl.io/{important-dates,call-for-papers,author-instructions,review-guidelines}. Porto, 14-16 Jul 2027.
- Deadlines (23:59 AoE): abstract registration 30 Nov 2026 (paper must be registered), full paper 4 Dec 2026, bidding 7 Dec, reviews 10 Jan 2027, rebuttal 18-24 Jan, notification 12 Feb 2027, camera-ready 12 Mar 2027.
- Tracks: Main (10 pages, 12 after rebuttal, excluding references and appendices); Clinical Translation and Validation (14 pages, 16 after rebuttal; lists replication studies and informative negative results); Short (3 pages). Single-blind, OpenReview, PMLR proceedings, official template https://github.com/MIDL-Conference/MIDLLatexTemplate (not IEEEtran). No dual submission to an archival venue; preprints allowed.
- **LLM POLICY (own curl of /author-instructions):** LLMs only for minor language edits. "Generating research ideas, study designs, analyses, results, or substantive text with an LLM is not allowed"; violation leads to desk rejection or withdrawal. Consequence: the prose of paper/paper.tex, which was written with AI help, cannot be submitted to MIDL as is. The human authors must write the abstract and body text themselves. Tables, figures and numbers from code and files are not prose.
- Negative results need a high bar (deeper analysis, surprising finding). Risk: low novelty.

---

# Step 3: literature check of the three novelty candidates (2026-11-04)

Method: 14 web searches (limit 15), WebSearch snippets plus one earlier full-page read. Snippet-only items are marked SNIPPET. Nothing here has been read in full text unless stated. Absence of a hit is "not found in 14 searches", not "does not exist".

## 3a. Measured effect of participant-level leakage on KL accuracy

**Prior work**
- Alkhatatbeh et al. 2026, Ann NY Acad Sci, doi 10.1111/nyas.70254 (PMC12988769). Strict patient-wise split on OAI (n=8260) plus a Chinese cohort (n=2295); internal accuracy 70.3-70.4%, QWK 0.881. It presents the patient-wise split as a contribution and says studies above 75-80% accuracy without patient-wise splits "likely overestimate by 10-20 points". Source: search snippets, not full text. By the snippet this is the authors' estimate from comparing papers, not a controlled re-run of one model under both splits. The number it cites ([8]) was not checked.
- MDPI Bioengineering 13(11):1290 keeps left/right pairs together and admits residual leakage is unquantified (SNIPPET).
- GitHub afzall003/knee-oa-classification and its Hugging Face card flag possible leakage in the public Chen/Kaggle data as an unmeasured caveat, because the public release has no patient IDs (SNIPPET).
- PMC13290120 (OAI, 8260 knees, 4130 participants) uses grouped 5-fold CV: QWK 0.8284, balanced accuracy 0.6836. No image-level comparison (SNIPPET).

**Not found:** a controlled experiment that trains the same model under image-level and participant-level splits on the Chen/Kaggle data and reports the accuracy gap.

**Our evidence (all traced)**
- Participant IDs recovered from file names (`9003175L.png`): train 2,889 IDs (exactly 2 images each), val 413, test 828; zero shared IDs between train, val and test (paper/CROSS_EXAM.md lines 27-28). So the official split is already participant-disjoint, and leakage cannot inflate official-test numbers. The 10-20 point inflation quoted above does not apply to the official split. Caveat: checked on the Kaggle copy of the data; the original Mendeley file names were not inspected.
- Where leakage does exist: the old random validation split (737 of 867 = 85.0% of val images had the other knee in train; CROSS_EXAM line 36) and image-level k-fold on merged train+val (Pi et al. code). These touch model selection, not the official test.
- Controlled measurement (scratch ResNet, 224 px, seeds 43-44, official test, same recipe): image-level split 67.27% raw / 66.18% tuned vs participant split 67.75% raw / 67.09% tuned. Difference +0.48 raw / +0.91 tuned, participant split slightly better, i.e. no leakage inflation. Test 95% CI is about +-2.2 points, so the difference is not distinguishable from zero. Only 2 seeds, one weak architecture.
- Descriptive exposure: 85% of old val images were paired with a train knee, yet the test effect is about zero.

**Verdict:** the claim "leakage inflates accuracy by X" does NOT survive; our measurement is about zero within noise, on one weak model, 2 seeds. What survives is narrower and verifiable: (i) the official Chen split is participant-disjoint, (ii) the measured selection-leakage effect on official test is small, (iii) the dominant protocol problem in the strongest published number (Pi 76.93%) is test-label ensemble selection, not leakage. Novelty strength: low to moderate, publishable as an audit, not as a method.

## 3b. Contralateral-knee context

**Prior work:** BikNet (ScienceDirect S1063458423010142) uses the contralateral knee with cross-attention but predicts OA progression, not KL grade (SNIPPET). OAI MRI study PMC11908568: contralateral disease activity and KL relate to the index knee in knees with radiographic OA, mixed in knees without (SNIPPET). Antony (arXiv 1703.09856), Tiulpin (PMC11876873) and the RSNA DenseNet paper grade each knee independently. KL-FuseNet "bilateral patch streams" could not be interpreted from the snippet (UNCLEAR).

**Not found:** a paper feeding the other knee's image or grade into a model to improve index-knee KL grading.

**Our descriptive check (test only, exploratory, no model; paper/scripts/contralateral_descriptive.py, paper/trace/contralateral_descriptive_output.txt):**
- 828 participants, all with a complete L/R pair.
- P(true KL left = right) = 0.531; within one grade 0.821.
- Even an oracle that copies the other knee's true grade reaches only 53.1% accuracy, below the model's 72.77%.
- Model accuracy is 78.1% when both knees share a grade (880 images) and 66.8% when they differ (776 images). Both knees wrong: 9.8% observed vs 7.4% if independent.
- Of 451 wrong predictions, the other knee's true grade equals the index grade in 193 (42.8%). That is an upper bound that needs a label at inference.

**Verdict:** the literature gap looks real, but there is no model experiment, no more Kaggle runs are allowed, and the data show the other knee is a weak cue (53% concordance). Cannot be claimed. Mention as future work only.

## 3c. Honest negative result: wavelet fusion

**Prior work:** no paper whose main result is a wavelet-fusion null on KL grading. Dual-Stream Wavelet Network (MDPI Future Internet 18(6):304, doi 10.3390/fi18060304): fixed-Haar branch without its adaptive module 72.8%, slightly worse than baseline, full model better (SNIPPET). AGE-Net (arXiv 2601.17336) reports positive spectral-spatial gains on its own split. Keypoint pooling (arXiv 2112.09177): 0.708 -> 0.703 (SNIPPET, not wavelet).

**Our evidence (traced):** ResNet-50 pretrained, 4 seeds: 69.02% -> 69.57% raw with wavelet, McNemar p 0.54 (paper/NUMBER_TRACE.md line 10). ConvNeXt-S 448 px, 1 seed: 72.89% -> 72.52%, McNemar p 0.66 (line 11). Wavelet gives no significant gain on either backbone.

**Verdict:** survives as a supporting negative result: the effect is null under a clean protocol, in contrast to positive claims on non-comparable splits. It is not a headline claim: 2 backbones, one fusion design, ConvNeXt only 1 seed.

## Surviving claims

| Candidate | Survives? | Use |
|---|---|---|
| 3a leakage effect size (+0.5 to +0.9 pt, wrong sign) | Only as "measured about zero, official split clean" | Part of audit paper, stated with its noise |
| 3a "official split is participant-disjoint" and "Pi 76.93% selected on test labels" | Yes, verified from files/code | Core of the audit |
| 3b contralateral | No | Future work |
| 3c wavelet null | Yes, as supporting | One results paragraph |
