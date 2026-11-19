# ROADMAP: finish the knee OA paper alone (written 2026-11-08)

Everything you need is in this folder. Open this file, follow it top to bottom. Paths are relative to
`C:\Users\Som Praneeth\Desktop\dl final complete project\resnet_only_kaggle` unless they start with `C:\`.

---

## 0. Read this first (5 facts that decide everything)

1. **80% accuracy is not reachable under a fair protocol.** Best clean result so far: **73.25%** (ConvNeXt-S, ImageNet-22k weights, 3-seed ensemble). Realistic after the remaining runs: **73-75%**. All top runs are inside the same ±2.2 point uncertainty band, so most differences are noise.
2. **The 76.93% (Pi 2023) is not a target.** Its code chooses the ensemble by scoring combinations on the test labels. AGE-Net 78.39% uses its own split. Beating them "fairly" is not possible; matching them would mean selecting on test, which this project forbids.
3. **The paper is an audit paper, not a state-of-the-art paper.** Title: "Auditing the Knee Osteoarthritis Severity Benchmark: Clean Baselines, a Split Check and a Wavelet-Fusion Null Result". Never write "SOTA" or "state-of-the-art" for your result.
4. **MIDL 2027 forbids LLM-written substantive text.** Their rule: LLMs only for minor language edits; "Generating research ideas, study designs, analyses, results, or substantive text with an LLM is not allowed", and violation means desk rejection. The current `paper/paper.tex` was written with AI help. **You must write the abstract and the paper prose yourself** (sections 7 and 8). You may reuse the tables, numbers and figures, which come from code and files.
5. **Deadlines (23:59 Anywhere on Earth):** abstract registration **30 Nov 2026**, full paper **4 Dec 2026**. Porto, 14-16 Jul 2027. Source: https://2027.midl.io/important-dates (read 2026-11-04; re-check the dates, they may change).

---

## 1. Goal and vision

- **Goal A (accuracy):** the best *clean* test accuracy you can get on the official 1,656-image test set, with the model chosen on validation data only.
- **Goal B (paper):** a paper whose every claim is backed by a file. Surviving claims:
  - clean baselines on the official split (ConvNeXt-S 72.77%, 22k version 73.25%, EfficientNetV2-S 72.16%, DINOv2 71.5-71.7%);
  - published numbers sorted into clean vs test-tuned (`paper/FAIR_SOTA_TABLE.md`);
  - participant-level split check: 0 of 828 test participants appear in train; image-level vs participant-level split changed accuracy by +0.48 points, inside the noise (scratch ResNet, 2 seeds only);
  - honest null result: wavelet fusion gives no gain (p 0.54 and 0.66);
  - other-knee context cannot be claimed (copying the other knee's true grade gives 53.1%, below the model's 72.8%).
- **Vision:** a small, honest, reproducible benchmark audit. Realistic venue: MIDL "Clinical Translation and Validation" track (14 pages, lists replication studies and informative negative results) or an arXiv preprint. Novelty is low; the bar for negative results is high. If MIDL rejects, the same paper fits a workshop or arXiv.

---

## 2. Verified numbers today (all in `results/RESULTS_TABLE.md`, made by `kaggle_ablation/collect_results.py`)

| run | raw test acc | note |
|---|---|---|
| ConvNeXt-S 448px, 3 seeds | 72.77 (CI 70.5-74.9), QWK .884 | audited reference |
| **ConvNeXt-S 22k weights**, 3 seeds | **73.25** (CI 71.1-75.4), QWK .886 | p=0.52 vs 72.77: not significant |
| EfficientNetV2-S | 72.16 | p=0.49 |
| DINOv2 ViT-B/14, 12 ep / 25 ep | 71.50 / 71.68 | p=0.19 / 0.27 |
| ConvNeXt-S + wavelet | 72.52 (1 seed) | null result |
| ensembles (equal weight) | 72.89-72.95 | p ≥ 0.17 |

"3 seeds" always means **one** probability-averaged ensemble of three models (horizontal-flip test-time augmentation, weights from validation kappa). Published numbers are mostly single models: say so in the paper.
Of 443 wrong predictions of the 73.25% model, 416 (94%) are off by exactly one grade. The hard part is grade 1 (recall 0.54).

---

## 3. Hard rules (do not break)

1. Never choose a model, epoch, ensemble, threshold or arm using the 1,656 test images. Selection = validation only (`select_on_val.py`).
2. Headline = the **raw** (untuned) test number of candidate **A** from `select_on_val.py`, whatever it turns out to be, even if it is lower than 73.25. The "tuned" (bias-adjusted) numbers in `metrics.json` are never the headline.
3. Run `select_on_val.py` **once**, after all arms are in. It refuses a second run without `--force`; do not use `--force` to look again.
4. Do not add or drop an arm after seeing test numbers. Rule fixed now: every arm that finishes and saves `probs.npz` goes in; an arm that crashed and never finished is dropped.
5. Every number in the paper must have a row in `paper/NUMBER_TRACE.md` pointing at a file.
6. Never write "SOTA". Say "on par with the best clean published numbers (about 70-72%)" only if your final number supports it.
7. Do not reuse text from your earlier WaveFusion/NIGERCON paper.

---

## 4. Calendar (today is 8 Nov)

| days | what | GPU hours |
|---|---|---|
| 9-15 Nov | Kaggle runs 1-5 (section 5) | about 17 |
| 16-20 Nov | `collect_results.py`, then `select_on_val.py` once (section 6) | 0 |
| 21-29 Nov | You write the abstract by hand, switch to the MIDL template, register abstract (**30 Nov**) | 0 |
| 1-4 Dec | Finish paper, check page limit, submit (**4 Dec**) | 0 |

Free Kaggle quota is about 30 GPU hours per week and one session lasts at most 12 hours, so one arm per session. If quota runs out, stop and use what you have: 3 finished arms are enough for a valid selection.

---

## 5. Kaggle runs: what to run, in this order

### One-time setup
1. kaggle.com, sign in, phone-verify the account (needed for **Internet ON** and GPU).
2. For each run: New Notebook, File > Import Notebook, upload the `.ipynb` listed below from `kaggle_ablation\`.
3. Right panel: **Add Input** > Datasets > search `shashwatwork/knee-osteoarthritis-dataset-with-severity` (an earlier run used `tommyngx/kneeoa`; same counts: train 5,778, test 1,656). The script finds the data under `/kaggle/input` by itself.
4. Settings: **Accelerator = GPU T4 x2 (or P100)**, **Internet = ON** (needed to download pretrained weights).
5. Run All.

### The runs (one notebook per Kaggle session)

| # | notebook (in `kaggle_ablation\`) | what it changes | compare with | time |
|---|---|---|---|---|
| done | `KNEE_OA_PUSH_RUN_FULL.ipynb` (convnext_s22k) | ConvNeXt-S with ImageNet-22k weights | 72.77 | done: 73.25 |
| done | `KNEE_OA_RUN_dinov2_attn_long.ipynb` | DINOv2, 25 epochs | 71.50 | done: 71.68 |
| 1 | `KNEE_OA_RUN_convnext_s22k_llrd.ipynb` | layer-wise learning-rate decay 0.85 | 73.25 | ~3.3 h |
| 2 | `KNEE_OA_RUN_convnextv2_b22k.ipynb` | ConvNeXt-V2 Base, 22k weights | 73.25 | ~3-4 h |
| 3 | `KNEE_OA_RUN_convnext_s22k_emd.ipynb` | EMD ordinal loss (squared CDF difference + 0.1 CE) | 73.25 | ~3.3 h |
| 4 | `KNEE_OA_RUN_convnext_s22k_corn.ipynb` | CORN ordinal loss (4 binary heads) | 73.25 | ~3.3 h |
| 5 (optional) | `KNEE_OA_RUN_convnext_s_wavelet_se.ipynb` | wavelet fusion with squeeze-excite gate | 72.77 and 72.52 | ~3.3 h |
| 6 (only if quota left) | `KNEE_OA_RUN_swin_b22k.ipynb`, `KNEE_OA_RUN_convnext_b22k.ipynb` | other backbones | 73.25 | ~3-4 h each |
| 7 (the proposed model; run after 1, with the same `SMOKE_TEST` routine) | `KNEE_OA_RUN_convnext_s22k_mv.ipynb` | **multi-view**: whole image + central joint band, one shared ConvNeXt-S, gated fusion (`paper/IDEA_FOR_PROFESSOR.md` §5, views V1+V2) | 73.25 | ~4.7 h |
| 8 (only if 7 is not worse on validation) | `KNEE_OA_RUN_convnext_s22k_mv_emd.ipynb` | notebook 7 + EMD ordinal loss | notebook 7 | ~4.7 h |

Notebooks 7-8 differ from `convnext_s22k` in two stated ways: the band view + gate (the idea under test) and batch 12 instead of 16 (second view needs ~43% more memory on a 15 GB T4). The gate starts at "full view only", so step 0 behaves like the parent. Not included: evidential head, contralateral view V3 (E4). Expected effect 0 to +1 point; an experiment, not a promise. If the dataset images are 224 px native, the band view adds no new pixels (the log prints "UPSAMPLED").

SE gate, EMD and CORN are published components (Hu 2018, Hou 2016, Shi 2023). "New to this pipeline" is **not** a novelty claim.

### Per-run steps
1. Notebooks 1-5 have **never run on a GPU** (only a CPU self-test). So for each one first set cell 1 `SMOKE_TEST = True` (line 15 of the `.py`), Run All (~5-10 min). Every stage must print PASS and the log must say `pretrained (Internet on)`. A line `NOT PRETRAINED` raises an error: turn Internet ON.
2. Set `SMOKE_TEST = False`, Run All. Leave the browser tab open or use "Save Version > Save & Run All (Commit)" so it runs in the background.
3. When done, download `results.zip` from the notebook Output panel.
4. If the session timed out before you could download: the zip is printed as base64 in the log between `==== RESULTS_ZIP_BASE64_BEGIN ====` and `==== RESULTS_ZIP_BASE64_END ====`. Save the notebook or its log, then:
   `python -I kaggle_ablation\decode_zip_from_log.py <notebook.ipynb or log.txt> results_arm.zip`
5. Put it into the repo:
   `python -I kaggle_ablation\collect_results.py --ingest "C:\Users\Som Praneeth\Downloads\results.zip"`
   This unzips into `results\kaggle_runs\<arm>_3seed`, skips smoke-test runs (they are not results), prints the full table with exact McNemar tests, and writes `results\RESULTS_TABLE.md`. It never picks a winner.
6. Next arm.

Out of memory: set `TIMM_BATCH = 12`, then `8` (line 34). Training resumes from the epoch checkpoint if the session restarts inside the same session.

---

## 6. After all arms are in: selection (once)

```
python -I kaggle_ablation\collect_results.py
python -I kaggle_ablation\select_on_val.py --root results\kaggle_runs --exclude dinov2_attn_280_3seed
```

- Only folders that contain `probs.npz` are used (today: convnext_s22k, dinov2_attn_long, plus every new arm you ingest). `dinov2_attn_280_3seed` is excluded because it is the 12-epoch duplicate of the 25-epoch arm; this choice is fixed now.
- It picks the ensemble by greedy search on **validation** log-loss, then evaluates three pre-declared candidates once on test: **A** val-selected ensemble (**headline**), **B** best single arm on validation, **C** equal-weight average of all arms.
- It writes `final_selection.json` in the folder you ran it from. Move it to `results\final_selection.json` and commit it.
- Check first that it works: `python -I kaggle_ablation\select_on_val.py --selftest` prints `SELFTEST OK`.

### Decision tree for the result of candidate A
| result | what to write |
|---|---|
| A within noise of 72.77 (McNemar p > 0.05 against it; use `collect_results.py` for the p) | "No resolvable gain from the added backbones, losses or fusion." Audit paper stays as is. Most likely outcome. |
| A clearly above 72.77 (p < 0.05) | Report it as the new clean baseline, still no SOTA wording; list which arms the ensemble used. |
| A ≥ 76% | Suspicious. Check for a bug or leak first (train/test participant overlap is 0 by construction; look at `val` vs `test` label files in `probs.npz`). Do not publish before understanding it. |
| arms crashed or all worse than 72.77 | Report 72.77 / 73.25 as the headline with the audit; nothing is lost. |
| p-value for 73.25 vs 72.77 | 0.52, i.e. these two are indistinguishable. Say "on par", never "better". |

---

## 7. Update the paper numbers

Files in `paper\`: `paper.tex` (IEEEtran version, current), `references.bib`, `NUMBER_TRACE.md`, `FAIR_SOTA_TABLE.md`, `LITERATURE_CHECK.md`, `figures\`, `scripts\`, `trace\`.

1. Add one row per new arm to table `tab:arms` in `paper.tex` (line ~153) with: raw acc, CI, QWK, bal. acc, macro-F1, G1 recall (all in `results\RESULTS_TABLE.md`).
2. Add one row per number to `paper\NUMBER_TRACE.md` (table `| Paper number | Source | Status |`): source = the `results\kaggle_runs\<arm>\metrics.json` or `RESULTS_TABLE.md` line. The convnext_s22k re-run is already there ("Added 2026-11-08").
3. Regenerate the figure (arms bar chart) with `paper\scripts\make_v3_assets.py` after adding the arms to its list, if you want the new arms in the figure.
4. Compile (MiKTeX): 
   `cd paper` then `pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper`
   (MiKTeX binaries are in `C:\Users\Som Praneeth\AppData\Local\Programs\MiKTeX\miktex\bin\x64`.) Check there are no `undefined reference` or `Citation undefined` lines in `paper.log`.
5. Cross-check: every number in the PDF must be findable in `NUMBER_TRACE.md`.

---

## 8. MIDL submission (your hand-written part)

- **Pick the track:** "Clinical Translation and Validation" (14 pages submission, 16 after rebuttal) fits an audit and a negative result better than "Main" (10 pages submission, 12 after). Both exclude references and appendices. Re-read https://2027.midl.io/call-for-papers before choosing.
- **Template:** use the official PMLR-based MIDL 2027 LaTeX template https://github.com/MIDL-Conference/MIDLLatexTemplate (not IEEEtran). Single-blind review on OpenReview. Preprints are allowed; no dual submission to another archival venue.
- **By 30 Nov:** register the title and abstract on OpenReview. **Write the abstract yourself** from these facts: the clean baselines and their numbers, "3 seeds = one ensemble", the split check (+0.48, within ±2.2), the wavelet null result (p 0.54 / 0.66), and that no claim of state-of-the-art accuracy is made. Do not claim "leakage inflates accuracy": our data say the effect is about zero within noise.
- **By 4 Dec:** copy the tables, figures and numbers into the MIDL template. Write the introduction, related work, methods, discussion and limitations in your own words. You may use a tool only for spelling and grammar fixes of your own sentences.
- **Limitations to state** (all true today): split check only with a scratch ResNet and 2 seeds; per-seed test accuracies were not saved for the ConvNeXt, EfficientNet and ResNet-50 runs; DINOv2 may be under-trained; one dataset and no external validation; backbone and input size are confounded; participant IDs are inferred from the filename prefix; no calibration analysis; not a medical device; several published numbers could only be checked from abstracts.
- **Reviewer risk:** low novelty. An audit plus a null result is a hard sell at MIDL. Plan B: arXiv preprint now, then a workshop. Other venues' LLM and policy rules were **not checked**; read them first.

---

## 9. Save and push to GitHub

Everything is committed locally except what you add. Main repo (private): `praann07/knee-oa-kl-grading`.

```
cd "C:\Users\Som Praneeth\Desktop\dl final complete project\resnet_only_kaggle"
git add -A
git commit -m "Add run results, final selection, paper update"
git push origin main
```

The weights repo `praann07/knee-oa-kl-grading-resnet-scratch` is **public** (release v1.0.0 has the weights). Its commits must use the GitHub noreply email: `git config user.email 187202597+praann07@users.noreply.github.com`.

---

## 10. Troubleshooting

| symptom | fix |
|---|---|
| `NOT PRETRAINED` error | Internet is OFF in the notebook settings. Turn it ON (needs phone-verified account). |
| CUDA out of memory | `TIMM_BATCH = 12`, then `8`. |
| session timed out, no zip | decode from the log with `decode_zip_from_log.py` (section 5, step 4). |
| `KeyError: 'convnext_s22k'` | old notebook. Re-upload the current `.ipynb` from `kaggle_ablation\` (fixed in commit 30438b0). |
| `collect_results.py` says "SMOKE TEST run" | you uploaded the 1-epoch test. Run again with `SMOKE_TEST = False`. |
| `select_on_val.py` "need at least 2 arms" | fewer than 2 folders with `probs.npz`; ingest more arms or check `results\kaggle_runs`. |
| `select_on_val.py` "already used for a headline" | correct behaviour. Do not use `--force` to look again. |
| accuracy much lower than 70% | check the log for `pretrained (Internet on)`, 3 seeds finished, and that the dataset is the one in section 5. |

Do not ask a tool to "improve the number" by looking at test results: that is selection on test. If you want to improve the code, change it, run it as a **new arm**, and let `select_on_val.py` judge on validation.

---

## 11. Cleanup (not done)

Nothing has been deleted. The parent folder `C:\Users\Som Praneeth\Desktop\dl final complete project` (350 MB) holds `all_model_weights.zip`, `knee_oa_model.pt`, one 15 MB notebook and many PNGs. The release v1.0.0 copy of `all_model_weights.zip` matched its size and `knee_oa_model.pt` matched the SHA-256 in `download_weights.py`, but the zip contents were not compared byte for byte. The headline ConvNeXt, EfficientNet and ResNet-50 checkpoints exist only on Kaggle. Do not delete anything until you have a list you checked yourself.

---

## 12. Where things are

| what | where |
|---|---|
| table of all runs | `results\RESULTS_TABLE.md` |
| saved runs | `results\kaggle_runs\<arm>\{metrics.json, preds_test.csv, probs.npz}` |
| run notebooks | `kaggle_ablation\KNEE_OA_*.ipynb` (+ `.py` twins), generator `make_push_run.py` |
| selection / ingest | `kaggle_ablation\select_on_val.py`, `kaggle_ablation\collect_results.py` |
| long instructions | `kaggle_ablation\PUSH_RUN.md` |
| fair-comparison table | `paper\FAIR_SOTA_TABLE.md` |
| literature check | `paper\LITERATURE_CHECK.md` |
| number provenance | `paper\NUMBER_TRACE.md` |
| paper | `paper\paper.tex` -> `paper\paper.pdf` |
| old, not for this plan | `kaggle_ablation\RUN_ME.md`, `README.md`, `analyse_runs.py` (older ablation) |
