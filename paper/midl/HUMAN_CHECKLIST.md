# MIDL 2027 submission: what only the human can do

Written 2026-11-19. Facts below were read from the MIDL call earlier in this project; re-check the call page before acting.

## Dates and limits
- Abstract registration: **30 Nov 2026**. Full paper: **4 Dec 2026**.
- Main track 10 pages; Clinical Translation track 14 pages (references excluded). Template: PMLR (`midl.cls`).
- **LLM policy: MIDL 2027 bans LLM-written substantive text.** `paper_midl.tex` is a layout scaffold only. The text in it was drafted with an LLM and must be rewritten by the authors in their own words before submission. Tables, numbers and figures come from `paper/NUMBER_TRACE.md` and are fine to reuse.

## The human writes (own words)
1. Abstract
2. Introduction
3. Related work
4. Discussion
5. Limitations
6. Conclusion

## The human decides
- **Track.** Current build: 17 pages total, Conclusion on p14, References on p15, so main text is about 14 pages. That fits Clinical Translation only at the edge and is 4 pages over Main. Either choose Clinical Translation or cut to 10 pages.
- **Authors, affiliations, OpenReview accounts.** Every author needs an OpenReview account before 30 Nov. Check whether review is anonymous; if so, remove the author block and any link to the private GitHub repo.
- **Supervisor sign-off.** Send `paper/IDEA_FOR_PROFESSOR.md`; ask which venue and whether a radiologist can re-read about 300 validation images.
- **Push and submit.** Nothing has been pushed or submitted. Commits 1563189 and 554fbd6 are unpushed.

## Claims that are safe, and ones that are not
- Safe: clean 3-seed baselines (ConvNeXt-S 72.77%, ConvNeXt-S 22k 73.25%, EfficientNetV2-S 72.16%, DINOv2 71.5-71.7%); Pi et al. 76.93% is test-tuned (`ensemble_combinations.py:111`); official split is participant-disjoint; leakage effect measured +0.48 within a +-2.2 CI; wavelet fusion null (p .54/.66); contralateral copy oracle 53.1%.
- Do **not** claim: SOTA, "leakage inflates accuracy", contralateral gain, 80%.

## Kaggle runs still worth doing (free quota, you run them; notebooks in `kaggle_ablation/`, none has ever run on GPU)
Always set `SMOKE_TEST=True` first; it must print PASS and "pretrained (Internet on)". Settings: GPU T4x2 or P100, Internet ON, dataset `shashwatwork/knee-osteoarthritis-dataset-with-severity` (or `tommyngx/kneeoa`).

| Order | Notebook | Time | Purpose |
|---|---|---|---|
| 1 | `KNEE_OA_RUN_convnext_s22k_llrd` | ~3.3 h | layer-wise learning-rate decay |
| 2 | `KNEE_OA_RUN_convnextv2_b22k` | 3-4 h | ConvNeXt-V2 |
| 3 | `KNEE_OA_RUN_convnext_s22k_emd` | ~3.3 h | ordinal loss (EMD) |
| 4 | `KNEE_OA_RUN_convnext_s22k_corn` | ~3.3 h | ordinal loss (CORN) |
| 5 (optional) | `KNEE_OA_RUN_convnext_s_wavelet_se` | ~3.3 h | wavelet-SE arm |
| 6 (quota only) | swin_b22k / convnext_b22k | long | extra backbones |
| 7 | `KNEE_OA_RUN_convnext_s22k_mv` | ~4.7 h | multi-view model: whole image + joint band, shared backbone, gated fusion (idea under test) |
| 8 (only if 7 not worse on validation) | `KNEE_OA_RUN_convnext_s22k_mv_emd` | ~4.7 h | notebook 7 + EMD loss |

After the runs, in the repo root: `python -I kaggle_ablation\collect_results.py`, then **once**: `python -I kaggle_ablation\select_on_val.py --root results\kaggle_runs --exclude dinov2_attn_280_3seed`. Never pick by test accuracy. Decision tree: `ROADMAP.md` section 6. If no arm is significantly above 72.77% (McNemar p > 0.05), report "no resolvable gain".

## Build
In `paper/midl`: `python -I port_to_midl.py`, then `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` (MiKTeX).
