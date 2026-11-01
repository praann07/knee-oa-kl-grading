# Final plan: leakage-aware from-scratch KL-grading baseline (knee OA)

**Claim.** A from-scratch ResNet ensemble for Kellgren-Lawrence grading, evaluated with a participant-grouped protocol, with the measured effect of participant leakage on model selection and bias tuning. No claim of beating published benchmarks.
**Headline metric.** Official 1,656-image test folder only (0 participants shared with train). The 4,008 set is secondary.
**Hardware.** Kaggle free GPU quota only. No paid compute.

## Steps and gates
1. **Freeze facts.** Re-run instead of hunting for the missing 4-seed outputs. Trace every number in `paper.tex` to a file (`NUMBER_TRACE.md`). Fix the mismatches in `CROSS_EXAM.md` section F.
2. **Participant-grouped split.** `StratifiedGroupKFold(6)`, one fold as validation, both knees of a participant kept together. Redo model selection and bias tuning. Report the gap against the image-level split (accuracy, balanced accuracy, kappa, bias vector). About 2 GPU h.
   **GATE A:** gap < ~1 point → stop and report. The paper stays a course report.
3. **Image ablations, one change at a time, same seeds.** Baseline 224; CLAHE (clip 3, 8×8 tiles); 320 px input; per-image percentile stretch (1st–99th). Report per-grade recall, balanced accuracy, kappa, 95% bootstrap CI. About 3–4 GPU h.
   Open issue: a joint-centred crop needs joint coordinates. The dataset PNGs are already 224 px and pre-cropped, so 320 px here means resizing up from 224 (no new pixels). Stated as such in the paper.
4. **Rare-grade ablation.** Current loss (focal + ordinal) vs class-balanced sampler vs ordinal-heavy loss (gamma 0, ordinal weight 0.5). Biases tuned on the grouped validation set only. Note: the sampler arm keeps the class-weighted loss, so it is a sampler on top of the current loss.
5. **Evaluation.** At least 4 seeds. Paired McNemar against baseline. Grad-CAM sanity check.
   **GATE B:** official test ≥ ~68% → say so. Otherwise keep the protocol framing.
6. **Wavelet branch.** Ablation only, and only if GPU time remains (see NIGERCON section J in `CROSS_EXAM.md`).
7. **Write-up.** No text from the NIGERCON paper; cite it for the method only. Split hashes go in a reproducibility appendix, not as a contribution. Check prior work on participant leakage in OAI / KL grading before claiming novelty.

## Current status
- Step 1: started (see `NUMBER_TRACE.md`).
- Step 2: code ready (`participant_split` preset). Needs a Kaggle run by the human.
- Step 3–4: presets and code ready (`clahe`, `stretch`, `img320`, `balanced_sampler`, `ordinal_heavy`). Not run. Reuse of the v5 CleanLab weights and rotation backbone is only used for the 224 px / no-preprocessing baseline; the other arms recompute them (about 50 min CleanLab each).
- Step 5–7: not started.

## Human-only actions
- Run the Kaggle notebook for each preset (GPU on, ~2 h for step 2, ~3–4 h for step 3).
- Upload the v5 artifacts as a Kaggle dataset (path in `EXP_SHARED_DIR`).
