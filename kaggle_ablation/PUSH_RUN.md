# Push run: longer DINOv2 and ImageNet-22k backbones, validation-only selection

**Honest expectation: 73-75% on the official test folder. Not 79%.** Nothing in our nine arms moved accuracy by more than
about 1 point, and the test interval is +/-2.2 points. 79% on this folder would need test-label selection or a different
split (the published 76.93% and 78.39% numbers do one of those). This run is the strongest legitimate attempt; report whatever
it gives.

Status: `KNEE_OA_PUSH_RUN.py` is generated from the audited `KNEE_OA_FINAL_RUN.py` and passes a syntax check.
It has NOT been run on a GPU or with downloaded weights. Locally I only checked that all four timm backbones build, give 5 logits and receive gradients on every tensor (timm 1.0.31, random weights).
Do the smoke test first. God stopped Kaggle/accuracy runs earlier; get a go-ahead before spending quota.

## Run order (one arm per Kaggle session, free T4, Internet ON)
Upload `KNEE_OA_PUSH_RUN.ipynb` (or paste `KNEE_OA_PUSH_RUN.py`). Add the dataset
`shashwatwork/knee-osteoarthritis-dataset-with-severity`. For each arm:

1. Set `EXP_NAME` in the first cell, keep `SMOKE_TEST = True`, run. It should finish in a few minutes and print the arm header.
   Check that the log says `pretrained (Internet on)`. If it says `NOT PRETRAINED` the full run raises an error on purpose.
2. Set `SMOKE_TEST = False`, run, download `results.zip`.

| # | EXP_NAME | what it tests | est. time (T4, 3 seeds) |
|---|---|---|---|
| 1 | `convnext_s22k` | same recipe as the 72.77% arm (448 px, 20 epochs), only ImageNet-22k pre-training | ~3.2 h |
| 2 | `dinov2_attn_long` | DINOv2 for 25 epochs instead of 12 | ~2.4 h |
| 3 | `convnextv2_b22k` | ConvNeXt-V2-Base 384 px | ~3-4 h |
| 4 | `swin_b22k` | Swin-Base 384 px | ~3-4 h |
| 5 | `convnext_b22k` | ConvNeXt-Base 384 px | ~3-4 h |
| 6 | `convnext_s` and `effnet_v2s` | re-run with 3 seeds so they also save `probs.npz` (the earlier runs saved none) | ~3 h each |

Free quota is about 30 GPU-hours per week, so arms 1-2 plus one of 3-5 fit in a week. Arm 6 is optional.
If an arm runs out of memory, set `TIMM_BATCH` to 12 or 8. Each session writes `probs.npz` (validation and test probabilities
per seed), `metrics.json` and `preds_test.csv`. The runs resume from a checkpoint if Kaggle cuts the session.

## Selection (no test peeking)
Unzip each `results.zip` into one folder, one subfolder per arm (the arm name is the folder name), then:

```
python select_on_val.py --root <folder> --exclude baseline
```

It picks the ensemble on **validation** negative log-likelihood only, then evaluates three pre-declared candidates on the test
folder once: A the validation-selected ensemble (headline), B the best single arm on validation, C the equal-weight ensemble of
all arms. It writes `final_selection.json` and refuses to run again without `--force`.
`python select_on_val.py --selftest` checks the code on synthetic data.

## Rules for the paper
- Report A as the headline, with B and C next to it, whatever the numbers are.
- If A is within the interval of the 72.77% row (McNemar p > 0.05), say there is no resolvable gain.
- Do not add or drop arms after seeing test numbers. That would be test-set selection.
- Do not write SOTA. Pi 2023 (76.93%) and AGE-Net (78.39%) remain non-comparable.

## Extra single-change arms (added 2026-11-07, requested by the human)
Each arm changes ONE thing against its parent. All use the same participant split, seeds 43-45, flip TTA and best-validation-kappa checkpoint.

| Notebook | Parent | One change | Compare with |
|---|---|---|---|
| `KNEE_OA_RUN_convnext_s22k_llrd.ipynb` | `convnext_s22k` | layer-wise lr decay 0.85 (stem lowest, stage 4 = 1e-4, head 1e-3) | `convnext_s22k` re-run |
| `KNEE_OA_RUN_convnext_s22k_emd.ipynb` | `convnext_s22k` | squared earth-mover (CDF) loss + 0.1 hard CE, replaces focal + (E[y]-y)^2; same 5-logit head | `convnext_s22k` re-run |
| `KNEE_OA_RUN_convnext_s22k_corn.ipynb` | `convnext_s22k` | CORN loss, head Linear(768, 4); probabilities rebuilt as cumulative products of sigmoids | `convnext_s22k` re-run |
| `KNEE_OA_RUN_convnext_s_wavelet_se.ipynb` | `convnext_s_wavelet` | squeeze-and-excitation channel gate on the wavelet branch (sees pooled spatial + wavelet features) before the gate; output layer starts near zero | `convnext_s` 72.77 (3 seeds) and `convnext_s_wavelet` 72.52 (1 seed) |

Code: `new_arms_sections.py` (patches applied by `make_push_run.py`), `test_new_arms.py` (24 local checks, random weights, no GPU).
`predict()` returns 5-class probabilities for every arm, so `metrics.json`, `probs.npz`, `preds_test.csv`, bias tuning and
`select_on_val.py` need no change. Run time about 3.3 h per arm on a T4.

Status: structure, losses and gradients are tested locally (CORN loss equals the `coral-pytorch` reference). No accuracy has been measured.
SE, EMD and CORN are published components (Hu 2018; Hou 2016; Shi 2023). Their use in this pipeline is new to us, but that is not a
publishable novelty claim until a literature check is done. The `convnext_s22k` 73.25% is a log-only number; compare these arms
with the re-run that saves `probs.npz`.
