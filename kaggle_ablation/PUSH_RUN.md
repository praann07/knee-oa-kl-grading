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
