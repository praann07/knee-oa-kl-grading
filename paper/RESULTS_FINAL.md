# Final results table (clean protocol, official 1,656-image test set)

Prepared 2026-11-22. Experiments are stopped. Every number traces through `paper/NUMBER_TRACE.md` (section "Added 2026-11-22" and earlier). Test numbers are reporting only: the headline was chosen on validation data by `kaggle_ablation/select_on_val.py` (metric NLL, fixed in advance, run once, `results/final_selection.json`).

Protocol: participant-grouped validation split (train 4,814 / val 964 images, no participant overlap), best-validation checkpoint, probability-averaged seed ensemble, test scored once, raw argmax decoder. CI = bootstrap 95 % on accuracy. p = exact McNemar test on raw test predictions against the headline model.

## Table 1. Test results (raw argmax)

| Model | Params (M) | Seeds | Acc % | 95% CI | QWK | Bal. acc | Macro-F1 | G1 recall | McNemar p vs headline |
|---|---|---|---|---|---|---|---|---|---|
| ResNet, from scratch, image split (baseline224) | 5.31 | 2 | 67.27 | 64.9-69.5 | 0.8399 | 0.6720 | 0.6762 | 0.365 | <0.001 |
| ResNet, from scratch, participant split | 5.31 | 2 | 67.75 | 65.4-70.0 | 0.8426 | 0.6830 | 0.6841 | 0.378 | <0.001 |
| ResNet-50 pretrained | n/t | 4 | 69.02 | 66.8-71.1 | 0.8606 | 0.7124 | 0.7206 | 0.503 | <0.001 |
| ResNet-50 + fixed Haar wavelet, gated | n/t | 4 | 69.57 | 67.3-71.9 | 0.8686 | 0.7244 | 0.7237 | 0.527 | <0.001 |
| DINOv2 ViT-B/14, attention pool, 25 ep | n/t | 3 | 71.68 | 69.4-74.0 | 0.8754 | 0.7427 | 0.7379 | 0.534 | 0.090 |
| EfficientNetV2-S | n/t | 3 | 72.16 | 70.0-74.5 | 0.8804 | 0.7388 | 0.7382 | 0.507 | 0.195 |
| ConvNeXt-S, ImageNet-1k | n/t | 3 | 72.77 | 70.5-74.9 | 0.8837 | 0.7456 | 0.7502 | 0.510 | 0.519 |
| **ConvNeXt-S, ImageNet-22k (headline, chosen on validation)** | 49.46 | 3 | **73.25** | 71.1-75.4 | 0.8862 | 0.7467 | 0.7471 | 0.540 | reference |
| ConvNeXt-S 22k + LLRD 0.85 | 49.46 | 3 | 73.49 | 71.4-75.5 | 0.8846 | 0.7523 | 0.7506 | 0.527 | 0.699 |
| ConvNeXt-S 22k + multi-view (full + joint band, gated) | 50.64 | 3 | 73.61 | 71.5-75.7 | 0.8864 | 0.7481 | 0.7464 | 0.490 | 0.637 |

n/t = parameter count not traced to a saved file (not reported). Params of the 22k, LLRD and multi-view arms: `paper/trace/params_llrd_mv.txt`; scratch ResNet: `paper/NOTES.md` line 41.

Single-seed and 2-seed rows of the same families (ConvNeXt-S 1-seed 72.89, ConvNeXt-S + wavelet 1-seed 72.52, ResNet-50 2-seed 68.78, ResNet-50 + wavelet 2-seed 71.44, DINOv2 12-epoch 71.50) are in `results/RESULTS_TABLE.md`.

## Table 2. Validation-only selection (what chose the headline)

4 arms with saved `probs.npz` (DINOv2 12-epoch excluded in advance as the duplicate of the 25-epoch arm; see `ROADMAP.md`).

| Arm | Val acc % | Val QWK | Val NLL (selection metric) |
|---|---|---|---|
| ConvNeXt-S 22k | 72.51 | 0.8702 | **0.6994** |
| ConvNeXt-S 22k + LLRD | 71.99 | 0.8672 | 0.7074 |
| ConvNeXt-S 22k + multi-view | 71.58 | 0.8610 | 0.7121 |
| DINOv2 attn, 25 ep | 70.54 | 0.8603 | 0.7510 |

Greedy ensemble on validation NLL picked only ConvNeXt-S 22k. The three pre-declared test candidates: A (validation-selected ensemble, headline) = B (best single arm) = 73.25 % (CI 71.1-75.4, QWK 0.8862); C (equal-weight ensemble of all 4 arms) 73.13 % (CI 71.0-75.2, QWK 0.8856), McNemar vs B p = 0.901.

## What the table supports, and what it does not

- Supported: the headline (ConvNeXt-S 22k, 73.25 %) is clearly ahead of the scratch ResNet and the pretrained ResNet-50 rows (67.3-69.6 %), McNemar p < 0.001 against each. Other pairs (for example EfficientNetV2-S vs ResNet-50) were not tested.
- Not supported: any claim that LLRD, multi-view, wavelet fusion, DINOv2 or EfficientNetV2-S differs from ConvNeXt-S 22k. Every McNemar p is above 0.05 and every CI overlaps.
- LLRD and multi-view are lower than plain 22k on validation QWK in all three seeds (per-seed values in the trace), so validation does not select them even though their raw test accuracy is 0.2-0.4 points higher (inside the noise).
- Efficiency: the only small model (scratch ResNet, 5.31 M) is 5-6 points below the headline. There is no evidence of an accuracy-per-parameter advantage. Do not write "efficient" or "lightweight".
- Do not write "SOTA" or "best". The only higher published number (Pi et al. 2023, 76.93 %) was selected on the test labels.
- All accuracies are within the ~2.2-point CI half-width of each other for the top five rows.
