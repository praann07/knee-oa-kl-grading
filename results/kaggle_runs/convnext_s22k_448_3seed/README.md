# convnext_s22k_448_3seed (ConvNeXt-S, ImageNet-22k weights via timm, 448 px, 3 seeds)

Status: REPRODUCED with saved predictions (re-run, zip received 2026-11-08, from C:\Users\Som Praneeth\Downloads\results (3).zip,
notebook C:\Users\Som Praneeth\Downloads\notebook06964acea3 (2).ipynb, EXP_NAME = "convnext_s22k").
Files: metrics.json, probs.npz, preds_test.csv, gap_table.csv; notebook_log.txt is the earlier (lost-zip) run's printed log.

Result (raw, no bias tuning; official 1,656-image test set; weights/ensemble fixed from validation only):
acc 0.7325 (95% CI 0.7107-0.7542) | QWK 0.8862 | balanced acc 0.7467 | macro-F1 0.7471.
Bias-tuned acc 0.7295 (tuned on validation; not the headline). Per-seed best val kappa 0.8699 / 0.8623 / 0.8646.

Both runs print the same 0.7325, so the earlier log-only number is confirmed.

Comparison with ConvNeXt-S (fb_in1k, 3 seeds, 72.77): +0.48 points, exact McNemar p = 0.5195
(base-only-correct 55, s22k-only-correct 63, n = 1656). Not significant; the CI half-width is about 2.2 points.
Report as "on par", not as an improvement.
