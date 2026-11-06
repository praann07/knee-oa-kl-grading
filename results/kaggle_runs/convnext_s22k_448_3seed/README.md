# convnext_s22k_448_3seed (ConvNeXt-S, ImageNet-22k weights via timm, 448 px, 3 seeds)

Status: results.zip was LOST (Kaggle session timed out before download). Only the printed notebook log survives:
`notebook_log.txt` (text outputs of the saved notebook C:\Users\Som Praneeth\Downloads\notebook06964acea3.ipynb).

Printed result: raw acc 0.7325 | tuned acc 0.7295 | tuned kappa 0.8862 | tuned bal acc 0.7593.
Per-seed best val kappa: 43 0.8699, 44 0.8623, 45 0.8646.
Not available: metrics.json, probs.npz, preds_test.csv -> no CI, no McNemar, cannot enter select_on_val.py.
Dataset mount was /kaggle/input/datasets/tommyngx/kneeoa (counts identical to shashwatwork copy: train 5778 / test 1656).
Do NOT use this number as a paper headline until the run is reproduced with saved predictions.
