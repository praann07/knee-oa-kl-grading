# Run on Kaggle (KNEE_OA_FINAL_RUN.ipynb)

1. New notebook. Upload `KNEE_OA_FINAL_RUN.ipynb`. Settings: Accelerator = GPU T4 x2 (or P100); Internet = ON (needed to download ImageNet ResNet-50 weights unless you add a weights dataset; turn it OFF after the first run if you add the weights dataset).
2. Add Input: the knee X-ray dataset (search "Knee Osteoarthritis Dataset with Severity Grading"; the notebook finds any folder with train/ and test/ folders 0–4, so the exact slug only needs to contain that folder).
3. Optional, for the v5 reuse (only the baseline224 arm): add your v5 output files (`sample_weights (1).npy`, `ssl_d (1).pt`) as a dataset. Missing files are fine: the notebook recomputes and prints which path it took.
4. Keep SMOKE_TEST = True. Run All (about 5–10 min). Check the STAGE REPORT: every line must read PASS. Then set SMOKE_TEST = False, and set EXP_NAME = "participant_split" (first real run, about 2 h GPU on T4 x2, estimate).
5. Results: `/kaggle/working/results/<arm>/metrics.json` and `preds_test.csv`; `/kaggle/working/gap_table.csv`; `/kaggle/working/results.zip`; `/kaggle/working/run_report.json`.
6. Send back: `/kaggle/working/results.zip` (download from the Output tab).
7. Run another arm: change EXP_NAME, Save Version, Run All. Kaggle starts /kaggle/working empty each run. Finished arms carry over: add results.zip as Input and unzip it to /kaggle/working/. A half-finished arm restarts from epoch 0 in a new run (checkpoints are not in the zip); the epoch checkpoint only protects against interruption within one 12 h session.
