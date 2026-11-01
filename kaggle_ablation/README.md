# Ablation + participant split + decoding fix (Kaggle)

Built from your v5 ResNet cell (`base_cell1.py`). Only the edits in `make_run_experiment.py` differ.

## Files
| File | What | Run where |
|---|---|---|
| `00_audit_participants.py` | Reads file names: participant IDs, overlap between train and test folders | Kaggle CPU, ~10 s |
| `run_experiment.py` | Training for ONE experiment, chosen by `EXP_NAME` | Kaggle GPU T4 |
| `analyse_runs.py` | Decoding fix (bagged bias) + paired comparison of all runs | Kaggle CPU, few min |
| `make_run_experiment.py` | Rebuilds `run_experiment.py` from `base_cell1.py` (only if you change the edits) | local |

## Order
1. **Add input**: your old `artifacts_v5` folder (from the v5 run's output). Set `EXP_SHARED_DIR` in `run_experiment.py` to its path. [VERIFY]
2. **Run `00_audit_participants.py`** (paste into a notebook). Check the printed ID pattern and the train/test overlap.
   If it says "no 5+ digit ID", stop: fix `participant_id()` first.
3. **Smoke test**: in `run_experiment.py` set `QUICK_TEST = True` and `EXP_NAME = "participant_split"`, run it (~5 min).
   Then set `QUICK_TEST = False`.
4. **Runs**, one notebook commit each (`Save & Run All (Commit)`, GPU T4 x2). Change only `EXP_NAME`:

| `EXP_NAME` | Changes vs baseline | Reuses v5 CleanLab + SSL? | Time (2 seeds) |
|---|---|---|---|
| `baseline` | none (control) | yes | ~55 min |
| `no_cleanlab` | sample weights all 1 | SSL only | ~55 min |
| `no_ssl` | random init (no rotation pre-training) | CleanLab only | ~55 min |
| `no_ordinal` | ordinal soft labels + ordinal MSE off | yes | ~55 min |
| `no_focal` | focal gamma 0 (plain weighted CE) | yes | ~55 min |
| `no_ema` | EMA off | yes | ~55 min |
| `participant_split` | participant-grouped train/val split | no (recomputed) | ~1h50 |

   Each run writes to `/kaggle/working/abl/<EXP_NAME>/`. Download the zip of each.
   Seeds 0,1 = seeds 43,44 (the same as your v5 run), so runs compare fairly to `baseline`.
5. **Analysis**: add all run folders as one input (or run in the same session), then run `analyse_runs.py`.
   It writes `analysis_summary.json`.

## Notes
- **Not yet run end to end.** The smoke test on synthetic data is what this folder was checked with. Run step 3 first.
- **Decoding fix**: `analyse_runs.py` compares raw, the paper's single bias, a bagged bias (average over 200
  bootstrap resamples of validation), and expected-grade thresholds. All are tuned on validation only.
  Report all four; pick the bagged one only if it is stable (small bootstrap SD) and does not hurt validation.
  Decide that rule before you look at test numbers.
- **Seeds**: 2 seeds per ablation is cheap but noisy (your v5 per-seed accuracy spread was about 0.7 points).
  A difference smaller than the paired 95% interval is not a finding. Add seeds 2 and 3 for any effect you want to claim.
- **Participant split**: the official test folders may share participants with train. The audit shows this; the
  participant run only fixes train vs validation. Report the test overlap either way.
