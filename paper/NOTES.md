# NOTES: paper.tex (IEEE conference paper, knee-OA KL grading)

Built with MiKTeX `pdflatex` + `bibtex` (IEEEtran, conference mode, US Letter, 10 pt). 8 PDF pages (7.4 pages of content; the last page holds the end of the references).
Rebuild: `pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper` inside this folder.
`scripts/` holds the code that made the figures and the extra statistics. Those scripts contain absolute paths to the original project and scratch folders; adjust them before re-running.

## 1. [VERIFY] list (things I could not confirm from the files or the primary sources)

1. **Seeds 43-46.** Derived from the code (`set_seed(SEED + s + 1)`, `SEED = 42`); the logs only call them seeds 1-4. Check, or drop the numbers from Table III and Section IV-E.
2. **cleanlab version.** The log shows `installing cleanlab ...` and no fallback message, so the package (not the built-in fallback) was used. Its version, and the scikit-learn version, were not recorded.
3. **`auto_test` folder.** Its provenance (1,526 images) is not documented anywhere in the project. The paper only says it is a folder of the Kaggle copy.
4. **Participant overlap.** File names carry participant ID and side (e.g. `9003175L.png`). The code splits train/validation at image level. Whether the dataset's folders are participant-disjoint is unknown (stated as a limitation).
5. **Yong et al. 2022 and Jain et al. 2024: pretraining status** not verified from the primary text (Fig. 6 shows them as "pretraining not verified").
6. **Yong et al. 70.2 %.** The Springer page was not accessible. 70.23 % comes from two secondary tables (Pi 2023 Table; Jeong and Lee 2025 Table 2).
7. **Pi et al. 76.93 %.** The abstract gives 76.93 % / F1 0.7665. The paper states five-fold CV on 6,604 train+val images and a separately kept 1,656-image test set; I did not confirm which of the two the headline number refers to.
8. **Chen 2019 and Jain 2024 test protocol.** Both report on OAI baseline images (abstracts); that the test split is the 1,656-image one is assumed.
9. **Jeong and Lee 2025.** Cited as the arXiv preprint (2504.19443, 71.86 %). Crossref also lists an LNCS chapter (DOI 10.1007/978-3-032-16128-4_12, pp. 125-134). Decide which to cite; the numbers were read from the arXiv text only.
10. **Kohn 2016** is cited for the KL grade definitions; its abstract is not available, so the wording "doubtful joint-space narrowing and a possible osteophyte" for G1 is the standard KL description, not a quotation.
11. **Reference details from memory of the standard records** (arXiv listing verified, venue/pages not read from the publisher): Ioffe 2015 (ICML pp. 448-456), Paszke 2019 (NeurIPS vol. 32), Pedregosa 2011 (JMLR 12:2825-2830), and the ICLR years of Gidaris 2018, Loshchilov 2019, Micikevicius 2018.
12. **Earlier-version numbers.** Only v4 (55.31 % accuracy, kappa 0.681) is quoted. The v1-v4 numbers are hard-coded in the notebook (`V_OLD`); no log for those runs is in the folder.
13. **12-model ensemble, bias-tuned (64.72 % / 0.796).** From the printed notebook output of the 12-model run, not from `results.json`.
14. **Code/weights link.** The README mentions a GitHub repository (praann07/knee-oa-kl-grading-resnet-scratch). I did not cite it because I could not check that it is public.

## 2. Inconsistencies found in your project files

1. **Pi et al. ensemble size.** `RESULTS.md` (and the generator inside the notebook) says "Ensemble of 8 CNNs"; the deck and Pi et al.'s own table say **6 models**. The paper uses 6.
2. **Pi et al. protocol note in the deck** (slide 14: "do not state clearly which split") is outdated: the paper describes five-fold CV on train+val plus a separate held-out test set.
3. **afzall003 baseline.** Deck/README call it "Custom CNN, 1.18 M params". Its README says the reported balanced accuracy 0.644 / kappa 0.753 come from the **average of two networks** (a 1,175,845-parameter base architecture and a 1.5x wider variant of about 2.6 M parameters) with a prior adjustment. The paper describes it that way.
4. **Deck slide 7 (focal-loss infographic)** shows class weights 1.0, 1.0, 2.5, 5.0, 13.3. The code uses inverse frequency: 0.506, 1.105, 0.762, 1.528, 6.682 (Table I).
5. **Two result sets.** `resnet_only_kaggle/results.json` is the final run (65.82 % raw, 65.67 % tuned). The parent folder's `results.json` / `RESULTS (1).md` and the released weights are the **12-model run** (selected 4 ResNets: 65.64 % raw, 63.67 % tuned). The README admits the weights do not reproduce the headline numbers. The paper reports the final run as the main result and the 12-model run in Table IV.
6. **Different CleanLab outputs in the two runs:** 12-model run flagged 1,475 and down-weighted 967; final run flagged 1,331 and down-weighted 988. The paper states this where the architecture comparison is discussed.
7. **Run time.** The 12-model notebook header and README say about 5.5 h (README: about 5 h); the log says 4.94 h. The final run took 2.71 h (matches the deck).
8. **Bias tuning is unstable.** The two four-ResNet ensembles differ by 2.0 points after bias tuning (65.67 % vs 63.67 %) and by 0.18 points before. The README/deck present the bias as a benefit ("better balance"); on the test set it lowered macro-F1 and kappa slightly (paper, Section VI-E).
9. **Test-set reuse across versions.** The notebook compares v1-v5 on the same 4,008 test images, and the v5 changes were chosen from v4 logs. Within a run nothing was selected on test, but the paper says this openly (Limitations).
10. **Training vs validation loss** in the logs are not comparable (training = weighted focal objective with soft labels and ordinal term; validation = plain cross-entropy). The paper states this under Fig. 5.

## 3. Numbers I computed that are not stored in your files

From `predictions_all_test.csv` (verified to reproduce `results.json` exactly): 95 % bootstrap confidence intervals (2,000 resamples, seed 0, images treated as independent), MAE of the grade, accuracy within one grade (93.76 % all / 94.63 % official, matches the 93.8 % in the README), per-class precision and recall, and the error-distance counts.
From the notebook logs: per-epoch curves, rotation-pretraining curve, timings, per-model test accuracy and kappa.
From the model code (instantiated and counted): 5,309,765 / 1,241,669 / 225,381 parameters and the per-stage counts and shapes (match the deck).
Means and standard deviations in Tables IV and V from the per-seed values.

## 4. Figures

Generated from real files (matplotlib, vector PDF): pipeline, ResNet architecture, training curves (parsed from the notebook log), confusion matrices, per-class F1, published-work comparison.
Not included: Grad-CAM and mistake galleries (images exist in the folder; left out for space), a class-distribution plot (Table I gives the counts), a version-history plot (the changes were bundled, so it would suggest an ablation that was not run), per-class validation counts (not stored).

## 5. Claims deliberately not made

No statistical test against published systems, no calibration results, no ablation of CleanLab / rotation pretraining / ordinal terms (none was run), no claim that pretraining is the cause of the accuracy gap (no experiment isolates it).
