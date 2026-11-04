# Benchmark protocol audit: Pi et al. 2023, 76.93% accuracy, F1 0.7665
Method: pages were read through WebFetch, which returned quoted lines, not the raw files. UNVERIFIED means I did not read it from the source itself. The 15-tool-call cap ended part (b) early.

## (a) What sits behind 76.93%
- Data: Chen et al. OAI knee images, 5778 train / 826 val / 1656 test (7:1:2), 8260 in total. Test set "remained entirely separate and was not involved in the training process". https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/ and https://github.com/sunwxxpi/Knee-KL-Grade-Classification (README: 8260 images)
- The paper never calls the 1656 images "official"; it does not say either way. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- Cross-validation: stratified 5-fold on the merged 6604 train+val images, 4:1 train:val per KL grade, "average of the five evaluations". Table 3 says results come from 5-fold CV. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- Participant split: paper silent (it only notes 4796 participants). Code uses StratifiedKFold(shuffle=True, random_state=42) on labels only. make_csv.py uses no participant id. So folds are image-level, not participant-grouped. https://raw.githubusercontent.com/sunwxxpi/Knee-KL-Grade-Classification/HEAD/OAI-KL/main.py and .../OAI-KL/make_csv.py
- Validation folds come from ./KneeXray/train/train.csv. Early stopping and checkpoints use val-fold loss. main.py has no test loader. https://raw.githubusercontent.com/sunwxxpi/Knee-KL-Grade-Classification/HEAD/OAI-KL/main.py
- Test inference: test_auto.py loads every fold .pt file and predicts ./KneeXray/test/test_correct.csv, one submission CSV per checkpoint. https://raw.githubusercontent.com/sunwxxpi/Knee-KL-Grade-Classification/HEAD/OAI-KL/test_auto.py
- Ensemble search, paper: "all combinations" tried, "the best ... identified as the representative performance". No split named. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- Ensemble search, code: ensemble_combinations.py loops over 2 to 8 of the 8 models, reads ./KneeXray/test/test_correct.csv, scores accuracy_score and macro F1 on it, ranks by accuracy + macro F1, keeps the best of hard/soft/mix voting. So the ensemble was chosen by scoring on the 1656-image test set, not on validation. https://raw.githubusercontent.com/sunwxxpi/Knee-KL-Grade-Classification/HEAD/OAI-KL/ensemble_combinations.py
- Headline numbers: abstract and Table 6 (six models, mix voting) give 0.7693 / 0.7665 and do not name the split; the code's only labelled ensemble scoring is on the test set. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- UNVERIFIED: image-size choice ("two performance metrics", split unnamed) and Optuna tuning (main_optuna.py, score_auto.py were not read). https://github.com/sunwxxpi/Knee-KL-Grade-Classification/tree/HEAD/OAI-KL
- UNVERIFIED: write_performance.py (final cross-combination pick) not read; the paper's code link is a different repo, RTOS-KGU/KLGrade, not read. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- Paper reports no ROI, cropping or localisation; only resizing, and it dropped flip, CLAHE and histogram variants. https://pmc.ncbi.nlm.nih.gov/articles/PMC10739741/
- VERIFIED 2026-11-04 by reading the raw files via the GitHub API (repo sunwxxpi/Knee-KL-Grade-Classification, commit 460ba09): ensemble_combinations.py reads ./KneeXray/test/test_correct.csv as the label source, calculate_performace() computes accuracy_score + macro f1_score against it for every combination of 2..8 models and each of hard/soft/mix voting, and the "best" save keeps the voting rule with the highest accuracy + macro F1. make_csv.py builds the CSV by globbing image files per grade folder, with no participant id. main.py and main_optuna.py both use StratifiedKFold(n_splits=k, shuffle=True, random_state=42) on train_dataset.get_labels(). Still unread: write_performance.py (final cross-combination pick), test_auto.py, score_auto.py.

## (b) Evidence found
- (i) ROI or joint-space cropping: no OAI or Chen/Mendeley run with the same backbone on full image vs crop, with numbers, was found. Chen/Mendeley data link: https://data.mendeley.com/datasets/56rmx5bjcr/1 (from the Pi paper).
- UNVERIFIED (search snippet, no numbers): reviews say cropping the knee ROI improves KL grading. https://pmc.ncbi.nlm.nih.gov/articles/PMC10631128 (snippet source not confirmed)
- UNVERIFIED (snippet, no numbers): Knee-xRAI reports an ablation where joint-space segmentation helps, on 5,820 OAI and MOST radiographs. https://arxiv.org/pdf/2604.23435 (PDF text unreadable; saved locally)
- UNVERIFIED (snippet): a YOLO-style ROI localiser feeds 224x224 patches to a ViT-CORAL model on kneeKL224; no ablation numbers seen. https://arxiv.org/pdf/2601.00879
- (ii) Foundation or medical-pretrained backbones (DINOv2, RAD-DINO, BiomedCLIP, MedSigLIP, RadImageNet): no knee KL number found. The search returned none for these names.
- UNVERIFIED: an MSK radiograph foundation model paper includes an OAI knee KL evaluation; numbers not read. https://arxiv.org/pdf/2602.03076
- Next step: the three PDFs were saved under C:\Users\Som Praneeth\.claude\projects\C--Users-Som-Praneeth-Desktop-dl-final-complete-project-resnet-only-kaggle\47e6058d-134c-493b-ab7d-6d5557f962e4\tool-results\ ; read them with the Read tool (pages parameter) or fetch arxiv.org/html versions.

## Verdict
76.93% comparable to ours (official 1656 test set, participant-grouped validation from train, no test tuning): NO. Per the code, folds are image-level and the ensemble was picked by scoring on the test set.
