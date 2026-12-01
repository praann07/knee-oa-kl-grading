# Auditing the Knee Osteoarthritis Severity Benchmark: Clean Baselines, a Split Check and a Wavelet-Fusion Null Result

> **POLICY FLAG: MIDL 2027 does not allow LLM-written substantive text.** This draft (2026-12-02) was written with an LLM assistant and is a scaffold. The human authors must write the abstract, introduction, related work, discussion, limitations and conclusion themselves before any MIDL submission. The numbers, tables and figures are reusable. Mirrors `paper/paper_v4.tex` (same content); the figures are `paper/figures/fig_arms_v4.pdf` and `paper/figures/fig_confusion_headline.pdf`.
>
> **Rules kept:** headline = `convnext_s22k_448_3seed`, selected on validation by `select_on_val.py` (run once); LLRD and multi-view are reported but not selected; no "SOTA / best / efficient" claims; every number traces to `paper/RESULTS_FINAL.md`, `results/RESULTS_TABLE.md` or `paper/NUMBER_TRACE.md` (new rows needed: `paper/NUMBER_TRACE_NEW_ROWS_v4.md`).

**Authors:** M. Som Praneeth, Charith Dasari (Amrita Vishwa Vidyapeetham, Coimbatore).

## Abstract

Papers on the public Knee Osteoarthritis Severity Grading dataset report Kellgren–Lawrence (KL) accuracies from about 66% to 77% under protocols that differ in split, model count and selection. We audit this benchmark rather than propose a method. The official test folder shares no participant with training (0 of 828 test participants). In a controlled check with a from-scratch ResNet (5.31 M parameters) and two seeds, a participant-grouped validation split changed official-test accuracy by 0.48 points (67.75% against 67.27%), within the roughly $`\pm2`$-point interval of the test set. The public code behind the highest published number we examined (76.93%) scores model combinations against the test labels, so we do not treat it as a target. Under validation-only selection among four candidate arms (validation negative log-likelihood), a ConvNeXt-Small pretrained on ImageNet-22k reaches 73.25% accuracy (95% interval 71.1–75.4%, quadratic $`\kappa`$ 0.886) on the official 1,656-image test folder, as one probability-averaged ensemble of three seeds (49.46 M parameters) scored once. Two variants that were not selected on validation, layer-wise learning-rate decay (73.49%) and a multi-view branch (73.61%), are not distinguishable from it (McNemar $`p=0.70`$ and $`0.64`$); nor are ConvNeXt-Small pretrained on ImageNet-1k (72.77%), EfficientNetV2-S (72.16%) and DINOv2 ViT-B/14 (71.68%) ($`p\geq0.09`$). A gated Haar-wavelet branch gives no measurable gain: ResNet-50, four seeds, 69.02% to 69.57% ($`p=0.54`$); ConvNeXt-Small, one seed, 72.89% to 72.52% ($`p=0.66`$). Of the 443 errors of the headline model, 416 (94%) are off by one grade, and recall for the doubtful grade G1 is 0.54.

## VERIFY before submission

1. Training hyper-parameters of the three timm 22k arms (head lr 1e-3, EMA 0.998, warm-up, weight decay) are assumed equal to the 1k ConvNeXt script; only lr 1e-4, batch, epochs, gamma, ord_lambda are in `metrics.json`.
2. McNemar form: p-values against the headline are exact; the earlier audit p-values (.54, .66, .42, .90, .0001, .82, .92, .17) are chi-square with continuity correction. Confirm per quoted number.
3. Per-seed test accuracies for the 22k arms are not saved in the files read; "3 seeds" rows are one ensemble.
4. Other-knee numbers 78.1 / 66.8 / 9.8 / 7.4 come from the earlier 72.77 ConvNeXt-1k model, not the headline.
5. Test scores are visible at the end of each run, so the order of arms was not blind to the test set (Limitation iii).
6. Tiulpin 66.71: trained on OAI, tested on an external cohort (MOST); the old paper.tex said "3,000 OAI subjects" and v4 drops that count.
7. Parameter counts are traced only for the scratch ResNet (5.31 M), 22k (49.46 M), LLRD (49.46 M) and multi-view (50.64 M).
8. The Alkhatatbeh 2026 statements come from search-result summaries, not the full text.

---

**Keywords.**

knee osteoarthritis, Kellgren–Lawrence grading, benchmark audit, participant-level split, ConvNeXt, DINOv2, wavelet fusion, negative result



# Introduction

Osteoarthritis (OA) is the most common form of arthritis in adults. An estimated 595 million people had OA worldwide in 2020, and the knee was the most common site (GBD 2021 Osteoarthritis Collaborators 2023). Knee OA is assessed on plain radiographs with the Kellgren–Lawrence (KL) scale (Kellgren and Lawrence 1957), which assigns one of five grades, from G0 (no radiographic OA) to G4 (severe OA), according to osteophytes, joint-space narrowing, sclerosis and bone deformity (Kohn et al. 2016). The scale is subjective: in a multi-reader reliability study, inter-observer agreement for KL grading on extended-view radiographs was a weighted $`\kappa`$ of only 0.56 (Gossec et al. 2008).

Deep convolutional neural networks (CNNs) have been applied to automatic KL grading since 2016 (Antony et al. 2016; Tiulpin et al. 2018). A widely used public benchmark was released by Chen *et al.* (Chen et al. 2019; Chen 2018), and most recent systems fine-tune networks pretrained on ImageNet or on image–text pairs (Chen et al. 2019; Pi et al. 2023; Jeong and Lee 2025; Momenpour and Mallouh 2025). The doubtful grade G1 is consistently the hardest to predict (Pi et al. 2023). Papers on this benchmark change several things at once (backbone, input size, ensembling, extra feature branches, split), and rarely report seeds or paired tests, so it is unclear which change is responsible for a reported gain.

We therefore audit the benchmark under one recipe instead of proposing a new method. We claim no new architecture and rank no method above another. The contributions are:

1.  A split audit. We check that the official test folder shares no participant with training, and we compare an image-level with a participant-grouped validation split under one recipe. The measured effect on official-test accuracy is about zero within the noise of the test set (Section 3.2). This is a two-seed check with one small network and does not settle the question for other models.

2.  A selection audit. We read the public code of the highest published number we examined, list published accuracies with the model type (single network or ensemble) and the protocol status, and mark which ones we could not verify (Section 7).

3.  Clean baselines with a validation-only selection. ConvNeXt-Small (ImageNet-22k and ImageNet-1k weights), EfficientNetV2-S and DINOv2 ViT-B/14 are trained with selection on a participant-grouped validation split only. The headline arm is chosen among four candidates by validation negative log-likelihood with a script that runs once, and is evaluated once on the official test folder with confidence intervals and paired tests. Each headline row is a probability-averaged ensemble of three seeds, which we state wherever it is reported (Sections 4.8 and 6.4).

4.  Null results. A gated Haar-wavelet branch gives no measurable gain on two backbones (Section 6.2), and neither layer-wise learning-rate decay nor a multi-view branch is distinguishable from the headline arm (Section 6.5).

5.  An error breakdown. Most errors of the headline model are one grade away from the reference, and they concentrate at the G0–G1 and G1–G2 boundaries (Section 6.6).

An exploratory, test-set-descriptive look at how often the two knees of one participant share a grade is in Section 6.7; we draw no conclusion from it.

# Related Work

## Pretrained deep models for KL grading

Antony *et al.* (Antony et al. 2016) regressed KL grades with CNNs, and Tiulpin *et al.* (Tiulpin et al. 2018) used a Siamese CNN that reached a quadratic weighted $`\kappa`$ of 0.83 and 66.71% accuracy when trained on the Osteoarthritis Initiative (OAI) and tested on an external cohort (MOST). Chen *et al.* (Chen et al. 2019) located the knee with a YOLOv2 detector, fine-tuned popular CNNs with an ordinal loss, and reached 69.7% accuracy (VGG-19) and a mean absolute error (MAE) of 0.344 on the OAI baseline images; the dataset they released (Chen 2018) is the one used here. Yong *et al.* (Yong et al. 2022) added an ordinal regression module to a DenseNet-161, which later studies report at 70.2% accuracy (Pi et al. 2023; Jeong and Lee 2025). Jain *et al.* (Jain et al. 2024) proposed OsteoHRNet at 71.74% accuracy and 0.311 MAE. Pi *et al.* (Pi et al. 2023) ensembled six ImageNet-pretrained CNNs and reported 76.93% accuracy and an F1 score of 0.7665. The ensemble was assembled by trying combinations of member networks, and the paper does not name the split that scored this search. We read the authors’ public repository (commit 460ba09)[^1]. Its script `ensemble_combinations.py` loads the test labels from `./KneeXray/test/test_correct.csv`, scores every 2- to 8-member combination of the eight networks under hard, soft and mixed voting by accuracy plus macro F1 against those labels, and keeps the voting rule with the highest score for each combination. We did not read the script that ranks the combinations afterwards. The cross-validation folds in `main.py` and `main_optuna.py` come from `StratifiedKFold` on the grade labels, and `make_csv.py` records no participant identifier. Jeong and Lee (Jeong and Lee 2025) fine-tuned a pretrained CLIP ViT-B/16 (71.86% accuracy). Momenpour and Abu Mallouh (Momenpour and Mallouh 2025) transferred ImageNet weights to an EfficientNetB5, reaching 66.36% accuracy with the original labels; after relabelling and outlier removal the accuracy was 82.07%, but against relabelled test labels, which makes it not comparable. The modern backbones we use are ConvNeXt (Liu et al. 2022), EfficientNetV2 (Tan and Le 2021) and the self-supervised DINOv2 vision transformer (Oquab et al. 2024).

## Evaluation protocols

Alkhatatbeh *et al.* (Alkhatatbeh et al. 2026) use a strict patient-wise split on OAI and a second cohort and report about 70% internal accuracy. We know this paper only from search-result summaries, not its full text. According to those summaries, the authors state that studies above 75–80% accuracy without patient-wise splits likely overestimate performance by 10–20 points; it appears to be an estimate from comparing studies, and we did not find a controlled experiment in which one model is trained under both splits. Our own check (Section 3.2) is such an experiment on a small scale. It varies only the validation split used for model selection, and it scores on the official test folder, whose participants are already disjoint from training. It therefore does not test the claim for studies that also score on an image-level test split, and it neither confirms nor contradicts it.

## Frequency-domain features

Two recent papers add frequency information to knee grading. Ben Ammar *et al.* (Ben Ammar et al. 2026) combined a spatial stream with a wavelet stream that selects among Haar, Symlet and Daubechies bases, and reported a mean accuracy of 76.3% (95% CI 71.6–80.8%) under five-fold patient-isolated cross-validation. Li *et al.* (Li et al. 2026) applied a 2D Fourier module and a sigmoid spatial gate to the final features of a ConvNeXt-Base, with graph reasoning and an evidential ordinal head, on their own patient-wise split of OAI radiographs. We found no work that injects the sub-bands of a fixed multi-level Haar transform into two mid-level stages of a pretrained network through a gated residual, which is the design we test; this is a statement about the sources we searched and not a proof of absence.

## Training from scratch and self-supervision

We found one public from-scratch system (afzall003 2026): an average of two small VGG-style CNNs trained without pretrained weights, with a balanced accuracy of 0.644 and quadratic $`\kappa`$ of 0.753 on the official test split, but no accuracy. Predicting the rotation applied to an image is a label-free pretext task (Gidaris et al. 2018), which we use for the from-scratch arms.

# Dataset and Protocol

## Data

We used the Knee Osteoarthritis Severity Grading Dataset (Chen 2018), derived from the OAI baseline cohort, through its Kaggle copy. The official `train` folder has 5,778 images and the official `test` folder 1,656 images, both in five KL-grade subfolders. All images are $`224\times224`$ pixels. Images carry a participant identifier and a knee side in the file name, so the participant overlap can be computed from the names. The official test folder shares no participant with the training folder (0 of 828 test participants appear in training).

Table 1 gives the class counts of the official test folder. The minority grade G4 has about 3% of the images.

| Grade | Name     | Images |
|:------|:---------|-------:|
| G0    | Healthy  |    639 |
| G1    | Doubtful |    296 |
| G2    | Minimal  |    447 |
| G3    | Moderate |    223 |
| G4    | Severe   |     51 |
| Total |          |  1,656 |

Class counts of the official test folder (1,656 images). {#tab:data}

## Two validation protocols

The image-level protocol splits the training folder by image: 85% of images for training and 15% for validation, stratified by grade. It gives 4,911 training and 867 validation images. Because the two knees of a participant can fall on either side, 737 of the 867 validation images (85.0%) have their other knee in training.

The participant-grouped protocol uses `StratifiedGroupKFold` with six folds and takes the first fold as validation, so that no participant appears in both training and validation. It gives 4,814 training images from 2,407 participants and 964 validation images from 482 participants, with zero shared participants. All pretrained arms use this protocol. In both protocols the official `test` folder is used only for reporting.

## Preprocessing and augmentation

Each image was converted to grayscale and scaled to $`[0,1]`$. The ResNet arms used the native $`224\times224`$ size. The ConvNeXt and EfficientNet arms resized the images to $`448\times448`$ (bilinear); because the source images are $`224\times224`$, this adds no detail and only gives the network a finer feature grid. Augmentation ran on the GPU: rotation $`\pm15^{\circ}`$, translation $`\pm10\%`$ of the image, zoom 0.85–1.15, horizontal flip ($`p=0.5`$), gamma 0.74–1.35, brightness and contrast $`\pm20\%`$ and a mean-preserving contrast change. Validation and test images were not augmented. Scratch models take $`[-1,1]`$ inputs replicated over three channels. Pretrained models use the ImageNet mean and standard deviation.

# Methodology

## Scratch ResNet

The scratch model is a five-million-parameter residual network (5,309,765 parameters) with an entry block (3$`\times`$<!-- -->3 convolution with 64 channels, batch normalisation (BN) (Ioffe and Szegedy 2015), ReLU and $`2\times2`$ max pooling), four stages with 64, 128, 256 and 256 channels, a global average pooling layer, and a head of Linear(256, 256) without bias, BN, ReLU, dropout 0.4 and Linear(256, 5). Stages 2–4 start with a stride-2 convolution. Each residual block (He et al. 2016) applies two $`3\times3`$ convolutions and adds its input before the final ReLU. It was initialised by rotation-prediction pretraining (Section 4.5).

## Pretrained backbones

The ResNet-50 arm uses torchvision’s ResNet-50 with ImageNet weights (Deng et al. 2009; He et al. 2016), with the classifier replaced by dropout 0.4 and Linear(2048, 5). The ConvNeXt-S ImageNet-1k arm uses torchvision’s ConvNeXt-Small with ImageNet weights (Liu et al. 2022), stochastic depth 0.2, and a head of dropout 0.4 and Linear(768, 5), at 448 px input. The EfficientNetV2-S arm uses torchvision’s EfficientNetV2-S with ImageNet weights (Tan and Le 2021) and a head of dropout 0.4 and Linear(1280, 5), at 448 px input. The ConvNeXt and EfficientNet arms trained in half precision (fp16 autocast).

The headline arm and its two variants use the `timm` ConvNeXt-Small checkpoint `convnext_small.fb_in22k_ft_in1k_384` (pretrained on ImageNet-22k and fine-tuned on ImageNet-1k at 384 px; the run configuration lists `convnext_small.fb_in22k_ft_in1k` as the fallback), with 49.459 M parameters, 448 px input, batch size 16, 20 epochs, learning rate $`10^{-4}`$, focal $`\gamma=2`$ and ordinal weight $`\lambda=0.05`$ (the run configuration in each arm’s `metrics.json`). **LLRD** multiplies the learning rate of each lower stage by 0.85 (layer-wise decay; same checkpoint, 49.459 M parameters). **Multi-view** applies the same backbone to the full image and to a central band covering 0.43 of the image height (192 of 448 rows, taken from the same augmented tensor) and combines the two pooled features with a learned per-channel gate $`g=\sigma(W[\mathbf f_1;\mathbf f_2])`$, as $`g\mathbf f_1+(1-g)\mathbf f_2`$. The gate bias is initialised so that $`g\approx0.88`$ at the start (mostly the full view). The gate adds 1.180 M parameters (50.639 M in total) and the batch size is 12 instead of 16. Because the source images are $`224\times224`$, the band contains no pixels that the full view does not.

## DINOv2 ViT-B/14

The DINOv2 arm uses the Hugging Face checkpoint `facebook/dinov2-base` (a ViT-B/14 pretrained without labels (Oquab et al. 2024)) at $`280\times280`$ input, which gives 400 patch tokens. Stochastic depth is 0 because even a small value changed the pretrained features in our tests. The head pools the patch tokens with 8 learned attention-pooling queries (multi-head attention followed by layer normalisation) and concatenates the class token with the 8 pooled vectors, so the classifier is dropout 0.4 and Linear($`768\times9`$, 5). The top transformer block has learning rate $`10^{-4}`$, each lower block’s rate is multiplied by 0.8 (layer-wise decay), and the head uses $`10^{-3}`$. The first run used 12 epochs with batch size 16 (71.50%; its validation $`\kappa`$ was still rising). A second run with 25 epochs scored 71.68% (McNemar $`p=0.84`$ against the 12-epoch run), and it is the DINOv2 row of Table 2 and of the selection in Section 4.8.

## Gated wavelet fusion

The wavelet branch applies a fixed two-dimensional Haar transform, implemented as a stride-2 convolution with four non-trainable $`2\times2`$ filters (approximation LL and three detail bands LH, HL, HH). It is applied four times, giving sub-bands at four resolutions. At the stride-8 scale, the level-3 approximation, the level-3 details and the level-2 details (average-pooled) are stacked and passed through a trainable $`3\times3`$ convolution to the width of the backbone stage. At the stride-16 scale, the level-4 approximation, the level-4 details and the level-3 details (average-pooled) are processed in the same way. Every high-frequency sub-band reaches a trainable convolution.

The branch is fused into two backbone stages: for the ResNet-50, after `layer2` (512 channels) and `layer3` (1,024 channels); for the ConvNeXt, after stage 2 (192 channels) and stage 3 (384 channels). A gated fusion combines the spatial feature $`\mathbf{f}`$ and the wavelet feature $`\mathbf{w}`$ with a learned per-channel, per-location gate $`g`$, and adds the result residually,
``` math
\begin{equation}
\begin{split}
\mathbf{f}&\leftarrow\mathbf{f}+\mathrm{Conv}_{1\times1}\big(g\odot\mathbf{s}+(1-g)\odot\mathbf{v}\big),\\
\mathbf{s}&=\mathrm{Conv}_{1\times1}(\mathbf{f}),\ \mathbf{v}=\mathrm{Conv}_{1\times1}(\mathbf{w}),\\
g&=\sigma\big(\mathrm{Conv}_{1\times1}([\mathbf{s};\mathbf{v}])\big).
\end{split}
\label{eq:fuse}
\end{equation}
```
On the ConvNeXt the output convolution starts with small random weights (standard deviation $`10^{-3}`$) so that the pretrained features are almost unchanged at the first step. The backbone and the wavelet branch were trained together.

## Rotation pretraining (scratch arms)

Each training image was rotated by $`r\cdot 90^{\circ}`$ with $`r\in\{0,1,2,3\}`$ and a linear head predicted $`r`$, for 15 epochs with AdamW (learning rate $`10^{-3}`$, weight decay $`2\times10^{-2}`$). The backbone weights were then loaded into the fine-tuned model, and the rotation head was excluded from fine-tuning.

## Loss and optimisation

The loss is a class-weighted focal loss (Lin et al. 2017) with $`\gamma=2`$ against ordinal soft targets, in which 15% of the label mass is spread over neighbouring grades. An ordinal term penalises the squared error of the expected grade with weight $`\lambda=0.05`$, ramped up over 15 epochs. Class weights are inverse-frequency.

Training used AdamW (Loshchilov and Hutter 2019) with weight decay $`2\times10^{-2}`$ and gradient-norm clipping at 1.0. The scratch arms ran 80 epochs at learning rate $`10^{-3}`$ with batch size 32. The ResNet-50 arms ran 25 epochs with learning rate $`10^{-4}`$ for the backbone and $`10^{-3}`$ for the head, batch size 32. The ConvNeXt arms ran 20 epochs at the same learning rates with batch size 16, the EfficientNetV2-S arm 12 epochs with backbone learning rate $`3\times10^{-4}`$ and batch size 16, and the DINOv2 arms as described in Section 4.3. All used linear warm-up over three epochs and then a per-step cosine decay. An exponential moving average (EMA) of the weights with decay 0.998 (Polyak and Juditsky 1992) was evaluated after every epoch, and the checkpoint with the highest validation quadratic $`\kappa`$ was kept. The EfficientNet learning rate was chosen once and not tuned.

## Ensemble, decoding and statistics

Each seed’s probabilities were averaged over the image and its horizontal flip. Seeds within an arm were combined with weights proportional to their peak validation $`\kappa`$. A row labelled “3 seeds” is therefore one probability-averaged ensemble of three trained networks, not the mean of three single-model scores. Decoding was the arg-max of the averaged probabilities (raw). Each arm also stores a bias-tuned decoding in which a per-grade bias was added to the log-probabilities, chosen by coordinate search on validation images to maximise macro F1; it is secondary and never used for a headline or for selection.

## Selection of the headline arm

Five arms saved validation probabilities (`probs.npz`): the three ConvNeXt-S 22k arms and the two DINOv2 runs. We excluded the 12-epoch DINOv2 run in advance as a duplicate of the 25-epoch run, leaving four candidates. The script `select_on_val.py` ranks them by validation negative log-likelihood (NLL; fixed in advance), and also tries a greedy ensemble over the four; it refuses to run a second time without an explicit override, and it was run once. The three candidates it produces (A: the validation-selected arm; B: the top single arm; C: the equal-weight ensemble of all four) were each scored once on the official test folder.

# Experimental Setup

All earlier runs used one NVIDIA Tesla T4 GPU on Kaggle with PyTorch (Paszke et al. 2019) and scikit-learn (Pedregosa et al. 2011); the three newer arms also ran in Kaggle notebooks, but the files we read do not record their GPU type. Epoch times were about 52 seconds for the scratch ResNet, 56 seconds for the ResNet-50, 82 seconds for the ResNet-50 with wavelet fusion, 184 seconds for the ConvNeXt-Small ImageNet-1k, 106 seconds for the EfficientNetV2-S and about 110–120 seconds for the DINOv2; epoch times of the three newer arms were not traced. Metrics are accuracy, balanced accuracy, macro F1, and the quadratic weighted $`\kappa`$ (Cohen 1968). Confidence intervals are 95% percentile intervals from 2,000 bootstrap resamples of the test images. Paired comparisons use McNemar’s test (McNemar 1947) on the per-image correctness of two arms: the $`p`$-values against the headline in Table 2 are exact (binomial) tests, and the $`p`$-values of the earlier audit comparisons (wavelet, split, ConvNeXt-S ImageNet-1k seeds) use the chi-square form with continuity correction. We ran about fourteen pairwise tests against the headline and did not correct for multiplicity; none of the null results is a claim of equality. Seeds were 43 and 44 for the scratch arms, 43 to 46 for the ResNet-50 arms, 43 to 45 for the three-seed arms, and 43 alone for the one-seed ConvNeXt arms.

Selection used validation data only. The official test folder was not used for choosing seeds, checkpoints, architecture, ensemble weights, bias or the headline arm.

# Results

<div class="table*">

| Model | Params (M) | Seeds | Acc. (%) | 95% CI | $`\kappa`$ | Bal. acc. | Macro F1 | G1 recall | $`p`$ vs headline |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Scratch ResNet, image split | 5.31 | 2 | 67.27 | 64.9–69.5 | 0.8399 | 0.6720 | 0.6762 | 0.365 | $`<0.001`$ |
| Scratch ResNet, participant split | 5.31 | 2 | 67.75 | 65.4–70.0 | 0.8426 | 0.6830 | 0.6841 | 0.378 | $`<0.001`$ |
| ResNet-50, ImageNet | — | 4 | 69.02 | 66.8–71.1 | 0.8606 | 0.7124 | 0.7206 | 0.503 | $`<0.001`$ |
| ResNet-50 + wavelet | — | 4 | 69.57 | 67.3–71.9 | 0.8686 | 0.7244 | 0.7237 | 0.527 | $`<0.001`$ |
| DINOv2 ViT-B/14, 25 ep | — | 3 | 71.68 | 69.4–74.0 | 0.8754 | 0.7427 | 0.7379 | 0.534 | 0.090 |
| EfficientNetV2-S | — | 3 | 72.16 | 70.0–74.5 | 0.8804 | 0.7388 | 0.7382 | 0.507 | 0.195 |
| ConvNeXt-S, ImageNet-1k | — | 3 | 72.77 | 70.5–74.9 | 0.8837 | 0.7456 | 0.7502 | 0.510 | 0.519 |
| **ConvNeXt-S, ImageNet-22k (headline)** | 49.46 | 3 | **73.25** | **71.1–75.4** | **0.8862** | **0.7467** | **0.7471** | **0.540** | ref. |
| ConvNeXt-S 22k + LLRD 0.85 | 49.46 | 3 | 73.49 | 71.4–75.5 | 0.8846 | 0.7523 | 0.7506 | 0.527 | 0.699 |
| ConvNeXt-S 22k + multi-view | 50.64 | 3 | 73.61 | 71.5–75.7 | 0.8864 | 0.7481 | 0.7464 | 0.490 | 0.637 |



<div class="table*">

| Model | Params (M) | Seeds | Acc. (%) | 95% CI | $`\kappa`$ | Bal. acc. | Macro F1 | G1 recall | $`p`$ vs headline |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50, ImageNet | — | 2 | 68.78 | 66.5–71.0 | 0.8587 | 0.7178 | 0.7192 | 0.524 | $`<0.001`$ |
| ResNet-50 + wavelet | — | 2 | 71.44 | 69.2–73.6 | 0.8735 | 0.7226 | 0.7309 | 0.503 | 0.048 |
| DINOv2 ViT-B/14, 12 ep | — | 3 | 71.50 | 69.3–73.7 | 0.8764 | 0.7419 | 0.7367 | 0.547 | 0.053 |
| ConvNeXt-S, ImageNet-1k | — | 1 | 72.89 | 70.6–75.1 | 0.8822 | 0.7444 | 0.7488 | 0.534 | 0.661 |
| ConvNeXt-S, ImageNet-1k + wavelet | — | 1 | 72.52 | 70.3–74.6 | 0.8788 | 0.7424 | 0.7438 | 0.537 | 0.375 |



## Ablation of the validation protocol

Table 2 lists the arms. The participant-grouped split differs from the image split by 0.48 points in raw accuracy (67.75% against 67.27%, intervals 65.4–70.0% and 64.9–69.5%). With the image split, 85% of validation images have their other knee in training. The official test folder shares no participant with training in either protocol, so the test score is not directly inflated by this overlap, and the measured difference is within the intervals. We do not claim that an image-level split changes accuracy on other data or other models.

## Effect of the wavelet fusion

On the ResNet-50, with four seeds for both arms, wavelet fusion raises raw accuracy from 69.02% to 69.57%. The fused model is right and the control wrong on 89 images, and the reverse on 80 (McNemar $`\chi^2=0.38`$, $`p=0.54`$). After bias tuning the two are equal (71.44% against 71.50%, $`p=1.0`$). On the ConvNeXt-Small ImageNet-1k, with one seed per arm, the fused model scores 72.52% against 72.89% without the branch ($`p=0.66`$ raw, $`p=0.42`$ tuned), and its G1 F1 is 0.471 against 0.469. We therefore found no evidence that the wavelet branch helps on either backbone. An earlier two-seed run of the ResNet-50 with the branch scored 71.44% raw (Table 3), which two further seeds lowered to 69.57%; that early figure was a favourable draw and is not used.

## Selection and the headline arm

| Arm                         | Acc. (%) | $`\kappa`$ |    NLL | Macro F1 | G1 rec. |
|:----------------------------|---------:|-----------:|-------:|---------:|--------:|
| ConvNeXt-S 22k              |    72.51 |     0.8702 | 0.6994 |   0.7499 |  0.6114 |
| ConvNeXt-S 22k + LLRD       |    71.99 |     0.8672 | 0.7074 |   0.7493 |  0.5714 |
| ConvNeXt-S 22k + multi-view |    71.58 |     0.8610 | 0.7121 |   0.7379 |  0.5829 |
| DINOv2 ViT-B/14, 25 ep      |    70.54 |     0.8603 | 0.7510 |   0.7361 |  0.5657 |

Validation-only selection (964 validation images; `select_on_val.py`, run once, metric validation NLL, lower is better). The arm selected is the first row. {#tab:val}

Table 2 shows that the plain ConvNeXt-S 22k arm has the lowest validation NLL, and the greedy ensemble picked only that arm. The per-seed validation $`\kappa`$ (seeds 43, 44, 45) are 0.8699, 0.8623, 0.8646 for it, against 0.8675, 0.8594, 0.8620 for LLRD and 0.8637, 0.8619, 0.8598 for multi-view, so both variants are lower in all three seeds. Scored once on the test folder, the selected arm (A, which coincides with the top single arm B) gives 73.25% (95% CI 71.1–75.4%, quadratic $`\kappa`$ 0.8862, balanced accuracy 0.7467, macro F1 0.7471, G1 recall 0.540). The equal-weight ensemble of all four arms (C) gives 73.13% (71.0–75.2%, $`\kappa`$ 0.8856, macro F1 0.7434, G1 recall 0.520), and is not distinguishable from A (McNemar $`p=0.90`$; 31 against 33 discordant images). The headline is therefore a validation choice and not the largest test number: the multi-view arm, which was not selected, scores 73.61% on the test folder.

## Effect of the backbone, pretraining set and ensembling

The headline scores 4.23 points above the four-seed ResNet-50 (69.02%) and 5.50 points above the participant-split scratch ResNet (67.75%); both differences are significant by the exact McNemar test (each $`p<0.001`$; 155 against 85 and 210 against 119 discordant images, in favour of the headline). The earlier three-seed ConvNeXt-Small with ImageNet-1k weights scores 72.77%, 3.75 points above the ResNet-50 ($`p=0.0001`$; 152 against 90 discordant images). The backbone and the input size changed together, and we did not run the ConvNeXt at 224 px, so this gain cannot be assigned to one of them.

The ImageNet-22k checkpoint is 0.48 points above the ImageNet-1k one (73.25% against 72.77%; $`p=0.52`$, 63 against 55 discordant images). This is not a clean test of the pretraining set, because the two arms also differ in library (`timm` against torchvision) and checkpoint. Averaging seeds did not help the ImageNet-1k ConvNeXt: one seed scored 72.89% and three seeds 72.77% ($`p=0.90`$). The three seeds make nearly the same errors. A different architecture did not help either. The EfficientNetV2-S scored 72.16% ($`p=0.19`$ against the headline; 77 against 95 discordant images), and the DINOv2 arm 71.68% (interval 69.4–74.0%, $`\kappa`$ 0.8754; $`p=0.09`$). Equal-weight ensembles of the earlier ImageNet-1k ConvNeXt with other arms (fixed in advance, not selected on test accuracy) scored 72.95% with the EfficientNetV2-S (interval 70.7–75.1%, $`p=0.82`$ against the ConvNeXt alone), 72.89% with the EfficientNetV2-S and DINOv2 ($`p=0.92`$) and 71.80% with DINOv2 alone ($`p=0.17`$). No combination differs from its strongest member at the 5% level, and the intervals of all pretrained rows overlap. With 1,656 test images the interval half-width is about 2.2 points, so differences below roughly 2 points between these models are not resolved by this test set. Fig. 1 shows the arms with their intervals.

<figure id="fig:arms" data-latex-placement="!t">
<embed src="fig_arms_v4.pdf" />
<figcaption>Raw test accuracy of the ten rows of Table 2 on the official 1,656-image folder, with bootstrap 95% intervals; the headline is in red. The “3 seeds” and “4 seeds” arms are probability-averaged ensembles of three or four networks. Published numbers are not drawn here because their protocols differ (Section 7).</figcaption>
</figure>

## Layer-wise learning-rate decay and the multi-view branch

LLRD scores 73.49% (95% CI 71.4–75.5%, $`\kappa`$ 0.8846) and the multi-view arm 73.61% (71.5–75.7%, $`\kappa`$ 0.8864), against 73.25% for the headline. The paired tests do not separate them from it (LLRD $`p=0.70`$, 32 against 28 discordant images; multi-view $`p=0.64`$, 59 against 53; LLRD against multi-view $`p=0.92`$). Neither is selected on validation, and G1 recall is lower for both (0.527 and 0.490, against 0.540). Bias-tuned decoding, which is secondary, gives 72.95% for the headline, 74.09% for LLRD and 73.19% for multi-view; these are not used because the tuned decoding is chosen on validation data, it moves the test accuracy up for one arm and down for the other two, and it was unstable (Section 9). In summary, within the resolution of this test set, neither modification improved the headline. The multi-view arm costs 1.18 M more parameters and a larger per-step cost than its parent, which we did not measure.

## Per-class behaviour and the structure of the errors

Fig. 2 shows the confusion matrix of the headline. Recall is 0.803 for G0, 0.541 for G1, 0.694 for G2, 0.834 for G3 and 0.863 for G4; G1 is the weakest grade (F1 0.474): of the 296 G1 images, 89 were predicted as G0 and 46 as G2. The headline makes 443 errors on 1,656 images. Of these, 416 (93.9%) are off by one grade, 27 are off by two grades, and none is off by three or four, so 98.4% of predictions (1,629 of 1,656) are within one grade of the reference. By boundary, the one-grade errors are 205 between G0 and G1, 142 between G1 and G2, 56 between G2 and G3 and 13 between G3 and G4. The doubtful grade sits between healthy and minimal disease by definition, and G1 recall stays between 0.365 and 0.547 for every arm of Tables 2 and 3.

<figure id="fig:cm" data-latex-placement="!t">
<embed src="fig_confusion_headline.pdf" />
<figcaption>Confusion matrix of the headline (ConvNeXt-Small, ImageNet-22k, 3-seed ensemble), raw decoding, official 1,656-image test folder. Rows are reference grades and columns predicted grades; cells show counts and row percentages.</figcaption>
</figure>

## Exploratory: the other knee of the same participant

Every test participant contributes a left and a right knee (828 participants, 1,656 images). We looked at how often the two reference grades agree, using the test labels descriptively. This was not used to select or tune anything. The two knees have the same reference grade for 53.1% of participants, and within one grade for 82.1%. Copying the other knee’s reference grade would therefore reach only 53.1% accuracy, which is below the 73.25% of the headline, and our models never see the other knee. The following three numbers were computed with the predictions of the earlier ConvNeXt-Small ImageNet-1k three-seed model (72.77%) and were not recomputed for the headline. Accuracy is higher when the other knee has the same grade (78.1% on 880 images) than when it differs (66.8% on 776 images). Both knees of a participant are wrong for 9.8% of participants, against 7.4% expected if the two errors were independent. We ran no model that uses the other knee, and we draw no conclusion about whether it would help.

## Relation to the earlier from-scratch report

An earlier version of this work reported 65.67% accuracy on 4,008 images and 65.94% on the official split for a four-seed scratch ensemble with label down-weighting. The output files of that run are not part of the repository, so those numbers cannot be checked, and they are not used here. The scratch arms in Table 2 use a different recipe and give 67.3% and 67.8% on the official split.

# Comparison with Published Work

Table 5 lists published accuracies on the 5-class KL task with what we could establish about each. We did not re-run any of these methods. The column “Status” is a statement about our verification, not a ranking: a number is “clean” only if the protocol is documented and nothing indicates selection on the test labels, and we have fully checked none of the published rows.

<div class="table*">

<table>
<thead>
<tr>
<th style="text-align: left;">Source</th>
<th style="text-align: left;">Acc. (%)</th>
<th style="text-align: left;">Model type</th>
<th style="text-align: left;">Status (our verification)</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="4" style="text-align: left;"><em>Reported on the official or the standard split; protocol documented or unclear</em></td>
</tr>
<tr>
<td style="text-align: left;">Momenpour and Abu Mallouh 2025 <span class="citation" data-cites="Momenpour2025">(Momenpour and Mallouh 2025)</span></td>
<td style="text-align: left;">66.36</td>
<td style="text-align: left;">single EfficientNetB5</td>
<td style="text-align: left;">Original labels; read from a search snippet only</td>
</tr>
<tr>
<td style="text-align: left;">Chen et al. 2019 <span class="citation" data-cites="Chen2019">(Chen et al. 2019)</span></td>
<td style="text-align: left;">69.7</td>
<td style="text-align: left;">single VGG-19</td>
<td style="text-align: left;">Abstract read; OAI baseline images; full protocol not checked</td>
</tr>
<tr>
<td style="text-align: left;">KneeXNeT<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math> (arXiv:2412.07526)</td>
<td style="text-align: left;">70 / 72</td>
<td style="text-align: left;">single DenseNet-161 / ensemble</td>
<td style="text-align: left;">7:1:2 split; test and selection protocol unclear</td>
</tr>
<tr>
<td style="text-align: left;">Yong et al. 2022 <span class="citation" data-cites="Yong2022">(Yong et al. 2022)</span></td>
<td style="text-align: left;">70.2</td>
<td style="text-align: left;">single DenseNet-161</td>
<td style="text-align: left;">Number as reported by <span class="citation" data-cites="Pi2023 Jeong2025">(Pi et al. 2023; Jeong and Lee 2025)</span>; original not re-read</td>
</tr>
<tr>
<td style="text-align: left;">Sekhri et al.<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math> (arXiv:2307.04442)</td>
<td style="text-align: left;">70.17</td>
<td style="text-align: left;">single Swin transformer</td>
<td style="text-align: left;">Protocol unclear</td>
</tr>
<tr>
<td style="text-align: left;">VL-OrdinalFormer<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math> (arXiv:2601.00879)</td>
<td style="text-align: left;">70.29</td>
<td style="text-align: left;">vision–language model</td>
<td style="text-align: left;">Protocol unclear; its own table lists 69.80</td>
</tr>
<tr>
<td style="text-align: left;">Jain et al. 2024 <span class="citation" data-cites="Jain2024">(Jain et al. 2024)</span></td>
<td style="text-align: left;">71.74</td>
<td style="text-align: left;">single OsteoHRNet</td>
<td style="text-align: left;">Split not checked</td>
</tr>
<tr>
<td style="text-align: left;">Jeong and Lee 2025 <span class="citation" data-cites="Jeong2025">(Jeong and Lee 2025)</span></td>
<td style="text-align: left;">71.86</td>
<td style="text-align: left;">single CLIP ViT-B/16</td>
<td style="text-align: left;">Split not checked</td>
</tr>
<tr>
<td style="text-align: left;"><strong>This work, validation-selected headline</strong></td>
<td style="text-align: left;"><strong>73.25</strong></td>
<td style="text-align: left;">ConvNeXt-S 22k, 3-seed ensemble</td>
<td style="text-align: left;">Official test; validation-only selection; one evaluation</td>
</tr>
<tr>
<td style="text-align: left;">This work, ImageNet-1k ConvNeXt-S</td>
<td style="text-align: left;">72.77</td>
<td style="text-align: left;">ConvNeXt-S, 3-seed ensemble</td>
<td style="text-align: left;">Official test; validation-only selection</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;"><em>Not comparable to an official-test number</em></td>
</tr>
<tr>
<td style="text-align: left;">Pi et al. 2023 <span class="citation" data-cites="Pi2023">(Pi et al. 2023)</span></td>
<td style="text-align: left;">76.93</td>
<td style="text-align: left;">six-model ensemble</td>
<td style="text-align: left;">Public code scores model combinations on the test labels (Section 2); final selection script not read; not used as a target</td>
</tr>
<tr>
<td style="text-align: left;">Ben Ammar et al. 2026 <span class="citation" data-cites="BenAmmar2026">(Ben Ammar et al. 2026)</span></td>
<td style="text-align: left;">76.3</td>
<td style="text-align: left;">two-stream network</td>
<td style="text-align: left;">Own five-fold patient-isolated cross-validation</td>
</tr>
<tr>
<td style="text-align: left;">Li et al. 2026 <span class="citation" data-cites="AGENet2026">(Li et al. 2026)</span></td>
<td style="text-align: left;">78.39</td>
<td style="text-align: left;">ConvNeXt-Base with Fourier module</td>
<td style="text-align: left;">Own patient-wise split of OAI; its own ConvNeXt-Base baseline is 71.32</td>
</tr>
<tr>
<td style="text-align: left;">Momenpour and Abu Mallouh 2025 <span class="citation" data-cites="Momenpour2025">(Momenpour and Mallouh 2025)</span></td>
<td style="text-align: left;">82.07</td>
<td style="text-align: left;">EfficientNetB5</td>
<td style="text-align: left;">Relabelled and outlier-filtered data, scored against relabelled test labels</td>
</tr>
<tr>
<td style="text-align: left;">Tiulpin et al. 2018 <span class="citation" data-cites="Tiulpin2018">(Tiulpin et al. 2018)</span></td>
<td style="text-align: left;">66.71</td>
<td style="text-align: left;">Siamese CNN</td>
<td style="text-align: left;">Trained on OAI, tested on an external cohort (MOST); <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>κ</mi><annotation encoding="application/x-tex">\kappa</annotation></semantics></math> 0.83</td>
</tr>
</tbody>
</table>



Three points follow. First, the traceable numbers in the first group lie between 66.4% and 72%, that is 1.3 to 6.9 points below our headline (73.25%). A gap below about 2.2 points is inside the sampling interval of our own test score, the published rows are partly single networks while ours is a three-network ensemble, and their protocols are largely unverified. We therefore read our model as on par with the upper end of that range (69.7–72%) and rank it above no published method. Second, the only higher number on the official task that we examined, 76.93% (Pi et al. 2023), comes from an ensemble assembled by a script that scores combinations against the test labels, with folds drawn from grade labels only. We do not claim to match or exceed it, and we do not claim it is wrong: we read the combination-scoring script but not the one that makes the final selection, and the paper itself does not name the split that scored the search. Third, other high numbers use their own splits, cross-validation or relabelled test sets (Momenpour and Mallouh 2025; Li et al. 2026; Ben Ammar et al. 2026), and none is comparable to an official-test number. We also left out several figures that we could not verify or that use other images or data (for example 78.80% for a SAM-Swin model that we could not verify, 83.1% for a ConvNeXt-Tiny on relabelled data, and 91.03% for an Inception-ResNet-V2 on enhanced images whose original-image score is 72.03%). The only from-scratch published baseline (afzall003 2026) reports balanced accuracy 0.644 and $`\kappa`$ 0.753, against 0.683 and 0.843 for our scratch participant arm; these are not on identical splits and are indicative only.

# Discussion

This is an audit, and its findings are modest. First, on the official test folder the choice between an image-level and a participant-grouped validation split changed the score by 0.48 points, within the interval width. The check is small (a from-scratch ResNet, two seeds) and it varies only the split used for model selection. It does not show that evaluation on an image-level test split would be harmless, and the 10–20 point overestimate suggested in the literature (Alkhatatbeh et al. 2026) neither follows from nor is contradicted by our data. Second, the wavelet fusion, which looked like a gain after two seeds, gave no measurable gain once the controls had the same number of seeds, on two backbones; we report it as a null result with the limits in Section 9. Third, the pretrained 3-seed rows of Table 2 sit within about 1.9 points of each other (71.7–73.6%) and none of the variants we added (22k weights, LLRD, multi-view, ensembles) is distinguishable from the validation-selected headline. We read this as the test set being unable to resolve differences of this size, not as proof that the arms are equal. Fourth, 94% of the headline errors are one grade from the reference, and they concentrate at the G0–G1 and G1–G2 boundaries; this is consistent with label noise or shared features rather than model variance, although we did not test either explanation. The scratch ResNet with 5.31 M parameters is 5.5 points below the headline (49.46 M parameters); we have no evidence that a smaller model can close that gap, and we make no claim about model size or compute cost. The practical point for readers is that comparisons on this benchmark need the model type (single or ensemble), the selection data and the split stated, because published numbers differ in all three.

# Limitations and Future Work

The study has several limits. (i) It uses one dataset and no external validation, and the test interval of $`\pm2.2`$ points cannot resolve differences smaller than about 2 points between models. (ii) The split check uses a from-scratch ResNet with two seeds, not the stronger backbones, and the Kaggle copy of the dataset has no participant column: participant identifiers are the seven-digit prefixes of the image file names, which we assume identify one person. (iii) Each run writes its test scores when it ends, so the order of the arms we tried (ImageNet-1k, then 22k, then LLRD and multi-view) was not blind to earlier test scores. Only the final choice among the four candidates used validation data alone, and only arms with saved validation probabilities could enter that choice. (iv) Headline rows that say “3 seeds” are one probability-averaged ensemble; per-seed test accuracies were not saved for the ConvNeXt-S ImageNet-1k, EfficientNetV2-S and ResNet-50 runs, so we cannot report a seed-to-seed spread for them. (v) The EfficientNetV2-S learning rate was not tuned, and a 25-epoch DINOv2 run (71.68%) did not differ from the 12-epoch run (71.50%, $`p=0.84`$). (vi) The ConvNeXt arms with and without wavelet fusion have one seed each, a weaker comparison than the four-seed ResNet-50 one; we tested one fusion design, so the result does not rule out other frequency-domain methods. (vii) Backbone and input size changed together, the 448 px input is an upsampling of $`224\times224`$ images, and the 22k and 1k ConvNeXt arms also differ in library and checkpoint. (viii) The comparison with published work is not protocol-controlled: most rows rest on abstracts, secondary reports or preprints that we did not verify, and we did not read the script that makes the final selection in the repository of (Pi et al. 2023). (ix) The statements we cite from (Alkhatatbeh et al. 2026) come from search-result summaries of that paper, not its full text. (x) Bias tuning on 964 validation images was unstable and is secondary. (xi) Probability calibration was not assessed. (xii) Parameter counts are traced only for the scratch ResNet, the 22k ConvNeXt-S and its two variants; the other counts are not reported, and we have no evidence about the trade-off between model size and accuracy beyond the scratch ResNet. (xiii) Two forms of McNemar’s test are used (exact for the later comparisons, chi-square with continuity correction for the earlier audit ones), and about fourteen tests were not corrected for multiplicity. (xiv) The three numbers that use a model’s errors in the other-knee analysis come from the earlier ImageNet-1k ConvNeXt, not the headline. This is a research study and not a medical device.

Future work includes a controlled image-versus-participant comparison for the stronger backbones with several seeds, a ConvNeXt at 224 px to separate backbone from input size, a model that uses the contralateral knee, and evaluation on other KL-labelled data.

# Conclusion

Under a documented protocol with selection on participant-grouped validation data only, a ConvNeXt-Small ensemble pretrained on ImageNet-22k reaches 73.25% accuracy on the official 1,656-image test folder (95% interval 71.1–75.4%, quadratic $`\kappa`$ 0.886), selected among four candidate arms by validation negative log-likelihood and scored once. The other pretrained backbones (71.7–72.8%), LLRD (73.49%) and a multi-view variant (73.61%) are not distinguishable from it. These figures are on par with the published results we could trace, they are three-network ensembles, and the test set cannot resolve differences below about 2 points. The official test folder is participant-disjoint from training, a participant-grouped validation split changed the score by 0.48 points (two seeds, small network), and a gated Haar-wavelet fusion gave no gain. The highest published number we examined, 76.93%, comes from code that scores model combinations on the test labels, so we do not treat it as a target. The doubtful grade G1 remains the weak point for every model, and 94% of the headline errors are one grade from the reference.

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-Afzall003" class="csl-entry">

afzall003. 2026. *Knee-Oa-Classification: Knee Osteoarthritis Grading on the Kellgren–Lawrence Scale from X-rays*. GitHub repository, <https://github.com/afzall003/knee-oa-classification>.



<div id="ref-Alkhatatbeh2026" class="csl-entry">

Alkhatatbeh et al. 2026. *\[Title Not Verified\] Patient-Wise Evaluation of Knee Osteoarthritis Grading*. Annals of the New York Academy of Sciences, doi:10.1111/nyas.70254.



<div id="ref-Antony2016" class="csl-entry">

Antony, Joseph, Kevin McGuinness, Noel E. O’Connor, and Kieran Moran. 2016. “Quantifying Radiographic Knee Osteoarthritis Severity Using Deep Convolutional Neural Networks.” *Proc. 23rd Int. Conf. Pattern Recognit. (ICPR)*, 1195–200.



<div id="ref-BenAmmar2026" class="csl-entry">

Ben Ammar, Lassaad, Altahir Saad, and Ahod Alghuried. 2026. “Dual-Stream Wavelet Network for Early Knee Osteoarthritis Grading in IoT-Enabled Smart Clinics.” *Future Internet* 18 (6): 304. <https://doi.org/10.3390/fi18060304>.



<div id="ref-Chen2018Data" class="csl-entry">

Chen, Pingjun. 2018. *Knee Osteoarthritis Severity Grading Dataset*. Mendeley Data, v1.



<div id="ref-Chen2019" class="csl-entry">

Chen, Pingjun, Linlin Gao, Xiaoshuang Shi, Kyle Allen, and Lin Yang. 2019. “Fully Automatic Knee Osteoarthritis Severity Grading Using Deep Neural Networks with a Novel Ordinal Loss.” *Comput. Med. Imaging Graph.* 75: 84–92.



<div id="ref-Cohen1968" class="csl-entry">

Cohen, Jacob. 1968. “Weighted Kappa: Nominal Scale Agreement Provision for Scaled Disagreement or Partial Credit.” *Psychol. Bull.* 70 (4): 213–20.



<div id="ref-Deng2009" class="csl-entry">

Deng, Jia, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. 2009. “ImageNet: A Large-Scale Hierarchical Image Database.” *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 248–55. <https://doi.org/10.1109/CVPR.2009.5206848>.



<div id="ref-GBD2023" class="csl-entry">

GBD 2021 Osteoarthritis Collaborators. 2023. “Global, Regional, and National Burden of Osteoarthritis, 1990–2020 and Projections to 2050: A Systematic Analysis for the Global Burden of Disease Study 2021.” *Lancet Rheumatol.* 5 (9): e508–22.



<div id="ref-Gidaris2018" class="csl-entry">

Gidaris, Spyros, Praveer Singh, and Nikos Komodakis. 2018. “Unsupervised Representation Learning by Predicting Image Rotations.” *Proc. Int. Conf. Learn. Represent. (ICLR)*.



<div id="ref-Gossec2008" class="csl-entry">

Gossec, L., J. M. Jordan, S. A. Mazzuca, et al. 2008. “Comparative Evaluation of Three Semi-Quantitative Radiographic Grading Techniques for Knee Osteoarthritis in Terms of Validity and Reproducibility in 1759 X-rays: Report of the OARSI-OMERACT Task Force.” *Osteoarthritis Cartilage* 16 (7): 742–48.



<div id="ref-He2016" class="csl-entry">

He, Kaiming, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. “Deep Residual Learning for Image Recognition.” *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 770–78.



<div id="ref-Ioffe2015" class="csl-entry">

Ioffe, Sergey, and Christian Szegedy. 2015. “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.” *Proc. Int. Conf. Mach. Learn. (ICML)*, 448–56.



<div id="ref-Jain2024" class="csl-entry">

Jain, Rohit Kumar, Prasen Kumar Sharma, Sibaji Gaj, Arijit Sur, and Palash Ghosh. 2024. “Knee Osteoarthritis Severity Prediction Using an Attentive Multi-Scale Deep Convolutional Neural Network.” *Multimedia Tools Appl.* 83 (3): 6925–42.



<div id="ref-Jeong2025" class="csl-entry">

Jeong, Yejin, and Donghun Lee. 2025. *CLIP-KOA: Enhancing Knee Osteoarthritis Diagnosis with Multi-Modal Learning and Symmetry-Aware Loss Functions*. arXiv:2504.19443.



<div id="ref-Kellgren1957" class="csl-entry">

Kellgren, J. H., and J. S. Lawrence. 1957. “Radiological Assessment of Osteo-Arthrosis.” *Ann. Rheum. Dis.* 16 (4): 494–502.



<div id="ref-Kohn2016" class="csl-entry">

Kohn, Mark D., Adam A. Sassoon, and Navin D. Fernando. 2016. “Classifications in Brief: Kellgren–Lawrence Classification of Osteoarthritis.” *Clin. Orthop. Relat. Res.* 474 (8): 1886–93.



<div id="ref-AGENet2026" class="csl-entry">

Li, Xiaoyang, Runni Zhou, Xinghao Yan, et al. 2026. *AGE-Net: Spectral–Spatial Fusion and Anatomical Graph Reasoning with Evidential Ordinal Regression for Knee Osteoarthritis Grading*. arXiv:2601.17336. <https://arxiv.org/abs/2601.17336>.



<div id="ref-Lin2017" class="csl-entry">

Lin, Tsung-Yi, Priya Goyal, Ross Girshick, Kaiming He, and Piotr Dollár. 2017. “Focal Loss for Dense Object Detection.” *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2999–3007.



<div id="ref-Liu2022" class="csl-entry">

Liu, Zhuang, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, and Saining Xie. 2022. “A ConvNet for the 2020s.” *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 11966–76. <https://doi.org/10.1109/CVPR52688.2022.01167>.



<div id="ref-Loshchilov2019" class="csl-entry">

Loshchilov, Ilya, and Frank Hutter. 2019. “Decoupled Weight Decay Regularization.” *Proc. Int. Conf. Learn. Represent. (ICLR)*.



<div id="ref-McNemar1947" class="csl-entry">

McNemar, Quinn. 1947. “Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages.” *Psychometrika* 12 (2): 153–57. <https://doi.org/10.1007/BF02295996>.



<div id="ref-Momenpour2025" class="csl-entry">

Momenpour, Thomures, and Arafat Abu Mallouh. 2025. “Optimizing CNN-Based Diagnosis of Knee Osteoarthritis: Enhancing Model Accuracy with CleanLab Relabeling.” *Diagnostics* 15 (11): 1332.



<div id="ref-Oquab2024" class="csl-entry">

Oquab, Maxime, Timoth’ee Darcet, Th’eo Moutakanni, et al. 2024. “DINOv2: Learning Robust Visual Features Without Supervision.” *Transactions on Machine Learning Research*.



<div id="ref-Paszke2019" class="csl-entry">

Paszke, Adam, Sam Gross, Francisco Massa, et al. 2019. “PyTorch: An Imperative Style, High-Performance Deep Learning Library.” *Advances in Neural Information Processing Systems (NeurIPS)* 32.



<div id="ref-Pedregosa2011" class="csl-entry">

Pedregosa, Fabian, Gaël Varoquaux, Alexandre Gramfort, et al. 2011. “Scikit-Learn: Machine Learning in Python.” *J. Mach. Learn. Res.* 12: 2825–30.



<div id="ref-Pi2023" class="csl-entry">

Pi, Sun-Woo, Byoung-Dai Lee, Mu Sook Lee, and Hae Jeong Lee. 2023. “Ensemble Deep-Learning Networks for Automated Osteoarthritis Grading in Knee X-ray Images.” *Sci. Rep.* 13: 22887.



<div id="ref-Polyak1992" class="csl-entry">

Polyak, B. T., and A. B. Juditsky. 1992. “Acceleration of Stochastic Approximation by Averaging.” *SIAM J. Control Optim.* 30 (4): 838–55.



<div id="ref-Tan2021" class="csl-entry">

Tan, Mingxing, and Quoc V. Le. 2021. “EfficientNetV2: Smaller Models and Faster Training.” *Proc. Int. Conf. Machine Learning (ICML)*, PMLR, vol. 139: 10096–106.



<div id="ref-Tiulpin2018" class="csl-entry">

Tiulpin, Aleksei, Jérôme Thevenot, Esa Rahtu, Petri Lehenkari, and Simo Saarakkala. 2018. “Automatic Knee Osteoarthritis Diagnosis from Plain Radiographs: A Deep Learning-Based Approach.” *Sci. Rep.* 8: 1727.



<div id="ref-Yong2022" class="csl-entry">

Yong, Ching Wai, Kareen Teo, Belinda Pingguan Murphy, et al. 2022. “Knee Osteoarthritis Severity Classification with Ordinal Regression Module.” *Multimedia Tools Appl.* 81 (29): 41497–509.





[^1]: <https://github.com/sunwxxpi/Knee-KL-Grade-Classification>, files `OAI-KL/ensemble_combinations.py`, `main.py`, `main_optuna.py`, `make_csv.py`.
