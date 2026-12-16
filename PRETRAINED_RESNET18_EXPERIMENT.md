# Exploratory pretrained ResNet-18 experiment

## Course eligibility

The original Phase 3 instruction supplied by the instructor says to use **only the provided dataset folder**. ImageNet-pretrained weights were learned from external images, so this experiment is **not a proposed submission model unless the instructor explicitly permits pretrained weights**. The presentation and selected from-scratch model remain unchanged. No supplied test clips were used in this experiment, and no test metric is claimed for ResNet-18.

## Design and protocol

- Inputs: the same three modalities as the selected model: ego video, exo video, and visual attention (gaze point, validity, and gaze-centered crop).
- At most eight synchronized frames per training clip, using the deterministic midpoint of each temporal bin. The compact 128-pixel JPEG cache was derived from the previously verified local mirror of `MyDrive/AppliedMLFinalProject/4256_dataset_split/train`. It contains 208 clips, 1,231 sampled time points, and no test files.
- A shared torchvision ResNet-18 initialized with `ResNet18_Weights.IMAGENET1K_V1` extracts a 512-dimensional feature from each ego frame, exo frame, and gaze crop. The backbone is frozen. A newly initialized 210,184-parameter fusion layer, 64-unit plain RNN, and eight-class head are trained on the supplied training clips.
- RGB images are scaled to `[0,1]` and normalized with the ImageNet mean and standard deviation specified by torchvision. The head uses weighted cross-entropy, AdamW (initial LR 0.001, weight decay 0.0001), cosine LR decay, dropout, gradient clipping, and validation-macro-F1 early stopping with patience eight.
- One random stratified validation split and three participant-identifier-separated holdouts were used. These use the same clip partitions as the corresponding from-scratch diagnostics. The pretrained pipeline uses fixed extracted features and no online image augmentation, so the comparison changes preprocessing and training as well as CNN weights. It does **not** isolate the causal effect of pretraining.

## Validation results

| Split | Fit / validation clips | From-scratch val accuracy | From-scratch val macro F1 | Pretrained val accuracy | Pretrained val macro F1 | Pretrained best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random stratified | 168 / 40 | 50.0% | 0.503 | 42.5% | 0.293 | 6 |
| Group A: aanya, chenghao, yeongbin | 169 / 39 | 35.9% | 0.292 | 51.3% | 0.452 | 15 |
| Group B: yuma, shuang | 166 / 42 | 33.3% | 0.272 | 45.2% | 0.448 | 21 |
| Group C: zhiqing, chenghao, nikolaos | 168 / 40 | 37.5% | 0.342 | 32.5% | 0.364 | 18 |

Across the three group holdouts, the descriptive mean macro F1 was **0.422 for pretrained ResNet-18** and **0.302 for the from-scratch CNN**. These are small, overlapping diagnostic holdouts, not independent cross-validation folds or test results. The random split went the opposite direction. Group C had lower pretrained accuracy but slightly higher macro F1, reflecting differences across classes.

At their selected epochs, the pretrained head's training macro F1 was 0.188 (random), 0.661 (A), 0.938 (B), and 0.804 (C). By the stopping epoch the group B and C training F1 values were 0.989 and 0.980, while their validation F1 values had fallen to 0.336 and 0.225. Thus the head can overfit strongly even with a frozen backbone. More epochs alone are not supported.

## Interpretation and next step

Pretrained visual features are promising for participant-separated generalization in two of three holdouts, but the mixed random-split result, small validation sets, and altered training pipeline prevent a firm ranking. The external ImageNet weights also conflict with a literal reading of the dataset-only instruction. Keep the from-scratch CNN + RNN as the course-compliant submission model unless the instructor permits pretrained weights. If permitted, the next controlled comparison would use a common deterministic preprocessing pipeline for both feature extractors, select by participant-separated validation, and reserve the supplied test split for one final evaluation after selection.

Artifacts: `train_pretrained_resnet18.py`, `prepare_resnet_cache.py`, `results_pretrained_resnet18/{random,group_a,group_b,group_c}/`, and `resnet_validation_matrices/`. Each checkpoint contains the trained head and identifies the required torchvision ImageNet weight enum; it does not embed the frozen backbone weights. The experiment ran on a Colab L4. [Torchvision ResNet-18 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18) specifies the weights and normalization; the [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial) describes freezing a pretrained encoder.
