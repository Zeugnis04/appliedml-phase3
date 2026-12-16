# Three-modality comparison using the supplied Phase 3 training data

## What a participant holdout means

We identify the participant ID embedded in each supplied clip name. For a holdout, **all clips with selected IDs go into validation** and none of those IDs appears in the fitting partition. For example, group A validates on the 39 clips associated with `aanya`, `chenghao`, and `yeongbin`, and fits on the remaining 169 training clips. Groups B and C use different held-out IDs. These are diagnostic holdouts, not independent folds: group A and C both contain `chenghao`. Participant-ID separation does not prove physical-person separation if aliases exist. The supplied 89 test clips are not involved in this comparison.

## Why four combinations rather than ten?

The README lists five modalities: ego video, exo video, mocap, visual attention, and Phase 2 text. It asks for **any three**. The text workbook includes an explicit `Action class` target column, and its human-authored fields often describe the action itself. Using the target column would be direct label leakage; including human action descriptions would answer a different, text-assisted task. We therefore compare the **four choose-three combinations among the four sensor modalities**. A text-inclusive model would need a documented rule specifying which annotation fields are valid inputs at prediction time, with the label, clip names, and remarks excluded.

## Common comparison protocol

All sixteen runs use only the supplied training split from the previously verified local mirror of `MyDrive/AppliedMLFinalProject/4256_dataset_split`. A compact cache contains the midpoint of up to eight temporal bins per clip: 208 clips and 1,231 sampled time points. It includes 128-pixel ego, exo, and gaze-centered crop images, normalized gaze point and validity, and a 14-number motion-capture summary per sampled frame. No test files are in the cache. The cache builder is `prepare_resnet_cache.py`; despite its name, this comparison uses **randomly initialized, from-scratch CNN weights**.

Each run uses a shared four-block, eight-convolution CNN on its selected images, a 128-unit fusion layer, a one-layer 64-unit plain RNN, class-weighted cross-entropy, AdamW starting at LR 0.001, cosine LR decay, dropout, and up to 40 epochs with patience-eight early stopping on validation macro F1. Seed 42, fit/validation indices, frame selection, and brightness/contrast augmentation are common to all combinations. No horizontal flip is used because it would require coordinated flipping of gaze and mocap coordinates.

For **exo + attention + mocap**, attention contributes gaze coordinates and validity only. The gaze-centered crop is derived from the ego image, so including it would silently add ego visual content as a fourth input. When ego is selected, attention includes that crop. Thus the attention representation and number of CNN image streams differ across combinations; this is a modality comparison, not an equal-parameter ablation.

## Results: selected validation checkpoints

All entries are **validation macro F1**, never test F1. The three grouped columns use 39, 42, and 40 clips respectively; the random split has 40 clips.

| Three modalities | Random split | Group A | Group B | Group C | Descriptive mean of groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ego + exo + attention | 0.433 | 0.213 | 0.234 | 0.278 | 0.242 |
| Ego + exo + mocap | 0.452 | 0.328 | 0.203 | 0.362 | 0.297 |
| Ego + attention + mocap | 0.459 | 0.269 | **0.482** | 0.189 | 0.313 |
| Exo + attention + mocap | **0.731** | **0.525** | 0.212 | 0.294 | **0.344** |

The high 0.731 random-split F1 for exo + attention + mocap does **not** persist across participant holdouts. Each combination leads on a different group or has a different failure group. Group means are descriptive only: there is one seed, small class counts, overlapping group definitions, and per-split best-epoch selection. The scores do not establish a reliable winner or justify using the test set to choose one.

The summary heatmap is `modality_validation_f1.png`.

The original submission checkpoint used online temporal frame sampling and different image preprocessing. Its 0.503 random-validation F1 and 0.260 test F1 belong to that original run. The common-cache ego + exo + attention rerun scores 0.433 on random validation, illustrating that the new scores must be compared **within this suite**, not substituted into the original results table.

## Saved validation confusion matrices

`results_modality_combinations/<combination>/<split>/validation_confusion_matrix.png` contains the matrix for each of the sixteen selected checkpoints. `validation_metrics.json`, `history.csv`, and `best_model.pt` sit beside it. Rows are true action classes and columns are predictions. Each matrix sum was checked against its validation clip count. The complete artifact bundle is `results_modality_combinations.tar.gz`.

The matrices make the random-versus-held-out gap concrete for exo + attention + mocap: on random validation it classified 31/40 clips correctly, including 5/6 install-caster and 7/7 remove-cross-brace clips. On group B it classified 12/42 correctly, with 0/6 install-caster and 0/5 install-platform-plank clips correct. These small class counts support error inspection, not a stable per-class ranking.

No new test evaluation was performed. The presentation's held-out test result remains the original model's 33.7% accuracy and 0.260 macro F1.
