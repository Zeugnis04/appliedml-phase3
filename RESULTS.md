# Phase 3 initial experiment results

For the later participant-separated validation runs and the analysis of whether more epochs would help, see `GENERALIZATION_DIAGNOSTIC.md`.

## Protocol

The model uses only the supplied Phase 3 dataset and three modalities: egocentric video, exocentric video, and visual attention. It is a shared CNN plus one-layer vanilla RNN trained from random initialization, with 356,728 trainable parameters. No pretrained weights, Phase 2 text annotations, or external data were used.

The supplied 208 training clips were split by class into 168 clips for fitting and 40 for validation. The supplied 89 test clips were reserved for one evaluation after selecting the checkpoint with the highest validation macro F1. Training ran for 40 epochs on a Colab T4 GPU, reading the dataset from mounted Google Drive and caching resized frames in RAM after the first read. The chosen checkpoint was epoch 32.

## Results

| Split / method | Clips | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Validation, selected CNN + RNN | 40 | 50.0% | 0.503 |
| Test, selected CNN + RNN | 89 | 33.7% (30/89) | 0.260 |
| Test, uniform random expectation | 89 | 12.5% | — |

The largest test class is `install_cross_braces` with 18 of 89 clips, so a classifier that always predicted that class would reach 20.2% test accuracy. This is a descriptive reference, not a separately trained baseline. The model's test macro precision is 0.263 and macro recall is 0.301.

## Error analysis

- `install_caster_wheel` has the strongest recall: 14 of 17 test clips (82.4%).
- `remove_caster_wheels` is often mistaken for `install_caster_wheel`: 7 of 11 clips.
- `install_cross_braces` is often mistaken for `erect_scaffold_frames`: 7 of 18 clips.
- No `remove_platform_planks` clip was correctly classified (0 of 6). Three were predicted as `install_platform_planks`, three as `remove_cross_braces`.
- Validation and test differ substantially. The small sample, visually similar reverse actions, and temporal sampling at 1 FPS likely make generalization difficult. These are hypotheses from the observed errors, not established causes.

The saved artifacts are `results/best_model.pt`, `results/history.csv`, `results/test_metrics.json`, `results/test_predictions.csv`, and `results/test_confusion_matrix.png`. The original checkpoint was chosen by validation macro F1 before this test evaluation. Later exploratory variants were motivated partly by the observed test errors, though their checkpoints were selected and compared only on training/validation data and were not tested. This sequence should be disclosed when interpreting the original test score as an estimate for the broader model-design process.

## Eight versus sixteen frames

We ran the same CNN + plain RNN, stratified split, seed, image size, optimizer, and early-stopping rule with `PHASE3_MAX_FRAMES=16`. The only intended model-input change was the temporal sample count. We used the verified local Colab copy of the supplied dataset because reading thousands of individual files directly from mounted Drive stalled the first epoch. The local copy matched the Drive source on 6,369 files and 1,977,117,436 bytes; the README and four sampled training/test ego/exo images also matched by SHA-256 hash. Outputs were written to the separate Drive folder `phase3_cnn_rnn_16`.

| Frame limit | Best epoch | Validation accuracy | Validation macro F1 | Stop epoch |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 32 | 50.0% | 0.503 | 40 |
| 16 | 8 | 32.5% | 0.336 | 16 |

The 16-frame run did not improve validation performance in this single-seed comparison. It stopped after eight epochs without a new macro-F1 best. Its training history and selected checkpoint are in `results_16/`. We did not evaluate this weaker validation candidate on the test set. The small 40-clip validation set means these numbers have substantial uncertainty; the result does not prove that eight frames are universally optimal.

## Deeper CNN with eight frames

We kept the eight-frame input, plain RNN, and all training settings while increasing each CNN block from two to three convolutions (8 to 12 convolutions total). Parameter count increased from 356,728 to 553,048. The selected checkpoint was epoch 28, with 42.5% validation accuracy and 0.430 validation macro F1. Early stopping ended training at epoch 36. This is below the original eight-frame model's 50.0% accuracy and 0.503 macro F1, so more CNN depth was not justified by this comparison. The test set was not used. Artifacts are in `results_deeper_8/`.

## Separate ego and exo CNN streams with eight frames

We also tested a view-specific architecture. An ego CNN processes both the full ego frame and the gaze crop, while a separate exo CNN processes the exo frame. Their 128-dimensional features and the gaze coordinates/validity are fused before the same 64-unit plain RNN. Each CNN retains the original two convolutions per block. The model has 650,728 trainable parameters. The frame count, stratified split, seed, optimizer, and checkpoint rule were kept the same.

| Eight-frame architecture | Parameters | Best epoch | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Shared CNN + RNN | 356,728 | 32 | 50.0% | 0.503 |
| Deeper shared CNN + RNN | 553,048 | 28 | 42.5% | 0.430 |
| Separate ego/exo CNNs + RNN | 650,728 | 12 | 47.5% | 0.415 |
| Shared CNN + RNN, mocap instead of attention | 341,752 | 6 | 37.5% | 0.263 |
| Shared CNN + RNN, attention and mocap (four modalities) | 358,520 | 18 | 47.5% | 0.499 |

The two-stream run stopped at epoch 20 and did not improve the selected validation metric. Its history and checkpoint are in `results_two_stream_8/`. None of the weaker candidates in this table was evaluated on the test split. These comparisons use one seed and a 40-clip validation subset, so they are exploratory. Increasing depth further or switching to an A100 is not supported by the observed validation scores; an A100 would mainly affect runtime, not the measured generalization.

## Validation confusion matrices

The selected checkpoint for each design stores its validation confusion matrix. We exported those matrices without rerunning inference or accessing the test split:

| Design | Validation confusion matrix |
| --- | --- |
| Shared CNN, 8 frames | `validation_matrices/shared_cnn_8_confusion_matrix.png` |
| Shared CNN, 16 frames | `validation_matrices/shared_cnn_16_confusion_matrix.png` |
| Deeper CNN, 8 frames | `validation_matrices/deeper_cnn_8_confusion_matrix.png` |
| Separate CNN streams, 8 frames | `validation_matrices/two_stream_8_confusion_matrix.png` |
| Ego + exo + mocap, 8 frames | `validation_matrices/ego_exo_mocap_8_confusion_matrix.png` |
| Ego + exo + attention + mocap, 8 frames | `validation_matrices/four_modal_8_confusion_matrix.png` |

There are only 40 validation clips; class counts range from two (`remove_platform_planks`) to seven. The shared eight-frame model classifies four of seven `install_cross_braces` clips correctly, whereas the 16-frame run classifies none. The two-stream model classifies five of six `erect_scaffold_frames` clips but neither `remove_platform_planks` clip. These patterns motivate a modality change, but individual per-class differences are too noisy to claim a reliable improvement.

## Ego + exo + mocap candidate

The dataset instructions specify **three** of five modalities. This candidate replaces attention with mocap and keeps the eight-frame setting, shared CNN, and plain RNN. Its input uses egocentric and exocentric images plus a 14-number summary of the mocap point cloud at each sampled frame: centroid displacement from the clip start, coordinate spread and extent, stepwise centroid displacement, marker count, and the fraction of observed rather than interpolated markers. This representation does not assume persistent marker IDs. The training script is `train_ego_exo_mocap.py`.

The ego + exo + mocap candidate has 341,752 trainable parameters. It used the same 168/40 training/validation split, eight temporal samples, shared eight-convolution CNN, plain RNN, optimizer, seed, and macro-F1 checkpoint rule. Horizontal flipping was omitted for this candidate to keep image and mocap coordinates aligned. Training on a Colab L4 stopped at epoch 14. The best checkpoint was epoch 6: **37.5% validation accuracy and 0.263 macro F1**, below the original ego + exo + attention model's 50.0% and 0.503. The candidate was not evaluated on the test set.

Its selected validation confusion matrix is `validation_matrices/ego_exo_mocap_8_confusion_matrix.png`; checkpoint and history are in `results_mocap_8/`. It identified all four `install_platform_planks` validation clips, but none of the two `remove_platform_planks`, three `dismantle_scaffold_frames`, or five `remove_caster_wheels` clips. The result does not establish that mocap is intrinsically unhelpful: the hand-crafted point-cloud summary and one-seed training run may discard useful body-motion information. It does show that this particular three-modality replacement is not preferable to the selected attention model on our validation criterion.

## Exploratory four-modality experiment

At the user's request, we also trained with **ego + exo + attention + mocap**. This is an exploratory comparison: the supplied dataset README asks for three selected modalities, so a four-modal model should not be treated as assignment-compliant without instructor clarification. The model adds the same 14 mocap summary values to the original attention model's frame features and gaze values. It uses eight frames, the same 168/40 split, seed, optimizer, and macro-F1 checkpoint rule. Horizontal flipping was omitted to keep the image and mocap coordinate systems aligned, so the input change is not perfectly isolated. The model has 358,520 trainable parameters and ran on a Colab T4.

Training stopped at epoch 26, with the best checkpoint at epoch 18. Its validation accuracy was **47.5% (19/40)** and macro F1 was **0.499**. The assignment-compliant ego + exo + attention model achieved **50.0% (20/40)** and **0.503** on the same validation clips. The near tie on such a small set provides no clear evidence that this mocap representation improves the attention model. We did not evaluate the four-modal candidate on the test split.

The four-modal validation confusion matrix is `validation_matrices/four_modal_8_confusion_matrix.png`; checkpoint and history are in `results_four_modal_8/`. It correctly classified both `remove_platform_planks` validation clips, compared with one of two for the selected attention model. It correctly classified two of seven `install_cross_braces` clips, compared with four of seven for the attention model. These class-level differences are especially uncertain given the small counts.
