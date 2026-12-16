# Phase 3 CNN + plain RNN

This repository contains the model and experiment code, analysis notes, the LaTeX sources for the report and presentation, and the final report PDF. The supplied dataset, Phase 2 text workbook, trained checkpoints, other generated PDFs, and example frames are excluded. To reproduce a run, obtain the instructor-provided dataset separately and point `PHASE3_DATA_ROOT` to its extracted folder. The scripts use PyTorch, NumPy, pandas, Pillow, and Matplotlib; install the Python packages in `requirements.txt` in a suitable GPU environment. The text-only diagnostic additionally expects the supplied training workbook at `source/train_clip_text_annotations.xlsx`.

The baseline classifies each scaffolding clip into one of eight action classes using exactly three modalities from the supplied dataset: egocentric video, exocentric video, and visual attention. A separate assignment-compliant candidate replaces attention with mocap. An exploratory four-modal candidate adds mocap to the baseline. These original designs use no Phase 2 text annotation workbook, pretrained weights, or external training data. A later, explicitly non-submission [pretrained ResNet-18 experiment](PRETRAINED_RESNET18_EXPERIMENT.md) tests ImageNet weights on validation only; its eligibility requires instructor clarification.

The dataset is supplied in Google Drive at `MyDrive/AppliedMLFinalProject/4256_dataset_split`. Do not move test clips into training. The source folder was previously audited: 208 train clips, 89 test clips, with synchronized frame IDs across modalities. See [DATASET_NOTES.md](DATASET_NOTES.md).

## Model

For each clip, sample up to eight synchronized 1 FPS frames. The visual-attention input consists of normalized gaze coordinates, a validity flag, and an ego crop centered on valid gaze (center crop otherwise). A shared, randomly initialized four-block CNN extracts 128 features from each ego frame, exo frame, and gaze crop. Each block has two 3x3 convolutions, batch normalization, ReLU, and 2x2 max pooling. The per-frame features and gaze values are concatenated and reduced to 128 dimensions. A one-layer 64-unit vanilla RNN reads the ordered sequence and an eight-way linear classifier produces the clip label.

The CNN is shared to limit the number of learned parameters on 208 training clips. It is trained from scratch. The RNN is the sequence model covered in the course notes. Variable lengths are handled with packed sequences. Invalid gaze is explicitly flagged and does not use its coordinates.

## Training protocol

- A stratified 80/20 subset of `train/` supplies training and validation. The given `test/` remains untouched until a model is selected.
- During training, sample one frame randomly from each of up to eight temporal bins, and apply clip-consistent horizontal flip and mild brightness/contrast augmentation. Evaluation uses deterministic middle frames. The loader caches resized frames in Colab RAM after the first read. For later experiments, a verified copy of the supplied Drive dataset was staged on the Colab VM's local disk because direct mounted-Drive reads were extremely slow.
- Use class-weighted cross entropy, AdamW, cosine learning-rate decay, gradient clipping, dropout, and early stopping on validation macro F1.
- The training script saves the best checkpoint and epoch history. A separate `evaluate` mode writes clip-level test predictions and accuracy, macro precision, macro recall, macro F1, per-class scores, and the confusion matrix. Run that mode only after validation-based model selection.

## Colab CLI

`train_cnn_rnn.py` is self-contained so `colab exec --file` can transmit it to the VM. Set `PHASE3_MODE=smoke`, `train`, or `evaluate` with repeated `--env KEY=VALUE` options. The default input path is `/content/drive/MyDrive/AppliedMLFinalProject/4256_dataset_split`; the output path is `/content/drive/MyDrive/AppliedMLFinalProject/phase3_cnn_rnn`. For faster training after mounting Drive, copy the data into `/content/appliedml_phase3/4256_dataset_split` and set `PHASE3_DATA_ROOT` to that local path. A GPU is required by `train` mode.

The default run trains for up to 40 epochs with batch size 4, 128x128 images, eight frames per clip, and zero data-loader workers so the RAM cache persists across epochs. `smoke` runs one forward and backward pass on two real clips to check the loader and architecture before training.

The initial 40-epoch run and held-out test evaluation are complete. See [RESULTS.md](RESULTS.md) for the analysis and `results/` for the committed metric summary and training history. Checkpoints and clip-level predictions remain outside this repository.

A later [four-combination sensor-modality comparison](MODALITY_COMBINATIONS.md) uses a common training-only cache and participant-separated validation. Its sixteen validation confusion matrices are in `results_modality_combinations/`. These exploratory runs did not use the test split or replace the original submission checkpoint.

A controlled 16-frame comparison is also complete. Its validation result was lower, so the eight-frame checkpoint remains the selected model. The 16-frame history and checkpoint are saved in `results_16/` and in the separate Drive output folder `MyDrive/AppliedMLFinalProject/phase3_cnn_rnn_16`. See [RESULTS.md](RESULTS.md) for the comparison and data-copy verification.

A deeper CNN comparison with eight frames is also complete. Set `PHASE3_CNN_CONVS_PER_BLOCK=3` for three convolutions per block (12 total), versus the original default of 2 (8 total). Its best validation macro F1 was 0.430, so it did not replace the original model. Its history and checkpoint are in `results_deeper_8/`.

A separate ego/exo CNN-stream comparison with eight frames is complete. Set `PHASE3_CNN_STREAMS=2` with the default `PHASE3_CNN_CONVS_PER_BLOCK=2`. The ego frame and gaze crop share one CNN, while the exo view has its own CNN. Its best validation macro F1 was 0.415, below the original shared-CNN model's 0.503. Its artifacts are in `results_two_stream_8/`. No test evaluation was done for either weaker candidate.

The selected validation confusion matrix for each of the six designs is in `validation_matrices/`; see [RESULTS.md](RESULTS.md) for their class-level comparison. The `train_ego_exo_mocap.py` experiment uses exactly three modalities, replacing attention with mocap, and keeps eight frames and the same train/validation split. Its mocap input is a 14-value frame summary of marker position, extent, motion, count, and observation fraction. Run it from the project folder so its import of `train_cnn_rnn.py` resolves. Set `PHASE3_DATA_ROOT` to the dataset copy on the Colab VM and a separate `PHASE3_OUTPUT_DIR` for its outputs. Its best validation macro F1 was 0.263, below the baseline's 0.503, so it was not tested on the held-out split. Its checkpoint and history are in `results_mocap_8/`.

An exploratory `train_four_modal.py` run combines ego, exo, attention, and mocap at eight frames. It reached 0.499 validation macro F1, essentially tied with the assignment-compliant three-modal baseline's 0.503. Its outputs are in `results_four_modal_8/` and `validation_matrices/four_modal_8_*`. The supplied README specifies three modalities, so the four-modal run is not a proposed submission model unless the instructor confirms four are allowed. It was not evaluated on the test split.

## Final report

[Read the final report (PDF)](report/phase3_final_report.pdf).
