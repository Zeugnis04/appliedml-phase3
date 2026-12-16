# Generalization diagnostic: should we train longer?

## What the existing training curves show

These figures use the macro F1 checkpoint criterion. Training metrics are measured during the training epoch (with augmentation and dropout), while validation metrics are measured in evaluation mode. They indicate trends but are not identical evaluation conditions.

| Design | Best epoch | Train accuracy at best | Train macro F1 at best | Validation accuracy at best | Validation macro F1 at best | Last epoch | Train macro F1 at last | Validation macro F1 at last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared CNN, 8 frames, random stratified validation | 32 | 62.5% | 0.603 | 50.0% | 0.503 | 40 | 0.663 | 0.448 |
| Shared CNN, 16 frames | 8 | 28.0% | 0.294 | 32.5% | 0.336 | 16 | 0.401 | 0.283 |
| Deeper shared CNN, 8 frames | 28 | 45.8% | 0.456 | 42.5% | 0.430 | 36 | 0.526 | 0.413 |
| Separate ego/exo streams, 8 frames | 12 | 34.5% | 0.299 | 47.5% | 0.415 | 20 | 0.450 | 0.355 |
| Ego + exo + mocap, 8 frames | 6 | 20.8% | 0.133 | 37.5% | 0.263 | 14 | 0.277 | 0.178 |
| Four-input exploratory model, 8 frames | 18 | 42.9% | 0.408 | 47.5% | 0.499 | 26 | 0.652 | 0.302 |

For the selected eight-frame model, training F1 rose from 0.603 at the best checkpoint to 0.663 at epoch 40, while validation F1 fell from 0.503 to 0.448. More epochs with the same setup are therefore unlikely to fix generalization. Early stopping already selects the better checkpoint. The same late training-versus-validation divergence appears in the other experiments.

## Why the original validation score was optimistic

The 168/40 stratified validation split shares participant identifiers between fitting and validation. The supplied test clips have different participant identifiers from the supplied training clips. This changes the question the validation set answers: it mostly measures recognition of new clips from familiar participant IDs, whereas the test split also includes a participant-ID shift. We cannot establish that this shift alone causes the score gap, because other recording or class-distribution differences may also matter. Similar participant names in the two splits might also refer to the same person, so identifier separation is the precise claim.

We retrained the **same** three-input, eight-frame shared-CNN/plain-RNN design from scratch on three participant-separated training/validation splits using only the supplied 208 training clips. Each split retains all eight classes in both partitions. These are three diagnostic holdouts, not independent folds of a formal cross-validation partition, and their clip sets and class counts differ.

| Validation holdout participant IDs | Fit / validation clips | Best epoch | Validation accuracy | Validation macro F1 | Stop epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| aanya, chenghao, yeongbin | 169 / 39 | 13 | 35.9% | 0.292 | 21 |
| yuma, shuang | 166 / 42 | 9 | 33.3% | 0.272 | 17 |
| zhiqing, chenghao, nikolaos | 168 / 40 | 20 | 37.5% | 0.342 | 28 |

The descriptive mean macro F1 is 0.302 (range 0.272–0.342), compared with 0.503 for the random stratified validation and 0.260 on the supplied 89-clip test. A simple majority-class predictor would score 20.2% accuracy on the test set; uniform chance accuracy for eight classes is 12.5%. These comparisons do not prove that participant identity is the sole source of the gap, and a selected best epoch on a small validation set is itself optimistic.

The first two group-holdout histories and checkpoints are in `results_groupval_a/` and `results_groupval_b/`. The third run's printed epoch metrics were captured (best epoch 20, macro F1 0.342), but Colab closed its session before its checkpoint and history could be downloaded. Its checkpoint is not included locally. None of these new models was evaluated on the supplied test set.

## Recommendation

Keep the selected checkpoint and report the actual 33.7% test accuracy and 0.260 test macro F1. Do **not** claim that training for more epochs would improve it. For the next experiment, use participant-separated validation while changing one factor at a time. The most promising factors to test are motion-sensitive features from adjacent frames, stronger augmentation or regularization against participant-specific visual cues, and more varied training participants if data collection is permitted. Choose any new design using training/validation data only; avoid repeatedly adapting to the already observed test errors.
