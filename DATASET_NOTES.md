# Phase 3 dataset preparation

Source: `/content/drive/MyDrive/AppliedMLFinalProject/4256_dataset_split`

Previously verified Colab working copy: `/content/appliedml_phase3/4256_dataset_split`

The Drive source is already an extracted directory, so no archive extraction is needed. The working copy was verified against the source by relative path and file size: 6,369 files, 1,977,117,436 bytes in each location. That working copy was ephemeral. The completed training and evaluation run read directly from the mounted Drive source.

## Requirements from README

- Eight scaffolding action classes, one label per clip.
- Exactly three of five modalities as inputs: ego video, exo video, mocap, attention, text.
- Phase 2 text annotations are optional and will not be used unless explicitly chosen later.
- Use the supplied `train/` split for fitting and `test/` only for final evaluation. A validation subset may be drawn from `train/`.
- Report clip-level accuracy, precision, recall, F1, confusion matrix, and misclassification analysis.

## Audit

- 208 training clips and 89 test clips, totaling 297 clips.
- All 297 clips have matching ego, exo, attention, and mocap frame identifiers.
- No duplicate clip IDs across train and test.
- Training clip lengths range from 1 to 58 frames; test lengths range from 1 to 86. Median lengths are 7 and 8 frames respectively. The sampling rate is 1 FPS.
- Attention validity is imperfect in some clips (minimum valid fraction 0.091 in train and 0.833 in test), so any attention model should use a validity mask.
- Mocap contains about 29 markers per frame on average in train and 27 in test, with variable counts, so any mocap model should use marker masks or permutation-invariant statistics.
- Eight class counts are imbalanced; the smallest class is `remove_platform_planks` (11 train, 6 test).
- Representative images show ego close-up views of parts and hands, and exo wide views of the scaffold and workers. Some assembly/removal pairs look similar in a single frame, so temporal information is likely useful.

The supplied `dataloader.py` reads text annotations unconditionally and loads every frame of every modality. It is a starting point, not a final loader for a three-modality model. Our implemented loader reads only ego video, exo video, and visual attention.
