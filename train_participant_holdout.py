"""Diagnostic: train the original three-modal model with unseen validation IDs.

The held-out identifiers are selected from the supplied training split only.
No test clips or labels are read for optimization or model selection.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import train_cnn_rnn as base


HELD_OUT = frozenset(os.getenv('PHASE3_HELD_OUT', 'yeongbin,aanya,chenghao').split(','))


def participant(action: str, sample_id: str) -> str:
    prefix = action + '_'
    if not sample_id.startswith(prefix):
        raise ValueError(f'Unexpected sample ID: {sample_id}')
    return sample_id[len(prefix):].rsplit('_', 1)[0]


def participant_split(dataset: base.ScaffoldThreeModalDataset) -> tuple[list[int], list[int]]:
    train, validation = [], []
    for index, (action, sid) in enumerate(dataset.samples):
        (validation if participant(action, sid) in HELD_OUT else train).append(index)
    if len(dataset) != 208 or not 35 <= len(validation) <= 45:
        raise ValueError(f'Unexpected split size: {len(train)} fit, {len(validation)} validation')
    for group in (train, validation):
        if set(Counter(dataset.samples[i][0] for i in group)) != set(base.CLASSES):
            raise ValueError('A class is missing from fit or validation')
    return train, validation


def main() -> None:
    base.MODE = os.getenv('PHASE3_MODE', 'smoke').lower()
    base.DATA_ROOT = Path(os.getenv('PHASE3_DATA_ROOT', '/content/4256_dataset_split'))
    base.OUTPUT_DIR = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/phase3_participant_holdout'))
    base.split_train_validation = participant_split
    base.set_seed(base.SEED)
    print('Participant-held-out validation IDs:', sorted(HELD_OUT), flush=True)
    if base.MODE == 'train':
        base.train()
    elif base.MODE == 'smoke':
        dataset = base.ScaffoldThreeModalDataset(base.DATA_ROOT, 'train', False)
        train, validation = participant_split(dataset)
        print('Split check passed:', len(train), len(validation), flush=True)
        base.smoke()
    else:
        raise ValueError('Use train or smoke mode for this diagnostic')


if __name__ == '__main__':
    main()
