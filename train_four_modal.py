"""Exploratory four-modal experiment: ego, exo, attention, and mocap.

The supplied assignment README specifies three modalities, so this experiment
is kept separate from assignment-compliant model selection.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

import train_cnn_rnn as base
import train_ego_exo_mocap as mocap_model


class FourModalDataset(mocap_model.EgoExoMocapDataset):
    def _load_clip(self, index: int):
        cached = super()._load_clip(index)
        action, sid = self.samples[index]
        folder = self.root / action
        ego_files = sorted((folder / 'ego' / f'ego_{sid}').glob('frame_*.jpg'))
        gaze = pd.read_csv(folder / 'attention' / f'attention_{sid}.csv').set_index('frame', verify_integrity=True)
        if set(gaze.index) != {p.name for p in ego_files}:
            raise ValueError(f'Attention frame mismatch: {sid}')
        output = []
        for item, ego_path in zip(cached, ego_files):
            with Image.open(ego_path) as image:
                full_ego = image.convert('RGB')
            width, height = full_ego.size
            row = gaze.loc[ego_path.name]
            gx = pd.to_numeric(row['gaze x [px]'], errors='coerce')
            gy = pd.to_numeric(row['gaze y [px]'], errors='coerce')
            good = bool(base.valid_gaze(row['gaze_valid']) and np.isfinite(gx) and np.isfinite(gy)
                        and 0 <= gx < width and 0 <= gy < height)
            x, y = (float(gx) / width, float(gy) / height) if good else (0.5, 0.5)
            focus = base.gaze_crop(full_ego, x, y).resize(
                (base.IMAGE_SIZE, base.IMAGE_SIZE), Image.Resampling.BILINEAR)
            output.append((*item, focus, x, y, good))
        return output

    def __getitem__(self, index: int) -> dict:
        action, sid = self.samples[index]
        if index not in self._cache:
            self._cache[index] = self._load_clip(index)
        selected = [self._cache[index][i] for i in self._frame_indices(len(self._cache[index]))]
        brightness = np.random.uniform(0.85, 1.15) if self.training else 1.0
        contrast = np.random.uniform(0.85, 1.15) if self.training else 1.0
        ego_frames, exo_frames, focus_frames, gaze_features, mocap_features = [], [], [], [], []
        start = selected[0][2]
        previous = start
        for ego, exo, centroid, spread, extent, count, observed, focus, x, y, good in selected:
            ego_frames.append(base.image_tensor(ego, base.IMAGE_SIZE, brightness, contrast))
            exo_frames.append(base.image_tensor(exo, base.IMAGE_SIZE, brightness, contrast))
            focus_frames.append(base.image_tensor(focus, base.IMAGE_SIZE, brightness, contrast))
            gaze_features.append([x if good else 0.0, y if good else 0.0, float(good)])
            mocap_features.append(np.concatenate(((centroid - start) / 1000.0,
                                                   spread / 1000.0, extent / 1000.0,
                                                   (centroid - previous) / 1000.0,
                                                   [count, observed])).astype(np.float32))
            previous = centroid
        return {'ego': torch.stack(ego_frames), 'exo': torch.stack(exo_frames),
                'focus': torch.stack(focus_frames),
                'gaze': torch.tensor(gaze_features, dtype=torch.float32),
                'mocap': torch.from_numpy(np.stack(mocap_features)),
                'length': len(selected), 'label': base.LABELS[action], 'sample_id': sid}


def collate_clips(items: list[dict]) -> dict:
    b, t = len(items), max(item['length'] for item in items)
    images = {key: torch.zeros(b, t, 3, base.IMAGE_SIZE, base.IMAGE_SIZE)
              for key in ('ego', 'exo', 'focus')}
    gaze = torch.zeros(b, t, 3 + mocap_model.FEATURE_DIM)
    for i, item in enumerate(items):
        n = item['length']
        for key in images:
            images[key][i, :n] = item[key]
        gaze[i, :n] = torch.cat([item['gaze'], item['mocap']], dim=-1)
    return {**images, 'gaze': gaze,
            'lengths': torch.tensor([item['length'] for item in items], dtype=torch.long),
            'labels': torch.tensor([item['label'] for item in items], dtype=torch.long),
            'sample_ids': [item['sample_id'] for item in items]}


class FourModalCNNRNN(base.CNNRNN):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(128 * 3 + 3 + mocap_model.FEATURE_DIM, 128),
                                    nn.ReLU(), nn.Dropout(0.2))


def main() -> None:
    base.MODE = os.getenv('PHASE3_MODE', 'smoke').lower()
    if base.MAX_FRAMES != 8 or base.CNN_CONVS_PER_BLOCK != 2 or base.CNN_STREAMS != 1:
        raise ValueError('This comparison requires 8 frames and the original shared CNN')
    base.DATA_ROOT = Path(os.getenv('PHASE3_DATA_ROOT', '/content/4256_dataset_split'))
    base.OUTPUT_DIR = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/phase3_four_modal_8'))
    base.ScaffoldThreeModalDataset = FourModalDataset
    base.collate_clips = collate_clips
    base.CNNRNN = FourModalCNNRNN
    base.set_seed(base.SEED)
    print('Exploratory four-modal run: ego + exo + attention + mocap', flush=True)
    if base.MODE == 'train':
        base.train()
    elif base.MODE == 'smoke':
        dataset = FourModalDataset(base.DATA_ROOT, 'train', False)
        batch = collate_clips([dataset[0], dataset[1]])
        model = FourModalCNNRNN()
        loss = nn.CrossEntropyLoss()(model(batch), batch['labels'])
        loss.backward()
        print('Smoke test passed:', {key: tuple(batch[key].shape)
                                     for key in ('ego', 'exo', 'focus', 'gaze')}, flush=True)
    else:
        raise ValueError('Use train or smoke mode for this exploratory experiment')


if __name__ == '__main__':
    main()
