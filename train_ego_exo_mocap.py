"""Eight-frame ego + exo + mocap experiment using the baseline training protocol.

The dataset permits exactly three of its five modalities. This experiment replaces
attention with mocap. It uses train clips only for fitting and validation.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset

import train_cnn_rnn as base


FEATURE_DIM = 14


class EgoExoMocapDataset(Dataset):
    """Aligned frames with permutation-invariant marker summaries."""

    def __init__(self, root: Path, split: str, training: bool):
        self.root = Path(root) / split
        self.training = training
        self.samples: list[tuple[str, str]] = []
        self._cache: dict[int, list[tuple[Image.Image, Image.Image, np.ndarray, np.ndarray, np.ndarray, float, float]]] = {}
        for action in base.CLASSES:
            for folder in sorted((self.root / action / 'ego').glob('ego_*')):
                if folder.is_dir():
                    self.samples.append((action, folder.name[4:]))
        if not self.samples:
            raise FileNotFoundError(f'No clips found under {self.root}')

    def __len__(self) -> int:
        return len(self.samples)

    def _frame_indices(self, n: int) -> list[int]:
        bins = np.array_split(np.arange(n), min(n, base.MAX_FRAMES))
        if self.training:
            return [int(np.random.choice(part)) for part in bins]
        return [int(part[len(part) // 2]) for part in bins]

    def _load_clip(self, index: int):
        action, sid = self.samples[index]
        folder = self.root / action
        ego_files = sorted((folder / 'ego' / f'ego_{sid}').glob('frame_*.jpg'))
        exo_dir = folder / 'exo' / f'exo_{sid}'
        if not ego_files or {p.name for p in ego_files} != {p.name for p in exo_dir.glob('frame_*.jpg')}:
            raise ValueError(f'Ego/exo frame mismatch: {sid}')
        mocap_path = folder / 'mocap' / f'mocap_{sid}.csv'
        mocap = pd.read_csv(mocap_path, usecols=['sample_frame', 'x', 'y', 'z', 'source'])
        if set(mocap['sample_frame']) != {p.name for p in ego_files}:
            raise ValueError(f'Mocap frame mismatch: {sid}')
        by_frame = dict(tuple(mocap.groupby('sample_frame', sort=False)))
        cached = []
        for ego_path in ego_files:
            cloud = by_frame[ego_path.name]
            xyz = cloud[['x', 'y', 'z']].to_numpy(dtype=np.float32)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            if len(xyz) == 0:
                raise ValueError(f'No finite mocap markers: {sid}/{ego_path.name}')
            centroid = xyz.mean(axis=0)
            spread = xyz.std(axis=0)
            extent = np.ptp(xyz, axis=0)
            observed = float((cloud['source'] == 'observed').mean())
            with Image.open(ego_path) as image:
                ego = image.convert('RGB').resize((base.IMAGE_SIZE, base.IMAGE_SIZE), Image.Resampling.BILINEAR)
            with Image.open(exo_dir / ego_path.name) as image:
                exo = image.convert('RGB').resize((base.IMAGE_SIZE, base.IMAGE_SIZE), Image.Resampling.BILINEAR)
            cached.append((ego, exo, centroid, spread, extent, min(len(xyz) / 64.0, 1.0), observed))
        return cached

    def __getitem__(self, index: int) -> dict:
        action, sid = self.samples[index]
        if index not in self._cache:
            self._cache[index] = self._load_clip(index)
        selected = [self._cache[index][i] for i in self._frame_indices(len(self._cache[index]))]
        brightness = np.random.uniform(0.85, 1.15) if self.training else 1.0
        contrast = np.random.uniform(0.85, 1.15) if self.training else 1.0
        ego_frames, exo_frames, mocap_frames = [], [], []
        start = selected[0][2]
        previous = start
        for ego, exo, centroid, spread, extent, count, observed in selected:
            ego_frames.append(base.image_tensor(ego, base.IMAGE_SIZE, brightness, contrast))
            exo_frames.append(base.image_tensor(exo, base.IMAGE_SIZE, brightness, contrast))
            mocap_frames.append(np.concatenate(((centroid - start) / 1000.0,
                                                 spread / 1000.0, extent / 1000.0,
                                                 (centroid - previous) / 1000.0,
                                                 [count, observed])).astype(np.float32))
            previous = centroid
        return {'ego': torch.stack(ego_frames), 'exo': torch.stack(exo_frames),
                'mocap': torch.from_numpy(np.stack(mocap_frames)), 'length': len(selected),
                'label': base.LABELS[action], 'sample_id': sid}


def collate_clips(items: list[dict]) -> dict:
    b, t = len(items), max(item['length'] for item in items)
    images = {key: torch.zeros(b, t, 3, base.IMAGE_SIZE, base.IMAGE_SIZE) for key in ('ego', 'exo')}
    mocap = torch.zeros(b, t, FEATURE_DIM)
    for i, item in enumerate(items):
        n = item['length']
        for key in images:
            images[key][i, :n] = item[key]
        mocap[i, :n] = item['mocap']
    return {**images, 'mocap': mocap,
            'lengths': torch.tensor([item['length'] for item in items], dtype=torch.long),
            'labels': torch.tensor([item['label'] for item in items], dtype=torch.long),
            'sample_ids': [item['sample_id'] for item in items]}


class EgoExoMocapCNNRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_cnn = base.FrameCNN()
        self.fusion = nn.Sequential(nn.Linear(128 * 2 + FEATURE_DIM, 128), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.RNN(128, 64, batch_first=True, nonlinearity='tanh')
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.35), nn.Linear(64, len(base.CLASSES)))

    def forward(self, batch: dict) -> torch.Tensor:
        b, t = batch['ego'].shape[:2]
        mask = torch.arange(t, device=batch['ego'].device)[None, :] < batch['lengths'].to(batch['ego'].device)[:, None]
        frames = torch.stack([batch['ego'], batch['exo']], dim=2)
        valid = mask[:, :, None].expand(b, t, 2).reshape(-1)
        encoded = self.frame_cnn(frames.reshape(b * t * 2, 3, base.IMAGE_SIZE, base.IMAGE_SIZE)[valid])
        features = torch.zeros(b * t * 2, 128, device=frames.device, dtype=encoded.dtype)
        features[valid] = encoded
        features = features.reshape(b, t, 256)
        fused = self.fusion(torch.cat([features, batch['mocap']], dim=-1))
        packed = pack_padded_sequence(fused, batch['lengths'].cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.classifier(hidden[-1])


def main() -> None:
    base.MODE = os.getenv('PHASE3_MODE', 'smoke').lower()
    if base.MAX_FRAMES != 8 or base.CNN_CONVS_PER_BLOCK != 2 or base.CNN_STREAMS != 1:
        raise ValueError('This comparison requires 8 frames, 2 CNN convolutions per block, and 1 shared stream')
    base.DATA_ROOT = Path(os.getenv('PHASE3_DATA_ROOT', '/content/4256_dataset_split'))
    base.OUTPUT_DIR = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/phase3_ego_exo_mocap_8'))
    base.ScaffoldThreeModalDataset = EgoExoMocapDataset
    base.collate_clips = collate_clips
    base.CNNRNN = EgoExoMocapCNNRNN
    base.set_seed(base.SEED)
    print('Modality experiment: ego + exo + mocap, data:', base.DATA_ROOT, flush=True)
    if base.MODE == 'train':
        base.train()
    elif base.MODE == 'smoke':
        dataset = EgoExoMocapDataset(base.DATA_ROOT, 'train', False)
        batch = collate_clips([dataset[0], dataset[1]])
        model = EgoExoMocapCNNRNN()
        loss = nn.CrossEntropyLoss()(model(batch), batch['labels'])
        loss.backward()
        print('Smoke test passed:', {key: tuple(batch[key].shape) for key in ('ego', 'exo', 'mocap')}, flush=True)
    elif base.MODE == 'evaluate':
        base.evaluate()
    else:
        raise ValueError(f'Unsupported PHASE3_MODE: {base.MODE}')


if __name__ == '__main__':
    main()
