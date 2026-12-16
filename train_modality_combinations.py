"""Compare all four three-input combinations of ego, exo, attention, mocap.

Uses only the supplied train split. The text workbook is deliberately excluded
because it contains an explicit Action class column and human action summaries.
The script never opens the supplied test split.
"""

from __future__ import annotations

import csv
import json
import os
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset, Subset

import train_cnn_rnn as base


ROOT = Path(os.getenv('PHASE3_MODALITY_CACHE', '/content/phase3_resnet_train_cache'))
OUTPUT = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/phase3_modality_combinations'))
COMBINATIONS = {
    'ego_exo_attention': (('ego', 'exo', 'focus'), ('gaze',)),
    'ego_exo_mocap': (('ego', 'exo'), ('mocap',)),
    'ego_attention_mocap': (('ego', 'focus'), ('gaze', 'mocap')),
    # Without ego as a selected input, attention contributes gaze values only.
    'exo_attention_mocap': (('exo',), ('gaze', 'mocap')),
}
GROUPS = {
    'group_a': {'aanya', 'chenghao', 'yeongbin'},
    'group_b': {'yuma', 'shuang'},
    'group_c': {'zhiqing', 'chenghao', 'nikolaos'},
}
EPOCHS = int(os.getenv('PHASE3_EPOCHS', '40'))
PATIENCE = int(os.getenv('PHASE3_PATIENCE', '8'))
BATCH_SIZE = 4


class CacheDataset(Dataset):
    def __init__(self, combo: str, training: bool):
        metadata = json.loads((ROOT / 'metadata.json').read_text())
        assert tuple(metadata['classes']) == base.CLASSES
        assert len(metadata['samples']) == 208
        self.records = metadata['samples']
        self.samples = [(r['action'], r['sample_id']) for r in self.records]
        self.image_names, self.numeric_names = COMBINATIONS[combo]
        self.training = training
        self.cache: dict[int, list[tuple[dict[str, Image.Image], list[float]]]] = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        if index not in self.cache:
            loaded = []
            for j, frame in enumerate(self.records[index]['frames']):
                images = {}
                for name in self.image_names:
                    with Image.open(ROOT / f'images/{index:03d}/{j:02d}_{name}.jpg') as image:
                        images[name] = image.convert('RGB')
                numeric = []
                for name in self.numeric_names:
                    numeric.extend(frame[name])
                loaded.append((images, numeric))
            self.cache[index] = loaded
        brightness = float(np.random.uniform(.85, 1.15)) if self.training else 1.
        contrast = float(np.random.uniform(.85, 1.15)) if self.training else 1.
        frames, numbers = [], []
        for images, numeric in self.cache[index]:
            frames.append(torch.stack([base.image_tensor(images[name], 128, brightness, contrast)
                                       for name in self.image_names]))
            numbers.append(numeric)
        action, sid = self.samples[index]
        return {'images': torch.stack(frames),
                'numeric': torch.tensor(numbers, dtype=torch.float32),
                'length': len(frames), 'label': base.LABELS[action], 'sample_id': sid}


def collate(items: list[dict]):
    b, t = len(items), max(item['length'] for item in items)
    n_images = items[0]['images'].shape[1]
    n_numeric = items[0]['numeric'].shape[1]
    images = torch.zeros(b, t, n_images, 3, 128, 128)
    numeric = torch.zeros(b, t, n_numeric)
    for i, item in enumerate(items):
        n = item['length']
        images[i, :n], numeric[i, :n] = item['images'], item['numeric']
    return {'images': images, 'numeric': numeric,
            'lengths': torch.tensor([x['length'] for x in items]),
            'labels': torch.tensor([x['label'] for x in items]),
            'sample_ids': [x['sample_id'] for x in items]}


class ComboCNNRNN(nn.Module):
    def __init__(self, n_images: int, n_numeric: int):
        super().__init__()
        self.n_images = n_images
        self.frame_cnn = base.FrameCNN()
        self.fusion = nn.Sequential(nn.Linear(n_images * 128 + n_numeric, 128),
                                    nn.ReLU(), nn.Dropout(.2))
        self.rnn = nn.RNN(128, 64, batch_first=True, nonlinearity='tanh')
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(.35), nn.Linear(64, 8))

    def forward(self, batch: dict):
        b, t = batch['images'].shape[:2]
        mask = torch.arange(t, device=batch['images'].device)[None, :] < batch['lengths'].to(batch['images'].device)[:, None]
        valid = mask[:, :, None].expand(b, t, self.n_images).reshape(-1)
        flat = batch['images'].reshape(b * t * self.n_images, 3, 128, 128)
        encoded = self.frame_cnn(flat[valid])
        features = torch.zeros(b * t * self.n_images, 128, device=flat.device,
                               dtype=encoded.dtype)
        features[valid] = encoded
        features = features.reshape(b, t, self.n_images * 128)
        x = self.fusion(torch.cat([features, batch['numeric']], dim=-1))
        packed = pack_padded_sequence(x, batch['lengths'].cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.classifier(hidden[-1])


def participant(action: str, sid: str) -> str:
    return sid[len(action) + 1:].rsplit('_', 1)[0]


def split(dataset: CacheDataset, name: str):
    if name == 'random':
        return base.split_train_validation(dataset)
    held = GROUPS[name]
    train, val = [], []
    for i, (action, sid) in enumerate(dataset.samples):
        (val if participant(action, sid) in held else train).append(i)
    for indices in (train, val):
        assert set(dataset.samples[i][0] for i in indices) == set(base.CLASSES)
    return train, val


def train_one(combo: str, split_name: str):
    base.set_seed(base.SEED)
    fit = CacheDataset(combo, training=True)
    validation = CacheDataset(combo, training=False)
    train_indices, val_indices = split(fit, split_name)
    image_names, numeric_names = COMBINATIONS[combo]
    n_numeric = sum(3 if name == 'gaze' else 14 for name in numeric_names)
    model = ComboCNNRNN(len(image_names), n_numeric).cuda()
    counts = Counter(fit.samples[i][0] for i in train_indices)
    weights = torch.tensor([1. / np.sqrt(counts[c]) for c in base.CLASSES],
                           dtype=torch.float32, device='cuda')
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    make = lambda dataset, indices, shuffle: DataLoader(
        Subset(dataset, indices), batch_size=BATCH_SIZE, shuffle=shuffle,
        collate_fn=collate, num_workers=0, pin_memory=True)
    train_loader = make(fit, train_indices, True)
    val_loader = make(validation, val_indices, False)
    output = OUTPUT / combo / split_name
    output.mkdir(parents=True, exist_ok=True)
    print('RUN', combo, split_name, 'fit', len(train_indices), 'val', len(val_indices),
          'parameters', sum(p.numel() for p in model.parameters()), flush=True)
    history, best, stale = [], -1., 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_metrics, _ = base.run_epoch(model, train_loader, criterion, optimizer, torch.device('cuda'))
        val_loss, val_metrics, _ = base.run_epoch(model, val_loader, criterion, None, torch.device('cuda'))
        scheduler.step()
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
               'train_accuracy': train_metrics['accuracy'], 'val_accuracy': val_metrics['accuracy'],
               'train_macro_f1': train_metrics['macro_f1'], 'val_macro_f1': val_metrics['macro_f1']}
        history.append(row)
        print(combo, split_name, json.dumps(row), flush=True)
        if val_metrics['macro_f1'] > best + 1e-6:
            best, stale = val_metrics['macro_f1'], 0
            torch.save({'model': model.state_dict(), 'epoch': epoch,
                        'val_metrics': val_metrics, 'train_indices': train_indices,
                        'val_indices': val_indices, 'classes': base.CLASSES,
                        'combo': combo, 'split': split_name,
                        'image_names': image_names, 'numeric_names': numeric_names},
                       output / 'best_model.pt')
        else:
            stale += 1
            if stale >= PATIENCE:
                print('EARLY STOP', combo, split_name, epoch, flush=True)
                break
    with (output / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print('BEST', combo, split_name, best, flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A Colab GPU is required')
    if not (ROOT / 'metadata.json').exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open('/content/phase3_resnet_train_cache.tar.gz') as archive:
            archive.extractall(ROOT, filter='data')
    combos = os.getenv('PHASE3_COMBOS', ','.join(COMBINATIONS)).split(',')
    splits = os.getenv('PHASE3_SPLITS', 'random,group_a,group_b,group_c').split(',')
    if not set(combos) <= set(COMBINATIONS) or not set(splits) <= {'random', *GROUPS}:
        raise ValueError('Unknown combo or split name')
    print('GPU', torch.cuda.get_device_name(0), 'combos', combos, 'splits', splits, flush=True)
    for combo in combos:
        for split_name in splits:
            train_one(combo, split_name)
    print('DONE: no test files accessed', flush=True)


if __name__ == '__main__':
    main()
