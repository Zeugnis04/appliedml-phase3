"""Exploratory ImageNet-pretrained ResNet-18 + plain RNN, validation only.

ImageNet weights are external to the supplied Phase 3 dataset and may violate
the instructor's dataset-only requirement. Do not use this experiment as the
submitted model without explicit course approval. No test clips are opened.
"""

from __future__ import annotations

import csv
import json
import os
import random
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import ResNet18_Weights, resnet18

import train_cnn_rnn as base


DATA_ROOT = Path(os.getenv('PHASE3_RESNET_CACHE', '/content/phase3_resnet_train_cache'))
OUTPUT_ROOT = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/phase3_pretrained_resnet18'))
SEED = 42
BATCH_SIZE = 4
EPOCHS = 40
PATIENCE = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ImageCache(Dataset):
    def __init__(self) -> None:
        metadata = json.loads((DATA_ROOT / 'metadata.json').read_text())
        assert metadata['image_size'] == 128 and metadata['max_frames'] == 8
        assert tuple(metadata['classes']) == base.CLASSES
        self.records = metadata['samples']
        self.samples = [(r['action'], r['sample_id']) for r in self.records]
        assert len(self.records) == 208

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        frames, gazes = [], []
        for j, entry in enumerate(record['frames']):
            views = []
            for name in ('ego', 'exo', 'focus'):
                path = DATA_ROOT / f'images/{index:03d}/{j:02d}_{name}.jpg'
                with Image.open(path) as image:
                    views.append(torch.from_numpy(np.asarray(image.convert('RGB'), dtype=np.uint8).copy())
                                 .permute(2, 0, 1))
            frames.append(torch.stack(views))
            gazes.append(entry['gaze'])
        return {'images': torch.stack(frames), 'gaze': torch.tensor(gazes, dtype=torch.float32),
                'length': len(frames), 'label': base.LABELS[record['action']], 'index': index}


def image_collate(items: list[dict]) -> dict:
    b, t = len(items), max(x['length'] for x in items)
    images = torch.zeros(b, t, 3, 3, 128, 128, dtype=torch.uint8)
    gazes = torch.zeros(b, t, 3)
    for i, item in enumerate(items):
        n = item['length']
        images[i, :n] = item['images']
        gazes[i, :n] = item['gaze']
    return {'images': images, 'gaze': gazes,
            'lengths': torch.tensor([x['length'] for x in items]),
            'labels': torch.tensor([x['label'] for x in items]),
            'indices': [x['index'] for x in items]}


def extract_features(dataset: ImageCache) -> list[dict]:
    device = torch.device('cuda')
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)
    mean, std = MEAN.to(device), STD.to(device)
    results: list[dict | None] = [None] * len(dataset)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=2, collate_fn=image_collate, pin_memory=True)
    with torch.inference_mode():
        for batch_no, batch in enumerate(loader, 1):
            images = batch['images'].to(device, non_blocking=True)
            lengths = batch['lengths']
            b, t = images.shape[:2]
            mask = torch.arange(t)[None, :] < lengths[:, None]
            flat = images.reshape(b * t * 3, 3, 128, 128)
            valid = mask[:, :, None].expand(b, t, 3).reshape(-1).to(device)
            normalized = (flat[valid].float().div_(255) - mean) / std
            encoded = backbone(normalized)
            features = torch.zeros(b * t * 3, 512, device=device)
            features[valid] = encoded
            features = features.reshape(b, t, 1536).cpu()
            for i, index in enumerate(batch['indices']):
                n = int(lengths[i])
                results[index] = {'features': features[i, :n].clone(),
                                  'gaze': batch['gaze'][i, :n].clone(),
                                  'label': int(batch['labels'][i]), 'index': index}
            if batch_no % 10 == 0 or batch_no == len(loader):
                print('Extracted', min(batch_no * BATCH_SIZE, len(dataset)), '/', len(dataset),
                      'training clips', flush=True)
    # Features created under inference_mode must become ordinary tensors before
    # the trainable fusion layer saves them for its backward pass.
    for item in results:
        assert item is not None
        item['features'] = item['features'].clone()
    return results  # type: ignore[return-value]


def feature_collate(items: list[dict]) -> dict:
    b, t = len(items), max(len(x['features']) for x in items)
    features, gaze = torch.zeros(b, t, 1536), torch.zeros(b, t, 3)
    for i, item in enumerate(items):
        n = len(item['features'])
        features[i, :n], gaze[i, :n] = item['features'], item['gaze']
    return {'features': features, 'gaze': gaze,
            'lengths': torch.tensor([len(x['features']) for x in items]),
            'labels': torch.tensor([x['label'] for x in items])}


class FeatureDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


class ResNetRNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(1539, 128), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.RNN(128, 64, batch_first=True, nonlinearity='tanh')
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.35), nn.Linear(64, 8))

    def forward(self, batch: dict) -> torch.Tensor:
        x = self.fusion(torch.cat([batch['features'], batch['gaze']], dim=-1))
        packed = pack_padded_sequence(x, batch['lengths'].cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.classifier(hidden[-1])


def participant(action: str, sid: str) -> str:
    return sid[len(action) + 1:].rsplit('_', 1)[0]


def group_split(dataset: ImageCache, held_out: set[str]) -> tuple[list[int], list[int]]:
    train, val = [], []
    for i, (action, sid) in enumerate(dataset.samples):
        (val if participant(action, sid) in held_out else train).append(i)
    for indices in (train, val):
        assert set(dataset.samples[i][0] for i in indices) == set(base.CLASSES)
    return train, val


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              optimizer: torch.optim.Optimizer | None) -> tuple[float, dict]:
    training = optimizer is not None
    model.train(training)
    count, total_loss, true, pred = 0, 0., [], []
    for raw in loader:
        batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) and k != 'lengths'
                 else v for k, v in raw.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(batch)
            loss = criterion(logits, batch['labels'])
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
        labels = batch['labels'].cpu().tolist()
        true.extend(labels)
        pred.extend(logits.argmax(1).detach().cpu().tolist())
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count, base.classification_metrics(true, pred)


def train_split(name: str, train_indices: list[int], val_indices: list[int],
                features: FeatureDataset, source: ImageCache) -> None:
    base.set_seed(SEED)
    model = ResNetRNN().cuda()
    counts = Counter(source.samples[i][0] for i in train_indices)
    weights = torch.tensor([1. / np.sqrt(counts[c]) for c in base.CLASSES],
                           dtype=torch.float32, device='cuda')
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    make = lambda indices, shuffle: DataLoader(Subset(features, indices), batch_size=BATCH_SIZE,
                                                shuffle=shuffle, collate_fn=feature_collate)
    train_loader, val_loader = make(train_indices, True), make(val_indices, False)
    output = OUTPUT_ROOT / name
    output.mkdir(parents=True, exist_ok=True)
    history, best, stale = [], -1., 0
    print('Split', name, 'fit', len(train_indices), 'validation', len(val_indices),
          'trainable parameters', sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, None)
        scheduler.step()
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
               'train_accuracy': train_metrics['accuracy'], 'val_accuracy': val_metrics['accuracy'],
               'train_macro_f1': train_metrics['macro_f1'], 'val_macro_f1': val_metrics['macro_f1']}
        history.append(row)
        print(name, json.dumps(row), flush=True)
        if val_metrics['macro_f1'] > best + 1e-6:
            best, stale = val_metrics['macro_f1'], 0
            torch.save({'head': model.state_dict(), 'epoch': epoch,
                        'val_metrics': val_metrics, 'train_indices': train_indices,
                        'val_indices': val_indices, 'classes': base.CLASSES,
                        'backbone': 'torchvision ResNet18_Weights.IMAGENET1K_V1',
                        'backbone_frozen': True, 'image_size': 128}, output / 'best_head.pt')
        else:
            stale += 1
            if stale >= PATIENCE:
                print('Early stopping', name, epoch, flush=True)
                break
    with (output / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print('Best', name, 'macro F1', best, flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('A Colab GPU is required')
    base.set_seed(SEED)
    print('GPU', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)
    if not (DATA_ROOT / 'metadata.json').exists():
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open('/content/phase3_resnet_train_cache.tar.gz') as archive:
            archive.extractall(DATA_ROOT, filter='data')
    source = ImageCache()
    features = FeatureDataset(extract_features(source))
    splits = {
        'random': base.split_train_validation(source),
        'group_a': group_split(source, {'aanya', 'chenghao', 'yeongbin'}),
        'group_b': group_split(source, {'yuma', 'shuang'}),
        'group_c': group_split(source, {'zhiqing', 'chenghao', 'nikolaos'}),
    }
    selected = set(os.getenv('PHASE3_SPLITS', ','.join(splits)).split(','))
    if not selected <= set(splits):
        raise ValueError(f'Unknown split names: {selected - set(splits)}')
    for name, (train, val) in splits.items():
        if name in selected:
            train_split(name, train, val, features, source)
    print('Finished. No test split was accessed.', flush=True)


if __name__ == '__main__':
    main()
