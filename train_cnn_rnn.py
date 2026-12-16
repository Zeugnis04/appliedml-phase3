"""Phase 3: small CNN + plain RNN for three-modality clip classification.

Uses only ego frames, exo frames, and attention CSVs from 4256_dataset_split.
No pretrained weights, text annotations, or external training data are used.

Colab CLI examples (set variables with --env):
  PHASE3_MODE=synthetic
  PHASE3_MODE=smoke
  PHASE3_MODE=train
  PHASE3_MODE=evaluate  # run once after the model is selected
"""

from __future__ import annotations

import csv
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset, Subset


CLASSES = (
    'install_caster_wheel',
    'erect_scaffold_frames',
    'install_cross_braces',
    'install_platform_planks',
    'remove_platform_planks',
    'remove_cross_braces',
    'dismantle_scaffold_frames',
    'remove_caster_wheels',
)
LABELS = {name: i for i, name in enumerate(CLASSES)}
DATA_ROOT = Path(os.getenv('PHASE3_DATA_ROOT', '/content/drive/MyDrive/AppliedMLFinalProject/4256_dataset_split'))
OUTPUT_DIR = Path(os.getenv('PHASE3_OUTPUT_DIR', '/content/drive/MyDrive/AppliedMLFinalProject/phase3_cnn_rnn'))
MODE = os.getenv('PHASE3_MODE', 'smoke').lower()
SEED = int(os.getenv('PHASE3_SEED', '42'))
IMAGE_SIZE = int(os.getenv('PHASE3_IMAGE_SIZE', '128'))
MAX_FRAMES = int(os.getenv('PHASE3_MAX_FRAMES', '8'))
CNN_CONVS_PER_BLOCK = int(os.getenv('PHASE3_CNN_CONVS_PER_BLOCK', '2'))
CNN_STREAMS = int(os.getenv('PHASE3_CNN_STREAMS', '1'))
BATCH_SIZE = int(os.getenv('PHASE3_BATCH_SIZE', '4'))
EPOCHS = int(os.getenv('PHASE3_EPOCHS', '40'))
PATIENCE = int(os.getenv('PHASE3_PATIENCE', '8'))
NUM_WORKERS = int(os.getenv('PHASE3_NUM_WORKERS', '0'))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def valid_gaze(value: object) -> bool:
    return str(value).strip().lower() in {'true', '1', '1.0'}


def image_tensor(image: Image.Image, size: int, brightness: float, contrast: float) -> torch.Tensor:
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    if brightness != 1.0:
        image = ImageEnhance.Brightness(image).enhance(brightness)
    if contrast != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast)
    array = np.asarray(image, dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2, 0, 1).div_(127.5).sub_(1.0)


def gaze_crop(image: Image.Image, x: float, y: float) -> Image.Image:
    width, height = image.size
    side = max(8, int(min(width, height) * 0.45))
    side = min(side, width, height)
    cx, cy = x * width, y * height
    left = int(min(max(cx - side / 2, 0), width - side))
    top = int(min(max(cy - side / 2, 0), height - side))
    return image.crop((left, top, left + side, top + side))


class ScaffoldThreeModalDataset(Dataset):
    """One item is one clip; no Phase 2 text workbook is opened."""

    def __init__(self, root: Path, split: str, training: bool):
        self.root = Path(root) / split
        self.training = training
        self.samples: list[tuple[str, str]] = []
        self._cache: dict[int, list[tuple[Image.Image, Image.Image, Image.Image, float, float, bool]]] = {}
        for action in CLASSES:
            base = self.root / action / 'ego'
            for folder in sorted(base.glob('ego_*')):
                if folder.is_dir():
                    self.samples.append((action, folder.name[4:]))
        if not self.samples:
            raise FileNotFoundError(f'No clips found under {self.root}')

    def __len__(self) -> int:
        return len(self.samples)

    def _frame_indices(self, n: int) -> list[int]:
        bins = np.array_split(np.arange(n), min(n, MAX_FRAMES))
        if self.training:
            return [int(np.random.choice(part)) for part in bins]
        return [int(part[len(part) // 2]) for part in bins]

    def _load_clip(self, index: int) -> list[tuple[Image.Image, Image.Image, Image.Image, float, float, bool]]:
        action, sid = self.samples[index]
        base = self.root / action
        ego_dir = base / 'ego' / f'ego_{sid}'
        exo_dir = base / 'exo' / f'exo_{sid}'
        ego_files = sorted(ego_dir.glob('frame_*.jpg'))
        exo_names = {p.name for p in exo_dir.glob('frame_*.jpg')}
        if not ego_files or {p.name for p in ego_files} != exo_names:
            raise ValueError(f'Ego/exo frame mismatch: {sid}')
        gaze_path = base / 'attention' / f'attention_{sid}.csv'
        gaze = pd.read_csv(gaze_path).set_index('frame', verify_integrity=True)
        if set(gaze.index) != {p.name for p in ego_files}:
            raise ValueError(f'Attention frame mismatch: {sid}')
        cached = []
        for ego_path in ego_files:
            with Image.open(ego_path) as image:
                ego = image.convert('RGB')
            with Image.open(exo_dir / ego_path.name) as image:
                exo = image.convert('RGB')
            width, height = ego.size
            row = gaze.loc[ego_path.name]
            gx = pd.to_numeric(row['gaze x [px]'], errors='coerce')
            gy = pd.to_numeric(row['gaze y [px]'], errors='coerce')
            good = bool(valid_gaze(row['gaze_valid']) and np.isfinite(gx) and np.isfinite(gy)
                        and 0 <= gx < width and 0 <= gy < height)
            x, y = (float(gx) / width, float(gy) / height) if good else (0.5, 0.5)
            focus = gaze_crop(ego, x, y)
            cached.append((ego.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                           exo.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                           focus.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                           x, y, good))
        return cached

    def __getitem__(self, index: int) -> dict:
        action, sid = self.samples[index]
        if index not in self._cache:
            self._cache[index] = self._load_clip(index)
        cached = self._cache[index]
        flip = self.training and random.random() < 0.5
        brightness = random.uniform(0.85, 1.15) if self.training else 1.0
        contrast = random.uniform(0.85, 1.15) if self.training else 1.0
        ego_frames, exo_frames, focus_frames, gaze_features = [], [], [], []
        for frame_index in self._frame_indices(len(cached)):
            ego, exo, focus, x, y, good = cached[frame_index]
            if flip:
                ego, exo = ImageOps.mirror(ego), ImageOps.mirror(exo)
                focus = ImageOps.mirror(focus)
                x = 1.0 - x
            ego_frames.append(image_tensor(ego, IMAGE_SIZE, brightness, contrast))
            exo_frames.append(image_tensor(exo, IMAGE_SIZE, brightness, contrast))
            focus_frames.append(image_tensor(focus, IMAGE_SIZE, brightness, contrast))
            gaze_features.append([x if good else 0.0, y if good else 0.0, float(good)])
        return {
            'ego': torch.stack(ego_frames),
            'exo': torch.stack(exo_frames),
            'focus': torch.stack(focus_frames),
            'gaze': torch.tensor(gaze_features, dtype=torch.float32),
            'length': len(ego_frames),
            'label': LABELS[action],
            'sample_id': sid,
        }


def collate_clips(items: list[dict]) -> dict:
    batch_size = len(items)
    max_length = max(item['length'] for item in items)
    images = {key: torch.zeros(batch_size, max_length, 3, IMAGE_SIZE, IMAGE_SIZE)
              for key in ('ego', 'exo', 'focus')}
    gaze = torch.zeros(batch_size, max_length, 3)
    for i, item in enumerate(items):
        n = item['length']
        for key in images:
            images[key][i, :n] = item[key]
        gaze[i, :n] = item['gaze']
    return {
        **images, 'gaze': gaze,
        'lengths': torch.tensor([item['length'] for item in items], dtype=torch.long),
        'labels': torch.tensor([item['label'] for item in items], dtype=torch.long),
        'sample_ids': [item['sample_id'] for item in items],
    }


class FrameCNN(nn.Module):
    def __init__(self):
        super().__init__()
        if CNN_CONVS_PER_BLOCK not in (2, 3):
            raise ValueError('PHASE3_CNN_CONVS_PER_BLOCK must be 2 or 3')
        blocks = []
        in_channels = 3
        for out_channels in (16, 32, 64, 128):
            for _ in range(CNN_CONVS_PER_BLOCK):
                blocks.extend([
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            blocks.append(nn.MaxPool2d(2))
            in_channels = out_channels
        self.layers = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


class CNNRNN(nn.Module):
    def __init__(self):
        super().__init__()
        if CNN_STREAMS not in (1, 2):
            raise ValueError('PHASE3_CNN_STREAMS must be 1 or 2')
        self.frame_cnn = FrameCNN()
        self.exo_cnn = FrameCNN() if CNN_STREAMS == 2 else None
        self.fusion = nn.Sequential(nn.Linear(128 * 3 + 3, 128), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.RNN(input_size=128, hidden_size=64, batch_first=True, nonlinearity='tanh')
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.35), nn.Linear(64, len(CLASSES)))

    def forward(self, batch: dict) -> torch.Tensor:
        b, t = batch['ego'].shape[:2]
        frame_mask = torch.arange(t, device=batch['ego'].device)[None, :] < batch['lengths'].to(batch['ego'].device)[:, None]
        if self.exo_cnn is None:
            frames = torch.stack([batch['ego'], batch['exo'], batch['focus']], dim=2)
            valid = frame_mask[:, :, None].expand(b, t, 3).reshape(-1)
            flat_frames = frames.reshape(b * t * 3, 3, IMAGE_SIZE, IMAGE_SIZE)
            encoded = self.frame_cnn(flat_frames[valid])
            flat_features = torch.zeros(b * t * 3, 128, device=frames.device, dtype=encoded.dtype)
            flat_features[valid] = encoded
            features = flat_features.reshape(b, t, 3 * 128)
        else:
            ego_focus = torch.stack([batch['ego'], batch['focus']], dim=2)
            ego_valid = frame_mask[:, :, None].expand(b, t, 2).reshape(-1)
            ego_encoded = self.frame_cnn(ego_focus.reshape(b * t * 2, 3, IMAGE_SIZE, IMAGE_SIZE)[ego_valid])
            ego_features = torch.zeros(b * t * 2, 128, device=ego_focus.device, dtype=ego_encoded.dtype)
            ego_features[ego_valid] = ego_encoded
            ego_features = ego_features.reshape(b, t, 2, 128)
            exo_valid = frame_mask.reshape(-1)
            exo_encoded = self.exo_cnn(batch['exo'].reshape(b * t, 3, IMAGE_SIZE, IMAGE_SIZE)[exo_valid])
            exo_features = torch.zeros(b * t, 128, device=ego_focus.device, dtype=exo_encoded.dtype)
            exo_features[exo_valid] = exo_encoded
            features = torch.cat([ego_features[:, :, 0], exo_features.reshape(b, t, 128),
                                  ego_features[:, :, 1]], dim=-1)
        fused = self.fusion(torch.cat([features, batch['gaze']], dim=-1))
        packed = pack_padded_sequence(fused, batch['lengths'].cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.classifier(hidden[-1])


def split_train_validation(dataset: ScaffoldThreeModalDataset) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {i: [] for i in range(len(CLASSES))}
    for index, (action, _) in enumerate(dataset.samples):
        by_class[LABELS[action]].append(index)
    rng = random.Random(SEED)
    train_indices, val_indices = [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        val_count = max(1, round(len(indices) * 0.2))
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])
    return sorted(train_indices), sorted(val_indices)


def make_loader(dataset: Dataset, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, collate_fn=collate_clips,
                      pin_memory=torch.cuda.is_available(), persistent_workers=NUM_WORKERS > 0)


def to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def classification_metrics(true: list[int], pred: list[int]) -> dict:
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for y, p in zip(true, pred):
        cm[y, p] += 1
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        'accuracy': float(tp.sum() / max(cm.sum(), 1)),
        'macro_precision': float(precision.mean()),
        'macro_recall': float(recall.mean()),
        'macro_f1': float(f1.mean()),
        'per_class_precision': precision.tolist(),
        'per_class_recall': recall.tolist(),
        'per_class_f1': f1.tolist(),
        'confusion_matrix': cm.tolist(),
    }


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              optimizer: torch.optim.Optimizer | None, device: torch.device) -> tuple[float, dict, list[dict]]:
    training = optimizer is not None
    model.train(training)
    total_loss, count = 0.0, 0
    true, pred, rows = [], [], []
    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(batch)
            loss = criterion(logits, batch['labels'])
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        predictions = logits.detach().argmax(dim=1).cpu().tolist()
        labels = batch['labels'].cpu().tolist()
        true.extend(labels)
        pred.extend(predictions)
        rows.extend({'sample_id': sid, 'true': CLASSES[y], 'predicted': CLASSES[p]}
                    for sid, y, p in zip(batch['sample_ids'], labels, predictions))
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count, classification_metrics(true, pred), rows


def smoke() -> None:
    dataset = ScaffoldThreeModalDataset(DATA_ROOT, 'train', training=False)
    batch = collate_clips([dataset[0], dataset[1]])
    model = CNNRNN()
    logits = model(batch)
    loss = nn.CrossEntropyLoss()(logits, batch['labels'])
    loss.backward()
    print('Smoke test passed', flush=True)
    print('Sample IDs:', batch['sample_ids'], flush=True)
    print('Shapes:', {key: tuple(batch[key].shape) for key in ('ego', 'exo', 'focus', 'gaze')}, flush=True)
    print('Logits:', tuple(logits.shape), 'trainable parameters:', sum(p.numel() for p in model.parameters()), flush=True)


def synthetic_smoke() -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch = {
        key: torch.randn(2, 3, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        for key in ('ego', 'exo', 'focus')
    }
    batch['gaze'] = torch.rand(2, 3, 3, device=device)
    batch['lengths'] = torch.tensor([3, 1])
    batch['labels'] = torch.tensor([0, 1], device=device)
    model = CNNRNN().to(device)
    logits = model(batch)
    loss = nn.CrossEntropyLoss()(logits, batch['labels'])
    loss.backward()
    print('Synthetic architecture check passed on', device, flush=True)
    print('Logits:', tuple(logits.shape), 'trainable parameters:', sum(p.numel() for p in model.parameters()), flush=True)


def train() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('GPU is required for training; create a GPU Colab session first')
    dataset = ScaffoldThreeModalDataset(DATA_ROOT, 'train', training=True)
    validation = ScaffoldThreeModalDataset(DATA_ROOT, 'train', training=False)
    train_indices, val_indices = split_train_validation(dataset)
    if {sid for _, sid in dataset.samples} & {sid for _, sid in ScaffoldThreeModalDataset(DATA_ROOT, 'test', False).samples}:
        raise ValueError('Train/test clip ID overlap')
    print(f'Train: {len(train_indices)} clips; validation: {len(val_indices)} clips', flush=True)
    print('Train labels:', dict(Counter(dataset.samples[i][0] for i in train_indices)), flush=True)
    train_loader = make_loader(Subset(dataset, train_indices), shuffle=True)
    val_loader = make_loader(Subset(validation, val_indices), shuffle=False)
    device = torch.device('cuda')
    model = CNNRNN().to(device)
    print('GPU:', torch.cuda.get_device_name(0), 'parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    counts = Counter(dataset.samples[i][0] for i in train_indices)
    weights = torch.tensor([1.0 / np.sqrt(counts[c]) for c in CLASSES], dtype=torch.float32, device=device)
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1, stale = -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_metrics, _ = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, _ = run_epoch(model, val_loader, criterion, None, device)
        scheduler.step()
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
               'train_accuracy': train_metrics['accuracy'], 'val_accuracy': val_metrics['accuracy'],
               'train_macro_f1': train_metrics['macro_f1'], 'val_macro_f1': val_metrics['macro_f1']}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_metrics['macro_f1'] > best_f1 + 1e-6:
            best_f1, stale = val_metrics['macro_f1'], 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'seed': SEED,
                        'classes': CLASSES, 'train_indices': train_indices,
                        'val_indices': val_indices, 'val_metrics': val_metrics,
                        'config': {'image_size': IMAGE_SIZE, 'max_frames': MAX_FRAMES,
                                   'cnn_convs_per_block': CNN_CONVS_PER_BLOCK,
                                   'cnn_streams': CNN_STREAMS,
                                   'batch_size': BATCH_SIZE}}, OUTPUT_DIR / 'best_model.pt')
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f'Early stopping after epoch {epoch}', flush=True)
                break
    with (OUTPUT_DIR / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print('Best validation macro F1:', best_f1, flush=True)
    print('Saved checkpoint and history to', OUTPUT_DIR, flush=True)


def evaluate() -> None:
    checkpoint = torch.load(OUTPUT_DIR / 'best_model.pt', map_location='cpu', weights_only=False)
    if tuple(checkpoint['classes']) != CLASSES:
        raise ValueError('Checkpoint class order differs')
    if checkpoint['config']['image_size'] != IMAGE_SIZE or checkpoint['config']['max_frames'] != MAX_FRAMES:
        raise ValueError('Evaluation image size or frame count differs from training')
    if checkpoint['config'].get('cnn_convs_per_block', 2) != CNN_CONVS_PER_BLOCK:
        raise ValueError('Evaluation CNN depth differs from training')
    if checkpoint['config'].get('cnn_streams', 1) != CNN_STREAMS:
        raise ValueError('Evaluation CNN stream count differs from training')
    dataset = ScaffoldThreeModalDataset(DATA_ROOT, 'test', training=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNNRNN().to(device)
    model.load_state_dict(checkpoint['model'])
    criterion = nn.CrossEntropyLoss()
    loss, metrics, rows = run_epoch(model, make_loader(dataset, shuffle=False), criterion, None, device)
    metrics.update({'loss': loss, 'n_test_clips': len(dataset), 'checkpoint_epoch': checkpoint['epoch'],
                    'evaluated_at_utc': datetime.now(timezone.utc).isoformat()})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'test_metrics.json').write_text(json.dumps(metrics, indent=2))
    with (OUTPUT_DIR / 'test_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['sample_id', 'true', 'predicted'])
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    matrix = np.array(metrics['confusion_matrix'])
    ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(len(CLASSES)), [name.replace('_', ' ') for name in CLASSES], rotation=60, ha='right')
    ax.set_yticks(range(len(CLASSES)), [name.replace('_', ' ') for name in CLASSES])
    ax.set(xlabel='Predicted action', ylabel='True action', title='Clip-level test confusion matrix')
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'test_confusion_matrix.png', dpi=180)
    plt.close(fig)
    print(json.dumps(metrics, indent=2), flush=True)
    print('Misclassified clips:', sum(row['true'] != row['predicted'] for row in rows), flush=True)


def main() -> None:
    set_seed(SEED)
    print('Mode:', MODE, 'data root:', DATA_ROOT, 'output:', OUTPUT_DIR, flush=True)
    if MODE == 'synthetic':
        synthetic_smoke()
    elif MODE == 'smoke':
        smoke()
    elif MODE == 'train':
        train()
    elif MODE == 'evaluate':
        evaluate()
    else:
        raise ValueError(f'Unknown PHASE3_MODE: {MODE}')


if __name__ == '__main__':
    main()
