"""Bundle validation-only ResNet artifacts for one Colab CLI download."""

import csv
import json
import tarfile
from pathlib import Path

root = Path('/content/phase3_pretrained_resnet18')
bundle = Path('/content/phase3_pretrained_resnet18_results.tar.gz')
summary = {}
with tarfile.open(bundle, 'w:gz') as archive:
    for split in ('random', 'group_a', 'group_b', 'group_c'):
        folder = root / split
        history = list(csv.DictReader((folder / 'history.csv').open()))
        best = max(history, key=lambda row: float(row['val_macro_f1']))
        summary[split] = {'best_epoch': int(best['epoch']),
                          'train_accuracy_at_best': float(best['train_accuracy']),
                          'train_macro_f1_at_best': float(best['train_macro_f1']),
                          'val_accuracy': float(best['val_accuracy']),
                          'val_macro_f1': float(best['val_macro_f1']),
                          'stop_epoch': int(history[-1]['epoch'])}
        for name in ('history.csv', 'best_head.pt'):
            archive.add(folder / name, arcname=f'{split}/{name}')
print(json.dumps(summary, indent=2), flush=True)
print('Bundle:', bundle, bundle.stat().st_size, 'bytes', flush=True)
