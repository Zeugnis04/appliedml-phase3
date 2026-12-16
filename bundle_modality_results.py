"""Bundle validation-only modality experiments and their confusion matrices."""

import csv
import json
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

root = Path('/content/phase3_modality_combinations')
summary = {}
for checkpoint_path in sorted(root.glob('*/*/best_model.pt')):
    folder = checkpoint_path.parent
    history = list(csv.DictReader((folder / 'history.csv').open()))
    if len(history) < 2:
        continue
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    metrics = checkpoint['val_metrics']
    matrix = np.asarray(metrics['confusion_matrix'], dtype=int)
    assert matrix.shape == (8, 8) and matrix.sum() == len(checkpoint['val_indices'])
    best = max(history, key=lambda row: float(row['val_macro_f1']))
    assert int(best['epoch']) == checkpoint['epoch']
    key = f'{checkpoint["combo"]}/{checkpoint["split"]}'
    summary[key] = {'best_epoch': checkpoint['epoch'], 'stop_epoch': int(history[-1]['epoch']),
                    'fit_clips': len(checkpoint['train_indices']),
                    'val_clips': len(checkpoint['val_indices']),
                    'train_macro_f1_at_best': float(best['train_macro_f1']),
                    'val_accuracy': metrics['accuracy'], 'val_macro_f1': metrics['macro_f1']}
    labels = [name.replace('_', ' ') for name in checkpoint['classes']]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(8), labels, rotation=55, ha='right')
    ax.set_yticks(range(8), labels)
    ax.set(xlabel='Predicted action', ylabel='True action', title=f'Validation: {key}')
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] >= 7 else 'black')
    fig.tight_layout()
    fig.savefig(folder / 'validation_confusion_matrix.png', dpi=150)
    plt.close(fig)
    (folder / 'validation_metrics.json').write_text(json.dumps({
        'combo': checkpoint['combo'], 'split': checkpoint['split'],
        'epoch': checkpoint['epoch'], 'metrics': metrics,
        'classes': checkpoint['classes'],
    }, indent=2))

bundle = Path('/content/phase3_modality_combinations.tar.gz')
with tarfile.open(bundle, 'w:gz') as archive:
    for file in root.rglob('*'):
        if file.is_file() and file.parent.name in ('random', 'group_a', 'group_b', 'group_c'):
            key = f'{file.parent.parent.name}/{file.parent.name}'
            if key in summary:
                archive.add(file, arcname=str(file.relative_to(root)))
print(json.dumps(summary, indent=2), flush=True)
print('Bundle', bundle, bundle.stat().st_size, 'bytes', flush=True)
