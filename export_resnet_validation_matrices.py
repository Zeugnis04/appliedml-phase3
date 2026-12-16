"""Export ResNet validation confusion matrices from saved checkpoints only."""

import json
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

root = Path('/content/phase3_pretrained_resnet18')
out = Path('/content/phase3_resnet_validation_matrices')
out.mkdir(exist_ok=True)
for split in ('random', 'group_a', 'group_b', 'group_c'):
    checkpoint = torch.load(root / split / 'best_head.pt', map_location='cpu', weights_only=False)
    metrics = checkpoint['val_metrics']
    matrix = np.asarray(metrics['confusion_matrix'], dtype=int)
    classes = checkpoint['classes']
    assert matrix.shape == (8, 8) and matrix.sum() == len(checkpoint['val_indices'])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(matrix, cmap='Blues')
    labels = [name.replace('_', ' ') for name in classes]
    ax.set_xticks(range(8), labels, rotation=55, ha='right')
    ax.set_yticks(range(8), labels)
    ax.set(xlabel='Predicted action', ylabel='True action',
           title=f'ResNet-18 validation: {split}')
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] >= 7 else 'black')
    fig.tight_layout()
    fig.savefig(out / f'{split}_confusion_matrix.png', dpi=180)
    plt.close(fig)
    (out / f'{split}_metrics.json').write_text(json.dumps({
        'split': split, 'epoch': checkpoint['epoch'],
        'validation_clips': len(checkpoint['val_indices']),
        'classes': classes, 'metrics': metrics,
        'backbone': checkpoint['backbone'],
    }, indent=2))
    print(split, 'accuracy', metrics['accuracy'], 'macro F1', metrics['macro_f1'], flush=True)

bundle = Path('/content/phase3_resnet_validation_matrices.tar.gz')
with tarfile.open(bundle, 'w:gz') as archive:
    for file in out.iterdir():
        archive.add(file, arcname=file.name)
print('Bundle', bundle, bundle.stat().st_size, flush=True)
