"""Export the selected validation confusion matrix stored in each checkpoint.

This reads checkpoint metadata only; it does not access the test set or dataset files.
Run in a PyTorch environment after placing one or more checkpoints in /content.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


CHECKPOINTS = {
    'shared_cnn_8': Path('/content/val_shared_cnn_8.pt'),
    'shared_cnn_16': Path('/content/val_shared_cnn_16.pt'),
    'deeper_cnn_8': Path('/content/val_deeper_cnn_8.pt'),
    'two_stream_8': Path('/content/val_two_stream_8.pt'),
    'ego_exo_mocap_8': Path('/content/phase3_ego_exo_mocap_8/best_model.pt'),
    'four_modal_8': Path('/content/phase3_four_modal_8/best_model.pt'),
    'groupval_a': Path('/content/phase3_participant_holdout/best_model.pt'),
    'groupval_b': Path('/content/phase3_groupval_b/best_model.pt'),
    'groupval_c': Path('/content/phase3_groupval_c/best_model.pt'),
}
CHECKPOINTS = {name: path for name, path in CHECKPOINTS.items() if path.exists()}
OUTPUT = Path('/content/phase3_validation_matrices')


def main() -> None:
    if not CHECKPOINTS:
        raise FileNotFoundError('No validation checkpoints found in /content')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for name, path in CHECKPOINTS.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        metrics = checkpoint['val_metrics']
        matrix = np.asarray(metrics['confusion_matrix'], dtype=int)
        classes = list(checkpoint['classes'])
        if matrix.shape != (len(classes), len(classes)) or matrix.sum() != len(checkpoint['val_indices']):
            raise ValueError(f'Invalid validation matrix in {path}')
        loaded[name] = {
            'matrix': matrix,
            'classes': classes,
            'checkpoint_epoch': checkpoint['epoch'],
            'val_clips': len(checkpoint['val_indices']),
            'config': checkpoint['config'],
            'metrics': metrics,
        }

    max_count = max(int(item['matrix'].max()) for item in loaded.values())
    for name, item in loaded.items():
        matrix = item['matrix']
        metrics = item['metrics']
        classes = [label.replace('_', ' ') for label in item['classes']]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max_count)
        ax.set_xticks(range(len(classes)), classes, rotation=55, ha='right')
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel='Predicted action', ylabel='True action',
               title=f'Validation confusion matrix: {name.replace("_", " ")}')
        for row in range(len(classes)):
            for col in range(len(classes)):
                ax.text(col, row, str(matrix[row, col]), ha='center', va='center',
                        color='white' if matrix[row, col] > max_count / 2 else 'black')
        fig.tight_layout()
        fig.savefig(OUTPUT / f'{name}_confusion_matrix.png', dpi=180)
        plt.close(fig)
        artifact = {key: value for key, value in item.items() if key != 'matrix'}
        artifact['metrics'] = metrics
        (OUTPUT / f'{name}_validation_metrics.json').write_text(json.dumps(artifact, indent=2))
        print(name, 'epoch', item['checkpoint_epoch'], 'accuracy', metrics['accuracy'],
              'macro_f1', metrics['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
