"""Create a compact, deterministic training-only cache for the ResNet experiment.

The input is the previously verified local mirror of the supplied Drive dataset.
Only the train split is read. Eight midpoint frames per clip preserve the same
temporal bins used by the original validation loader.
"""

from __future__ import annotations

import csv
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(os.getenv('PHASE3_DATA_ROOT', '/content/drive/MyDrive/AppliedMLFinalProject/4256_dataset_split'))
OUT = Path(os.getenv('PHASE3_CACHE_TAR', '/tmp/phase3_resnet_train_cache.tar.gz'))
IMAGE_SIZE = 128
MAX_FRAMES = 8
CLASSES = (
    'install_caster_wheel', 'erect_scaffold_frames', 'install_cross_braces',
    'install_platform_planks', 'remove_platform_planks', 'remove_cross_braces',
    'dismantle_scaffold_frames', 'remove_caster_wheels',
)


def midpoint_indices(n: int) -> list[int]:
    k = min(n, MAX_FRAMES)
    q, r = divmod(n, k)
    start, selected = 0, []
    for i in range(k):
        size = q + (i < r)
        selected.append(start + size // 2)
        start += size
    return selected


def put_image(tar: tarfile.TarFile, name: str, image: Image.Image) -> None:
    stream = io.BytesIO()
    image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).save(
        stream, format='JPEG', quality=90, subsampling=0)
    data = stream.getvalue()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def put_json(tar: tarfile.TarFile, name: str, value: object) -> None:
    data = json.dumps(value, separators=(',', ':')).encode()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def main() -> None:
    samples = []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT, 'w:gz', compresslevel=1) as tar:
        for action in CLASSES:
            base = ROOT / 'train' / action
            for ego_dir in sorted((base / 'ego').glob('ego_*')):
                if not ego_dir.is_dir():
                    continue
                sid = ego_dir.name[4:]
                exo_dir = base / 'exo' / f'exo_{sid}'
                ego_files = sorted(ego_dir.glob('frame_*.jpg'))
                gaze_path = base / 'attention' / f'attention_{sid}.csv'
                with gaze_path.open(newline='') as stream:
                    gaze = {row['frame']: row for row in csv.DictReader(stream)}
                assert ego_files and {p.name for p in ego_files} == set(gaze)
                assert {p.name for p in ego_files} == {p.name for p in exo_dir.glob('frame_*.jpg')}
                mocap = pd.read_csv(base / 'mocap' / f'mocap_{sid}.csv',
                                    usecols=['sample_frame', 'x', 'y', 'z', 'source'])
                assert set(mocap['sample_frame']) == {p.name for p in ego_files}
                clouds = dict(tuple(mocap.groupby('sample_frame', sort=False)))
                frames = []
                sample_index = len(samples)
                start_centroid = previous_centroid = None
                for j, source_index in enumerate(midpoint_indices(len(ego_files))):
                    ego_path = ego_files[source_index]
                    row = gaze[ego_path.name]
                    with Image.open(ego_path) as image:
                        ego = image.convert('RGB')
                    with Image.open(exo_dir / ego_path.name) as image:
                        exo = image.convert('RGB')
                    width, height = ego.size
                    try:
                        gx, gy = float(row['gaze x [px]']), float(row['gaze y [px]'])
                        valid = (row['gaze_valid'].strip().lower() in {'true', '1', '1.0'}
                                 and 0 <= gx < width and 0 <= gy < height)
                    except (ValueError, TypeError):
                        valid = False
                    x, y = (gx / width, gy / height) if valid else (0.5, 0.5)
                    side = max(8, int(min(width, height) * 0.45))
                    side = min(side, width, height)
                    left = int(min(max(x * width - side / 2, 0), width - side))
                    top = int(min(max(y * height - side / 2, 0), height - side))
                    focus = ego.crop((left, top, left + side, top + side))
                    stem = f'images/{sample_index:03d}/{j:02d}'
                    for suffix, image in [('ego', ego), ('exo', exo), ('focus', focus)]:
                        put_image(tar, f'{stem}_{suffix}.jpg', image)
                    cloud = clouds[ego_path.name]
                    xyz = cloud[['x', 'y', 'z']].to_numpy(dtype=np.float32)
                    xyz = xyz[np.isfinite(xyz).all(axis=1)]
                    assert len(xyz) > 0
                    centroid = xyz.mean(axis=0)
                    if start_centroid is None:
                        start_centroid = previous_centroid = centroid
                    mocap_features = np.concatenate((
                        (centroid - start_centroid) / 1000.,
                        xyz.std(axis=0) / 1000., np.ptp(xyz, axis=0) / 1000.,
                        (centroid - previous_centroid) / 1000.,
                        [min(len(xyz) / 64., 1.), float((cloud['source'] == 'observed').mean())],
                    )).astype(np.float32)
                    previous_centroid = centroid
                    frames.append({'gaze': [x if valid else 0., y if valid else 0., float(valid)],
                                   'mocap': mocap_features.tolist(),
                                   'source_frame': ego_path.name})
                samples.append({'action': action, 'sample_id': sid, 'frames': frames})
        assert len(samples) == 208, len(samples)
        put_json(tar, 'metadata.json', {'image_size': IMAGE_SIZE, 'max_frames': MAX_FRAMES,
                                        'classes': CLASSES, 'samples': samples,
                                        'source': 'supplied 4256_dataset_split/train only'})
    print('Wrote', OUT, OUT.stat().st_size, 'bytes;', len(samples), 'training clips')


if __name__ == '__main__':
    main()
