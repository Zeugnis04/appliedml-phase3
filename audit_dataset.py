"""Audit the provided Phase 3 dataset without using Phase 2 text annotations."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


ROOT = Path('/content/appliedml_phase3/4256_dataset_split')
OUT = Path('/content/appliedml_phase3/output')
CLASSES = (
    'install_caster_wheel', 'erect_scaffold_frames', 'install_cross_braces',
    'install_platform_planks', 'remove_platform_planks', 'remove_cross_braces',
    'dismantle_scaffold_frames', 'remove_caster_wheels',
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    tiles = []
    for split in ('train', 'test'):
        for action in CLASSES:
            base = ROOT / split / action
            for ego_dir in sorted((base / 'ego').glob('ego_*')):
                sid = ego_dir.name[4:]
                ego = sorted(ego_dir.glob('frame_*.jpg'))
                exo_dir = base / 'exo' / ('exo_' + sid)
                exo = sorted(exo_dir.glob('frame_*.jpg'))
                gaze_path = base / 'attention' / f'attention_{sid}.csv'
                mocap_path = base / 'mocap' / f'mocap_{sid}.csv'
                gaze = pd.read_csv(gaze_path)
                mocap = pd.read_csv(mocap_path)
                names = {p.name for p in ego}
                aligned = names == {p.name for p in exo} == set(gaze['frame']) == set(mocap['sample_frame'])
                gaze_valid = gaze['gaze_valid'].astype(str).str.lower().isin(['true', '1', '1.0']).mean()
                record = dict(split=split, action=action, sample_id=sid,
                              frames=len(ego), aligned=bool(aligned),
                              gaze_valid_fraction=float(gaze_valid),
                              mocap_rows=len(mocap),
                              markers_per_frame=len(mocap) / max(len(ego), 1))
                records.append(record)
                if split == 'train' and not any(t[0] == action for t in tiles) and ego and exo:
                    tiles.append((action, ego[len(ego)//2], exo[len(exo)//2]))
    df = pd.DataFrame(records)
    print('clips:', len(df), 'by split:', df.groupby('split').size().to_dict(), flush=True)
    print('class counts:\n', df.groupby(['split', 'action']).size().to_string(), flush=True)
    print('frame lengths:', df.groupby('split')['frames'].describe().to_string(), flush=True)
    print('aligned:', df['aligned'].value_counts().to_dict(), flush=True)
    print('gaze validity:', df.groupby('split')['gaze_valid_fraction'].describe().to_string(), flush=True)
    print('markers/frame:', df.groupby('split')['markers_per_frame'].describe().to_string(), flush=True)
    train_ids = set(df.loc[df.split == 'train', 'sample_id'])
    test_ids = set(df.loc[df.split == 'test', 'sample_id'])
    print('duplicate train/test clip IDs:', len(train_ids & test_ids), flush=True)
    df.to_csv(OUT / 'dataset_audit.csv', index=False)
    sheet = Image.new('RGB', (640, 8 * 210), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (action, ego_path, exo_path) in enumerate(tiles):
        draw.text((5, i*210+2), action, fill='black')
        for j, path in enumerate((ego_path, exo_path)):
            with Image.open(path) as im:
                thumb = ImageOps.contain(im.convert('RGB'), (310, 180))
                sheet.paste(thumb, (j*320, i*210+25))
    sheet.save(OUT / 'representative_frames.jpg', quality=85)
    print('saved audit and contact sheet', flush=True)


if __name__ == '__main__':
    main()
