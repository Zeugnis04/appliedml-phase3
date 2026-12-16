"""Extract uploaded ego, exo, and attention data for grouped validation."""

from pathlib import Path
import subprocess

parts = sorted(Path('/content').glob('appliedmlgv.part.*'))
if len(parts) != 119:
    raise RuntimeError(f'Expected 119 parts; found {len(parts)}')
root = Path('/content/4256_dataset_split')
root.mkdir(exist_ok=True)
subprocess.run('cat /content/appliedmlgv.part.* | tar -xf - -C /content/4256_dataset_split',
               shell=True, check=True)
files = [p for p in root.rglob('*') if p.is_file() and not p.name.startswith('._')]
print('Extracted files:', len(files), 'bytes:', sum(p.stat().st_size for p in files), flush=True)
