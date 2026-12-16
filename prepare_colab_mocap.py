"""Reassemble uploaded dataset parts on the Colab VM."""

from pathlib import Path
import subprocess

parts = sorted(Path('/content').glob('appliedml3m.part.*'))
if len(parts) != 119:
    raise RuntimeError(f'Expected 119 uploaded parts; found {len(parts)}')
root = Path('/content/4256_dataset_split')
root.mkdir(exist_ok=True)
command = 'cat /content/appliedml3m.part.* | tar -xf - -C /content/4256_dataset_split'
subprocess.run(command, shell=True, check=True)
files = [p for p in root.rglob('*') if p.is_file() and not p.name.startswith('._')]
print('Extracted files:', len(files), 'bytes:', sum(p.stat().st_size for p in files), flush=True)
