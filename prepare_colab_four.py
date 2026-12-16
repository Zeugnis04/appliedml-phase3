"""Extract the uploaded four-modality dataset on the Colab VM."""

from pathlib import Path
import subprocess

parts = sorted(Path('/content').glob('appliedml4m.part.*'))
if len(parts) != 120:
    raise RuntimeError(f'Expected 120 uploaded parts, found {len(parts)}')
root = Path('/content/4256_dataset_split')
root.mkdir(exist_ok=True)
subprocess.run('cat /content/appliedml4m.part.* | tar -xf - -C /content/4256_dataset_split',
               shell=True, check=True)
files = [p for p in root.rglob('*') if p.is_file() and not p.name.startswith('._')]
print('Extracted files:', len(files), 'bytes:', sum(p.stat().st_size for p in files), flush=True)
