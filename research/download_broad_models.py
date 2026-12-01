"""Download pinned official checkpoints/source and verify every executable/weight."""

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from broad_encoders import ROOT, REFERENCE, verify
from pretrained_audio import verify_reference


def download(url, path, expected=None):
    if path.exists() and (expected is None or hashlib.sha256(path.read_bytes()).hexdigest() == expected): return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    subprocess.run(['curl', '-fLsS', '--retry', '3', '--max-time', '900', url, '-o', str(partial)], check=True)
    if expected and hashlib.sha256(partial.read_bytes()).hexdigest() != expected: raise ValueError('Download checksum mismatch')
    partial.replace(path)


def main():
    verify_reference(download=True)
    refs = json.loads(REFERENCE.read_text())
    for name, ref in refs.items():
        folder = ROOT / 'research/data/pretrained' / ('panns' if name == 'panns10' else name)
        for file, record in ref['files'].items():
            path = folder / file
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']: continue
            if name == 'mert95':
                url = f"https://huggingface.co/{ref['repository']}/resolve/{ref['revision']}/{file}"
            elif name == 'panns10': url = ref['checkpoint_url']
            elif file.endswith('.pt'):
                archive = folder / 'checkpoint.zip'
                download(ref['checkpoint_url'], archive)
                with zipfile.ZipFile(archive) as zipped:
                    matches = [item for item in zipped.namelist() if Path(item).name == file]
                    if len(matches) != 1: raise ValueError('Ambiguous official checkpoint archive')
                    path.write_bytes(zipped.read(matches[0]))
                if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']: raise ValueError('Checkpoint checksum mismatch')
                continue
            else:
                relative = 'clmr/models/' + file if file.endswith('.py') else file
                url = f"https://raw.githubusercontent.com/{ref['repository']}/{ref['revision']}/{relative}"
            download(url, path, record['sha256'])
        verify(name)
        print('Verified', name, flush=True)


if __name__ == '__main__': main()
