"""Cache new-cohort vectors for the existing models without scoring any labels."""

import json
from pathlib import Path

import numpy as np
import torch

from audio_ml import dataset_rows, extract_features, read_audio
from broad_encoders import ROOT, benchmark_rows
from demo_engine import DemoEngine


def prepare():
    torch.set_num_threads(4)
    rows = benchmark_rows()
    audit = rows[905:]
    folder = ROOT / 'research/data/broad_cache'
    folder.mkdir(exist_ok=True)
    path = folder / 'references.npz'
    if path.exists():
        with np.load(path) as cache:
            if cache['ids'].tolist() != [r['id'] for r in rows]: raise ValueError('Reference cache order differs')
        print('Matching existing reference cache', flush=True)
        return
    engine = DemoEngine()
    originals = dataset_rows(ROOT / 'research/data/music4all')
    features = np.load(ROOT / 'research/data/model_cache/features.npy')
    keep = [i for i, r in enumerate(originals) if r['split'] != 'test']
    fresh = {name: [] for name in ('features', 'baseline', 'cnn', 'pretrained', 'improved', 'context_scratch', 'context_distilled')}
    for i, row in enumerate(audit):
        samples = read_audio(Path(row['resolved_audio_path']))
        fresh['features'].append(extract_features(samples))
        for name in fresh:
            if name != 'features': fresh[name].append(engine.encode(samples, name)[0])
        if i % 20 == 0: print(f'Existing model references: {i+1}/{len(audit)}', flush=True)
    combined = {'features': np.concatenate([features[keep], np.stack(fresh['features'])])}
    for name in fresh:
        if name != 'features': combined[name] = np.concatenate([engine.models[name]['vectors'], np.stack(fresh[name])])
    np.savez(path, ids=np.array([r['id'] for r in rows]), **combined)
    print('Saved aligned existing-model references', flush=True)


if __name__ == '__main__': prepare()
