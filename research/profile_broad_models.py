"""Small CPU latency measurement for the local-demo presentation, no scoring."""

import json
from pathlib import Path
import statistics
import time

import torch

from audio_ml import read_audio
from broad_encoders import ROOT, benchmark_rows, embed_paths, load
from demo_engine import DemoEngine


def main():
    torch.set_num_threads(2)
    paths = [Path(r['resolved_audio_path']) for r in benchmark_rows() if r['split'] == 'train'][:3]
    results = {'device': 'cpu', 'torch_threads': 2, 'songs': 3, 'crops_per_song': 3,
               'note': 'Warm one-song calls on three existing training clips. Includes file read/resampling for frozen references; existing-model timings include acoustic extraction but samples are predecoded. Excludes model loading. Small hardware-specific sample, not a throughput guarantee.', 'models': {}}
    for name in ('mert95', 'clmr', 'panns10', 'panns6_native'):
        begun = time.perf_counter()
        model = load(name)
        load_seconds = time.perf_counter() - begun
        embed_paths(model, paths[:1], name)
        times = []
        for path in paths:
            begun = time.perf_counter()
            embed_paths(model, [path], name)
            times.append(time.perf_counter() - begun)
        results['models'][name] = {'warm_seconds': times, 'median_seconds': statistics.median(times), 'load_seconds': load_seconds}
        print('Latency', name, statistics.median(times), flush=True)
        del model
    engine = DemoEngine()
    samples = [read_audio(path) for path in paths]
    for name in ('baseline', 'cnn', 'context_scratch', 'context_distilled', 'improved'):
        engine.encode(samples[0], name)
        times = []
        for sample in samples:
            begun = time.perf_counter()
            engine.encode(sample, name)
            times.append(time.perf_counter() - begun)
        results['models'][name] = {'warm_seconds': times, 'median_seconds': statistics.median(times)}
        print('Latency', name, statistics.median(times), flush=True)
    path = ROOT / 'research/data/broad_cache/latency.json'
    path.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__': main()
