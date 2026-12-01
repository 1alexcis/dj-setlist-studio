"""Verify the saved audit, excluded songs, provenance and live-model encoding."""

import hashlib
import json
from pathlib import Path

import numpy as np

from audio_ml import read_audio
from broad_encoders import ROOT, benchmark_rows
from broad_metrics import summarize
from demo_engine import DemoEngine


def check():
    report = ROOT / json.loads((ROOT / 'research/results/broad_latest.json').read_text())['report']
    metrics = json.loads((report / 'metrics.json').read_text())
    selection = json.loads((report / 'selection.json').read_text())
    if hashlib.sha256((report / 'selection.json').read_bytes()).hexdigest() != metrics['selection_sha256']:
        raise ValueError('Selection manifest hash differs')
    for name, expected in selection['source_sha256'].items():
        if hashlib.sha256((ROOT / 'research' / name).read_bytes()).hexdigest() != expected: raise ValueError('Frozen benchmark code differs')
    rows = benchmark_rows()
    expected_ids = [r['id'] for r in rows if r['split'] == 'audit']
    measurements = json.loads((report / 'per_query.json').read_text())
    for name, results in measurements.items():
        if [r['id'] for r in results] != expected_ids: raise ValueError('Audit queries differ')
        aggregate = summarize(results)
        if aggregate != metrics['fresh_audit'][name]: raise ValueError('Saved score does not match per-query measurements')
    engine = DemoEngine()
    if any(r['split'] not in ('train', 'validation') for r in engine.rows): raise ValueError('Audit/test song entered demo')
    similarities = {}
    for name in ('benchmark', 'genre_metric'):
        similarities[name] = []
        for i in (0, 57, 401):
            row = engine.rows[i]
            path = Path(row['resolved_audio_path'])
            inferred = engine.encode(read_audio(path), name, source_path=path)[0]
            cached = engine.models[name]['vectors'][i]
            similarity = float(inferred @ cached)
            if similarity < .999: raise ValueError(f'Live model differs from cached representation: {name}: {similarity}')
            similarities[name].append(similarity)
    result = {'status': 'passed', 'audit_queries': len(expected_ids), 'scored_variants': len(measurements),
              'cv_configurations': len(selection['cross_validation']), 'selection_frozen_before_audit': selection['frozen_utc'] < metrics['audit_opened_utc'],
              'all_per_query_aggregates_verified': True, 'original_test_and_audit_excluded_from_demo': True,
              'live_vs_cached_cosines': similarities, 'default_demo_model': engine.default_model}
    if not result['selection_frozen_before_audit']: raise ValueError('Audit preceded selection')
    (report / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': check()
