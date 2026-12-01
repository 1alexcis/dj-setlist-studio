"""Two-stage model comparison: freeze grouped-CV choices, then open a fresh audit.

Run --select first. Run --audit only after selection.json has been written.
No fresh-audit score influences the candidate selection.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from audio_ml import normalized, manifest_digest, dataset_rows
from broad_encoders import ROOT, benchmark_rows
from broad_metrics import evaluate, paired_interval
from broad_transforms import RetrievalTransform
from representations import fuse


PROTOCOL = ROOT / 'research/manifests/broad_benchmark_protocol_v1.json'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_data():
    rows = benchmark_rows()
    folder = ROOT / 'research/data/broad_cache'
    with np.load(folder / 'references.npz', allow_pickle=False) as ref:
        if ref['ids'].tolist() != [r['id'] for r in rows]: raise ValueError('References misaligned')
        arrays = {key: ref[key].copy() for key in ref.files if key != 'ids'}
    for name in ('mert95', 'clmr', 'panns10', 'panns6_native'):
        stamp = json.loads((folder / f'{name}.json').read_text())
        if stamp['done'] != len(rows) or stamp['stamp']['ids'] != [r['id'] for r in rows]:
            raise ValueError(f'Incomplete or misaligned cache: {name}')
        if (stamp['stamp']['source_sha256'] != digest(ROOT / 'research/broad_encoders.py')
                or stamp['stamp']['references_sha256'] != digest(ROOT / 'research/broad_model_references.json')
                or stamp['stamp']['sha256'] != [r['audio_sha256'] for r in rows]):
            raise ValueError(f'Cache provenance differs: {name}')
        value = np.load(folder / f'{name}.npy', mmap_mode='r')
        if not np.isfinite(value).all(): raise ValueError(f'Nonfinite cached representation: {name}')
        if name == 'mert95':
            for layer in (6, 9, 12): arrays[f'mert_layer{layer}'] = value[:, layer].copy()
            arrays['mert_mean'] = normalized(value[:, 1:13].mean(axis=1))
        else: arrays[name] = np.asarray(value)
    return rows, arrays


def vectorize(spec, arrays, fit_indices, labels, destination=None):
    """Fit exclusively on fit_indices; transform all rows without their labels."""
    kind = spec.get('type', 'single')
    if kind == 'current':
        teacher = RetrievalTransform('centered').fit(arrays['pretrained'][fit_indices])
        feature = RetrievalTransform('raw', True).fit(arrays['features'][fit_indices])
        if destination:
            teacher.save(destination / 'current_teacher.npz')
            feature.save(destination / 'current_features.npz')
        return fuse(teacher.transform(arrays['pretrained']), feature.transform(arrays['features']), .5)
    if kind == 'fusion':
        music = vectorize(spec['music'], arrays, fit_indices, labels, destination)
        current = vectorize({'type': 'current'}, arrays, fit_indices, labels, destination)
        return fuse(music, current, spec['weight'])
    rep = spec['representation']
    learner = RetrievalTransform(spec['transform'], rep == 'features').fit(arrays[rep][fit_indices], labels)
    if destination: learner.save(destination / 'music_transform.npz')
    return learner.transform(arrays[rep])


def select():
    if (ROOT / 'research/data/fresh_audit_v1/audit_consumed.json').exists():
        raise ValueError('This audit has already been consumed. Read the frozen report; new tuning requires a new cohort.')
    rows, arrays = load_data()
    training = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    labels = np.array([rows[i]['sampling_genre'] for i in training])
    groups = np.array([rows[i]['split_group'] for i in training])
    folds = [(training[a], training[b]) for a, b in StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(training, labels, groups)]
    for gallery, query in folds:
        if {rows[i]['split_group'] for i in gallery} & {rows[i]['split_group'] for i in query}: raise ValueError('Artist leakage')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_broad')
    folder = ROOT / 'research/runs' / run_id
    folder.mkdir(parents=True)
    candidates = {'current': {'type': 'current'},
                  'features': {'representation': 'features', 'transform': 'raw'}}
    representations = ['panns6_native', 'panns10', 'clmr', 'mert_layer6', 'mert_layer9', 'mert_layer12', 'mert_mean']
    for rep in representations:
        for transform in ('raw', 'centered', 'white64'):
            candidates[f'{rep}_{transform}'] = {'representation': rep, 'transform': transform}
    scores = {}
    def compare(name, spec):
        begun, results = time.perf_counter(), []
        for gallery, query in folds:
            vectors = vectorize(spec, arrays, gallery, np.array([rows[i]['sampling_genre'] for i in gallery]))
            result, _ = evaluate(vectors[gallery], vectors[query], [rows[i] for i in gallery], [rows[i] for i in query])
            results.append(result)
        scores[name] = {'macro_map_at_10': float(np.mean([r['macro_map_at_10'] for r in results])),
                        'precision_at_10': float(np.mean([r['precision_at_10'] for r in results])),
                        'folds': results, 'fit_and_score_seconds': time.perf_counter() - begun}
        print(f"CV {name}: macro mAP@10={scores[name]['macro_map_at_10']:.4f}", flush=True)
    with threadpool_limits(limits=4):
        for name, spec in candidates.items(): compare(name, spec)
        best_music = max([n for n in candidates if n not in ('current', 'features')], key=lambda n: scores[n]['macro_map_at_10'])
        music_spec = candidates[best_music]
        for weight in (.25, .5, .75):
            name = f'fusion_music_{weight}'
            candidates[name] = {'type': 'fusion', 'music': music_spec, 'weight': weight}
            compare(name, candidates[name])
        unsupervised = max(candidates, key=lambda n: scores[n]['macro_map_at_10'])
        supervised = []
        for transform in ('lda', 'nca'):
            name = f'supervised_{transform}'
            candidates[name] = {'representation': music_spec['representation'], 'transform': transform}
            compare(name, candidates[name])
            supervised.append(name)
        supervised_winner = max(supervised, key=lambda n: scores[n]['macro_map_at_10'])
        chosen = {'unsupervised': unsupervised, 'supervised': supervised_winner, 'best_standalone_music': best_music}
        # Saved before the audit command ever computes a new-cohort score.
        selection = {'run_id': run_id, 'frozen_utc': datetime.now(timezone.utc).isoformat(),
                     'source_sha256': {name: digest(ROOT / 'research' / name) for name in ('benchmark_broad_models.py', 'broad_transforms.py', 'broad_metrics.py', 'broad_encoders.py', 'prepare_broad_references.py', 'audio_ml.py', 'pretrained_audio.py', 'contrastive.py', 'context_encoder.py')},
                     'software': {package: __import__('importlib.metadata', fromlist=['version']).version(package) for package in ('numpy', 'scipy', 'scikit-learn', 'torch', 'transformers', 'torchlibrosa')},
                     'extraction_records': {name: json.loads((ROOT / f'research/data/broad_cache/{name}.json').read_text()) for name in ('mert95', 'clmr', 'panns10', 'panns6_native')},
                     'protocol_sha256': digest(PROTOCOL), 'reference_sha256': digest(ROOT / 'research/broad_model_references.json'),
                     'original_manifest_sha256': manifest_digest(dataset_rows(ROOT / 'research/data/music4all')),
                     'fresh_manifest_sha256': digest(ROOT / 'research/manifests/fresh_audit_v1.json'),
                     'candidates': candidates, 'cross_validation': scores, 'selected': chosen,
                     'folds': [{'fit_ids': [rows[i]['id'] for i in a], 'query_ids': [rows[i]['id'] for i in b]} for a, b in folds],
                     'audit_opened': False,
                     'selection_note': 'Mean of three fold macro-genre mAP@10 scores; 800 original training songs only. Grouped CV is model selection, not an unbiased final performance estimate.'}
        write(folder / 'selection.json', selection)
        for role, name in chosen.items():
            target = folder / role
            target.mkdir()
            values = vectorize(candidates[name], arrays, training, labels, target)
            np.save(target / 'vectors.npy', values)
        write(ROOT / 'research/runs/broad_pending.json', {'run': str(folder.relative_to(ROOT))})
        write(folder / 'config.json', {'manifest_sha256': selection['original_manifest_sha256'], 'test_evaluated': False,
                                      'selection_sha256': digest(folder / 'selection.json')})
    print('FROZEN SELECTION:', json.dumps(chosen), folder, flush=True)


def audit():
    folder = ROOT / json.loads((ROOT / 'research/runs/broad_pending.json').read_text())['run']
    selection = json.loads((folder / 'selection.json').read_text())
    config = json.loads((folder / 'config.json').read_text())
    if digest(folder / 'selection.json') != config['selection_sha256'] or digest(PROTOCOL) != selection['protocol_sha256']:
        raise ValueError('Frozen selection or protocol changed')
    if any(digest(ROOT / 'research' / name) != value for name, value in selection['source_sha256'].items()):
        raise ValueError('Benchmark code changed after model selection')
    if digest(ROOT / 'research/manifests/fresh_audit_v1.json') != selection['fresh_manifest_sha256']:
        raise ValueError('Fresh cohort changed after selection')
    if (folder / 'metrics.json').exists(): raise ValueError('Audit already consumed; inspect its report instead')
    rows, arrays = load_data()
    gallery = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    queries = np.array([i for i, r in enumerate(rows) if r['split'] == 'audit'])
    validation = np.array([i for i, r in enumerate(rows) if r['split'] == 'validation'])
    vectors = {key: arrays[key] for key in ('improved', 'baseline', 'cnn', 'context_scratch', 'context_distilled', 'pretrained')}
    for name in ('panns6_native', 'panns10', 'clmr'):
        vectors[name + '_raw'] = arrays[name]
    vectors['mert_layer12_raw'] = arrays['mert_layer12']
    for role in selection['selected']:
        vectors[role] = np.load(folder / role / 'vectors.npy')
    # Verify the refitted incumbent reproduces the actually served model.
    incumbent_refit = vectorize({'type': 'current'}, arrays, gallery, None)
    if not np.allclose(incumbent_refit[:905], arrays['improved'][:905], atol=2e-6):
        raise ValueError('Refitted current model differs from deployed vectors')
    metrics, per_query, development = {}, {}, {}
    with threadpool_limits(limits=4):
        for name, values in vectors.items():
            metrics[name], per_query[name] = evaluate(values[gallery], values[queries], [rows[i] for i in gallery], [rows[i] for i in queries])
            development[name], _ = evaluate(values[gallery], values[validation], [rows[i] for i in gallery], [rows[i] for i in validation])
            print(f"AUDIT {name}: macro mAP={metrics[name]['macro_map_at_10']:.4f}, P@10={metrics[name]['precision_at_10']:.4f}", flush=True)
        metrics['random'], per_query['random'] = evaluate(vectors['baseline'][gallery], vectors['baseline'][queries], [rows[i] for i in gallery], [rows[i] for i in queries], random=True)
    paired = paired_interval(per_query['unsupervised'], per_query['improved'])
    promoted = metrics['unsupervised']['macro_map_at_10'] > metrics['improved']['macro_map_at_10']
    result = {'run_id': folder.name, 'audit_opened_utc': datetime.now(timezone.utc).isoformat(),
              'selection_sha256': config['selection_sha256'], 'selected': selection['selected'],
              'fresh_audit': metrics, 'previous_validation_descriptive': development,
              'paired_selected_minus_current': paired, 'promoted': promoted,
              'promotion_note': 'Binary predeclared decision on the preselected unsupervised candidate only. This consumes the audit; no further tuning or winner switching is permitted on it.',
              'limitations': ['Genre-family retrieval is a proxy, not listener similarity accuracy.',
                              'External pretraining overlap is unknown, including MERT-v1 private training audio.',
                              'Lexical artist separation misses aliases; covers and near-duplicates are not fully resolved.',
                              'Genre quotas differ (country 12, others 30); macro averaging gives genres equal weight.',
                              'Same source mirror as development; not a cross-dataset generalization test.',
                              'PANNs-native and MERT retain source bandwidth beyond the old 16kHz cache; encoder and frontend effects are not isolated.']}
    write(folder / 'metrics.json', result)
    write(folder / 'per_query.json', per_query)
    write(ROOT / 'research/data/fresh_audit_v1/audit_consumed.json', {'run_id': folder.name, 'selection_sha256': config['selection_sha256'], 'opened_utc': result['audit_opened_utc']})
    np.savez(folder / 'retrieval_index.npz', ids=np.array([r['id'] for r in rows[:905]]), vectors=vectors['unsupervised'][:905])
    write(folder / 'selected_model.json', {'name': selection['selected']['unsupervised'], 'spec': selection['candidates'][selection['selected']['unsupervised']], 'promoted': promoted})
    report = ROOT / 'research/results' / folder.name
    report.mkdir(parents=True, exist_ok=True)
    for filename in ('selection.json', 'metrics.json', 'per_query.json', 'config.json', 'selected_model.json'):
        (report / filename).write_bytes((folder / filename).read_bytes())
    write(ROOT / 'research/runs/broad_latest.json', {'run': str(folder.relative_to(ROOT))})
    write(ROOT / 'research/results/broad_latest.json', {'report': str(report.relative_to(ROOT))})
    print('AUDIT COMPLETE:', report, 'promoted=', promoted, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument('--select', action='store_true')
    stage.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    select() if args.select else audit()
