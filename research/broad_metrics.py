"""Identical-gallery retrieval metrics and paired artist-group uncertainty."""

import numpy as np

from audio_ml import normalized, ranking_scores


def summarize(measurements):
    genres = sorted({r['genre'] for r in measurements})
    by_genre = {g: {key: float(np.mean([r[key] for r in measurements if r['genre'] == g]))
                    for key in ('ap_at_10', 'precision_at_10', 'family_overlap_at_10')}
                for g in genres}
    for g in genres:
        by_genre[g]['queries'] = sum(r['genre'] == g for r in measurements)
    return {'queries': len(measurements),
            'map_at_10': float(np.mean([r['ap_at_10'] for r in measurements])),
            'precision_at_10': float(np.mean([r['precision_at_10'] for r in measurements])),
            'family_overlap_at_10': float(np.mean([r['family_overlap_at_10'] for r in measurements])),
            'macro_map_at_10': float(np.mean([s['ap_at_10'] for s in by_genre.values()])),
            'macro_precision_at_10': float(np.mean([s['precision_at_10'] for s in by_genre.values()])),
            'per_genre': by_genre}


def evaluate(gallery_vectors, query_vectors, gallery, queries, random=False):
    if len(gallery) < 10 or len(gallery) != len(gallery_vectors) or len(queries) != len(query_vectors):
        raise ValueError('Evaluation needs aligned vectors and at least ten gallery songs')
    if {r['id'] for r in gallery} & {r['id'] for r in queries}:
        raise ValueError('Queries must be disjoint from the gallery')
    scores = normalized(query_vectors) @ normalized(gallery_vectors).T
    rng, measurements = np.random.default_rng(42), []
    labels = np.array([r['sampling_genre'] for r in gallery])
    for i, query in enumerate(queries):
        order = rng.permutation(len(gallery)) if random else np.argsort(-scores[i], kind='stable')
        relevance = labels == query['sampling_genre']
        if not relevance.any(): raise ValueError('A query has no relevant gallery songs')
        p10, ap10 = ranking_scores(relevance[order], int(relevance.sum()), 10)
        families = set(query.get('genre_families', [query['sampling_genre']]))
        overlap = np.mean([bool(families & set(gallery[j].get('genre_families', [gallery[j]['sampling_genre']]))) for j in order[:10]])
        measurements.append({'id': query['id'], 'artist_group': query['split_group'],
                             'genre': query['sampling_genre'], 'precision_at_10': p10,
                             'ap_at_10': ap10, 'family_overlap_at_10': float(overlap)})
    return summarize(measurements), measurements


def paired_interval(candidate, incumbent, repetitions=2000):
    if [r['id'] for r in candidate] != [r['id'] for r in incumbent]:
        raise ValueError('Paired bootstrap requires the same queries in the same order')
    groups = sorted({r['artist_group'] for r in candidate})
    indices = {g: np.array([i for i, r in enumerate(candidate) if r['artist_group'] == g]) for g in groups}
    genres = np.array([r['genre'] for r in candidate])
    differences = {key: np.array([a[key] - b[key] for a, b in zip(candidate, incumbent)])
                   for key in ('ap_at_10', 'precision_at_10')}
    output = {key: [] for key in ('macro_map_at_10', 'precision_at_10')}
    rng = np.random.default_rng(2026)
    for _ in range(repetitions):
        chosen = np.concatenate([indices[g] for g in rng.choice(groups, len(groups), replace=True)])
        output['macro_map_at_10'].append(float(np.mean([differences['ap_at_10'][chosen][genres[chosen] == g].mean() for g in set(genres[chosen])])))
        output['precision_at_10'].append(float(differences['precision_at_10'][chosen].mean()))
    return {key: {'difference': (summarize(candidate)[key] - summarize(incumbent)[key]),
                  'ci95': np.quantile(values, [.025, .975]).tolist()}
            for key, values in output.items()}
