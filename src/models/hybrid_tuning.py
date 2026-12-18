"""Select a BPR/content blend on VALIDATION only, preserving the original split."""
from __future__ import annotations

import hashlib
import math
from numbers import Integral, Real
from pathlib import Path
import sys
import time

import numpy as np

from src.contracts.exceptions import ConfigurationError, DataValidationError
from ._array.data import PreparedData, file_sha256
from ._array.evaluation import ranking_metrics, top_k
from ._array.models import pair_sets
from .content_features import checked_prepared_model
from .hybrid import HybridRecommender


def tune_content_weight(data_dir, model_dir, content_dir, *, weights=(0, .1, .25, .5, .75, 1),
                        k=10, max_users=2000, seed=42, progress=False):
    """Compare all weights on the identical fixed users and full eligible catalog.

    Each user's BPR and content vectors are computed once per grid. Validation
    observations never enter their content profile. Test targets never contribute to weight selection.
    """
    for value, name, minimum in ((k, 'k', 1), (max_users, 'max_users', 0), (seed, 'seed', 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ConfigurationError(f'{name} must be an integer >= {minimum}')
    weights = tuple(weights)
    if (not weights or any(isinstance(w, bool) or not isinstance(w, Real)
            or not math.isfinite(w) or not 0 <= w <= 1 for w in weights)):
        raise ConfigurationError('weights must contain finite numbers in [0,1]')
    weights = tuple(sorted(set(float(w) for w in weights) | {0.0}))
    data = PreparedData.load(data_dir)
    checked_prepared_model(data, model_dir)
    model = HybridRecommender.load(model_dir, content_dir, content_weight=0)
    if not np.array_equal(model._content.positive_pairs, data.arrays['train']):
        raise DataValidationError('Sidecar profiles must exactly match the original positive TRAIN pairs')
    targets = data.arrays['validation']
    if not len(targets):
        raise DataValidationError('No eligible positive validation targets')
    users = np.unique(targets[:, 0])
    eligible_count = len(users)
    if max_users and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    truth = pair_sets(targets[np.isin(targets[:, 0], users)])
    seen = data.arrays['train_seen']
    exclusions = pair_sets(seen[np.isin(seen[:, 0], users)])
    grid = [[] for _ in weights]
    popularity = []
    started = time.perf_counter()
    for count, user in enumerate(users, 1):
        excluded = exclusions.get(int(user), set())
        relevant = truth[int(user)]
        if relevant.intersection(excluded):
            raise DataValidationError('A validation target overlaps excluded training history')
        vectors = model.score_weight_grid_for_user(int(user), weights, excluded)
        for values, scores in zip(grid, vectors):
            values.append(ranking_metrics(top_k(scores, int(k), excluded), relevant, int(k)))
        popularity.append(ranking_metrics(top_k(model._popularity.counts, int(k), excluded), relevant, int(k)))
        if progress and (count == 1 or count % 100 == 0 or count == len(users)):
            print(f'Validation users: {count}/{len(users)} ({time.perf_counter()-started:.1f}s)',
                  file=sys.stderr, flush=True)
    def summarize(values):
        recall, ndcg = np.mean(values, axis=0)
        return {f'recall@{k}': float(recall), f'ndcg@{k}': float(ndcg)}
    trials = [dict(content_weight=w, **summarize(values)) for w, values in zip(weights, grid)]
    best = max(trials, key=lambda row: (row[f'ndcg@{k}'], row[f'recall@{k}'], -row['content_weight']))
    return {
        'format_version': 1, 'selection_split': 'validation',
        'data_fingerprint': data.report['fingerprint'],
        'base_weights_sha256': file_sha256(Path(model_dir) / 'weights.npz'),
        'content_sha256': file_sha256(Path(content_dir) / 'content.npz'),
        'selected_content_weight': best['content_weight'],
        'primary_metric': f'ndcg@{k}', 'k': int(k), 'seed': int(seed),
        'evaluated_users': len(users), 'eligible_users': eligible_count,
        'evaluated_user_indices_sha256': hashlib.sha256(
            np.asarray(users, dtype='<i8').tobytes()).hexdigest(),
        'candidate_catalog_size': data.n_items,
        'candidate_policy': 'all original train items minus all observed TRAIN history',
        'profile_policy': 'positive TRAIN only; no validation/test profiles or review text',
        'calibration': 'average-rank percentiles over history-eligible items; exact BPR at weight0',
        'trials': trials, 'popularity_validation': summarize(popularity),
        'selection_rule': 'highest validation NDCG, then Recall, then lower content weight',
        'elapsed_seconds': time.perf_counter()-started,
        'note': 'Validation selection only, not a final test result or a guarantee of improvement.',
    }
