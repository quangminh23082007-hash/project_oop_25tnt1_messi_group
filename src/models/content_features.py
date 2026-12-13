"""Build content vectors from the existing prepared catalog and train-review cache.

No interaction split or ID mapping is rebuilt. Numeric ratings, review counts,
helpfulness votes and validation/test review text are never content inputs.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
import re

import numpy as np

from src.contracts.exceptions import ConfigurationError, DataValidationError
from ._array.data import PreparedData, file_sha256
from ._array.text_features import load_text_features
from .hybrid import save_content_bundle


def _normalized(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-12)


def _labels(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        value = value.keys()  # Ignore tag vote counts.
    try:
        labels = list(value)
    except TypeError as exc:
        raise DataValidationError('Content labels must be strings or collections') from exc
    if any(not isinstance(v, str) for v in labels):
        raise DataValidationError('Content labels must contain strings')
    return [v for v in labels if v.strip()]


def catalog_features(catalog, item_ids, dimension=1024):
    """Stable hashed TF-IDF over existing categories/genres/tags/title/description."""
    if isinstance(dimension, bool) or not isinstance(dimension, Integral) or dimension < 32:
        raise ConfigurationError('metadata dimension must be an integer >= 32')
    if not isinstance(catalog, dict):
        raise DataValidationError('Prepared catalog must be a JSON object')
    documents = []
    for gid in item_ids:
        row = catalog.get(gid, {})
        if not isinstance(row, dict):
            raise DataValidationError(f'Invalid catalog entry: {gid}')
        tokens = []
        for field in ('categories', 'genres', 'tags'):
            for label in _labels(row.get(field)):
                label = ' '.join(label.casefold().split())
                tokens.append(('genre' if field in ('categories', 'genres') else field) + ':' + label)
        title = row.get('title', '')
        description = row.get('description', '')
        if not isinstance(title, str) or not isinstance(description, str):
            raise DataValidationError('Catalog title and description must be strings')
        if title != gid:
            tokens.extend('word:' + t for t in re.findall(r'[^\W_]+', title.casefold())[:32])
        tokens.extend('word:' + t for t in re.findall(r'[^\W_]+', description.casefold())[:512])
        # Duplicate aliases should not amplify the same game genre.
        tokens = list(dict.fromkeys(tokens))
        buckets = Counter(int.from_bytes(hashlib.blake2b(t.encode('utf-8'), digest_size=8).digest(), 'little')
                          % int(dimension) for t in tokens)
        documents.append(buckets)
    df = np.zeros(int(dimension), dtype=np.float64)
    for doc in documents:
        for bucket in doc:
            df[bucket] += 1
    idf = np.log((1 + len(item_ids)) / (1 + df)) + 1
    result = np.zeros((len(item_ids), int(dimension)), dtype=np.float32)
    for i, doc in enumerate(documents):
        for bucket, count in doc.items():
            result[i, bucket] = (1 + np.log(count)) * idf[bucket]
    return _normalized(result)


def checked_prepared_model(data, model_dir):
    info = json.loads((Path(model_dir) / 'model_info.json').read_text(encoding='utf-8'))
    if (info.get('data_fingerprint') != data.report['fingerprint']
            or info.get('user_ids') != data.user_ids or info.get('item_ids') != data.item_ids):
        raise DataValidationError('Prepared data and model must have identical original split and ID mapping')
    if info.get('model_type') not in ('BPRMatrixFactorization', 'TextBPRMatrixFactorization', 'LightGCNRecommender'):
        raise DataValidationError('Expected a BPR, TextBPR or LightGCN model bundle')
    return info


def build_content_sidecar(data_dir, model_dir, out, *, features_dir=None,
                          metadata_dimension=1024, review_weight=0.75):
    """Combine independently normalized metadata and review blocks on the old mapping.

    review_weight controls their squared-norm contribution. If one block is
    absent for a game, normalize the available block without inventing text.
    """
    if (isinstance(review_weight, bool) or not isinstance(review_weight, Real)
            or not np.isfinite(review_weight) or not 0 <= review_weight <= 1):
        raise ConfigurationError('review_weight must be between 0 and 1')
    if Path(out).exists() and (not Path(out).is_dir() or any(Path(out).iterdir())):
        raise DataValidationError('Content output must be a new or empty folder')
    data = PreparedData.load(data_dir)
    info = checked_prepared_model(data, model_dir)
    metadata = catalog_features(data.catalog, data.item_ids, metadata_dimension)
    review_info = None
    if features_dir is not None:
        reviews, review_info = load_text_features(data_dir, features_dir)
        reviews = _normalized(reviews)
        # Preserve intended weight when a block is missing from an individual row.
        meta_scale = np.full(data.n_items, np.sqrt(1-review_weight), dtype=np.float32)
        review_scale = np.full(data.n_items, np.sqrt(review_weight), dtype=np.float32)
        # If only one signal exists, retain it even at a blend endpoint.
        has_meta = np.linalg.norm(metadata, axis=1) > 1e-12
        has_review = np.linalg.norm(reviews, axis=1) > 1e-12
        meta_scale[has_meta & ~has_review] = 1
        review_scale[has_review & ~has_meta] = 1
        matrix = np.concatenate((meta_scale[:, None] * metadata,
                                 review_scale[:, None] * reviews), axis=1)
    else:
        matrix = metadata
    if not np.any(np.linalg.norm(matrix, axis=1) > 1e-12):
        raise DataValidationError('No usable content; supply existing catalog metadata or a training-review feature cache')
    provenance = {
        'builder': 'same-dataset-content-v1',
        'catalog_sha256': file_sha256(Path(data_dir) / 'catalog.json'),
        'metadata_encoder': 'blake2b64-hashed-tfidf-v1',
        'metadata_dimension': int(metadata_dimension),
        'metadata_fields': ['categories', 'genres', 'tags', 'title', 'description'],
        'metadata_scope': 'existing prepared catalog only; no aggregate ratings/counts',
        'review_weight': float(review_weight) if features_dir is not None else None,
        'review_feature_info': review_info,
        'base_weights_sha256': info.get('weights_sha256'),
        'profile_source': 'prepared dataset.npz train (explicit positive TRAIN pairs)',
    }
    return save_content_bundle(out, features=matrix, item_ids=data.item_ids,
                               data_fingerprint=data.report['fingerprint'],
                               positive_pairs=data.arrays['train'], n_users=data.n_users,
                               metadata=provenance)
