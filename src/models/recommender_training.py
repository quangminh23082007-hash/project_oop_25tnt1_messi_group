"""Fresh BPR/TextBPR training with validation-selected portable CPU exports.

The process owns one visible GPU. A two-GPU scheduler may run independent
model processes concurrently by setting CUDA_VISIBLE_DEVICES separately.
"""
from __future__ import annotations

import copy
from numbers import Integral, Real
import math
import os
from pathlib import Path

import numpy as np

from src.contracts.exceptions import ConfigurationError
from ._array.data import PreparedData, write_json
from ._array.evaluation import evaluate
from .lightgcn_training import audit_prepared, _discard_old_checkpoint


def _runtime_provenance(device, k, max_users, seed):
    requested = str(device)
    visible_mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    physical_token = None
    if requested == 'cuda' or requested.startswith('cuda:'):
        logical_index = 0 if ':' not in requested else int(requested.rsplit(':', 1)[1])
        tokens = None if visible_mask is None else [part.strip() for part in visible_mask.split(',')]
        physical_token = str(logical_index) if tokens is None else (
            tokens[logical_index] if 0 <= logical_index < len(tokens) else None)
    return {
        'requested_device': requested,
        'cuda_visible_devices': visible_mask,
        'physical_gpu_token': physical_token,
        'gpu_assignment': 'one isolated visible GPU per independent model-training job',
        'validation_k': int(k), 'validation_max_users': int(max_users),
        'validation_seed': int(seed),
        'train_scope': 'all eligible positive pairs in the prepared TRAIN array',
    }


def _install_full_export(staging, destination):
    """Move only our freshly generated bundle files into this new output."""
    staging, destination = staging.resolve(), destination.resolve()
    if staging.parent != destination or staging.name != '_full_export':
        raise RuntimeError('Full export staging directory is outside this run')
    for name in ('model_info.json', 'weights.npz'):
        source, target = staging / name, destination / name
        if source.resolve().parent != staging or target.resolve().parent != destination:
            raise RuntimeError('Full export path is outside this run')
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite existing export: {target}')
        source.replace(target)
    staging.rmdir()


def train_recommender(data_dir, out, *, model_kind='bpr', features_dir=None,
                      device='cuda:0', factors=64, learning_rate=.001, reg=.01,
                      text_reg=.001, epochs=30, patience=5, batch_size=1024,
                      k=10, eval_max_users=2000, seed=42):
    """Fit a new model; never modify the input dataset or an existing model run.

    At most two successful best-validation compact checkpoints are retained.
    Checkpoints support CPU inference, not optimizer-state training resumption.
    A failed fit preserves completed checkpoints/logs and produces no final
    validation report claiming success.
    """
    from ._array.models import BPRMatrixFactorization, TextBPRMatrixFactorization, PopularityRecommender
    from ._array.service import save_bundle
    from ._array.text_features import load_text_features
    from ._array.torch_training import fit_torch

    if model_kind not in ('bpr', 'text-bpr'):
        raise ConfigurationError('model_kind must be bpr or text-bpr')
    if (model_kind == 'text-bpr') != (features_dir is not None):
        raise ConfigurationError('TextBPR requires --features; plain BPR must not receive features')
    for value, name, minimum in ((k, 'k', 1), (eval_max_users, 'eval_max_users', 0),
                                 (batch_size, 'batch_size', 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ConfigurationError(f'{name} must be an integer >= {minimum}')
    for value, name, strictly_positive in ((learning_rate, 'learning_rate', True),
                                           (reg, 'reg', False), (text_reg, 'text_reg', False)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0 or strictly_positive and value == 0):
            raise ConfigurationError(f'{name} must be finite and valid')
    destination = Path(out).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ConfigurationError('Training output must be a new or empty folder; preserve earlier runs')
    params = dict(factors=factors, learning_rate=float(learning_rate), reg=float(reg),
                  epochs=epochs, patience=patience, seed=seed)
    model = (TextBPRMatrixFactorization(**params, text_reg=float(text_reg))
             if model_kind == 'text-bpr' else BPRMatrixFactorization(**params))
    data = PreparedData.load(data_dir)
    audit = audit_prepared(data, factors)
    features = feature_info = None
    if model_kind == 'text-bpr':
        features, feature_info = load_text_features(data_dir, features_dir)
    model.feature_info = feature_info
    popularity = PopularityRecommender().fit(data.arrays['train'], data.n_users, data.n_items)
    if data.report.get('config',{}).get('coverage_policy')=='all_users':
        model.personalized_users=np.zeros(data.n_users,dtype=bool)
        model.personalized_users[np.unique(data.arrays['train'][:,0])]=True
        model.cold_start_counts=popularity.counts
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / 'data_audit.json', audit)
    validate_args = dict(k=int(k), max_users=int(eval_max_users), seed=int(seed))
    best_value, validation_calls = -math.inf, 0
    checkpoints = []
    provenance = _runtime_provenance(device, k, eval_max_users, seed)

    def validate(candidate):
        nonlocal best_value, validation_calls
        validation_calls += 1
        metrics = evaluate(candidate, data.arrays['validation'], data.arrays['train_seen'], **validate_args)
        value = metrics[f'ndcg@{k}']
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Validation NDCG must be a finite real number in [0,1]')
        value = float(value)
        if value > best_value + 1e-12:
            snapshot = copy.copy(candidate)
            snapshot.best_epoch = validation_calls
            snapshot.feature_info = feature_info
            snapshot.training_info = dict(getattr(candidate, 'training_info', {}) or {}, **provenance,
                checkpoint_policy='best validation; compact CPU inference export')
            folder = destination / 'checkpoints' / f'epoch_{validation_calls:04d}'
            save_bundle(folder, snapshot, popularity, data, compact=True)
            write_json(folder / 'validation.json', {
                'model': model_kind, 'best_epoch': validation_calls,
                'selection_split': 'validation', 'validation': metrics,
                'data_fingerprint': data.report['fingerprint'],
            })
            checkpoints.append(folder)
            write_json(destination / 'best_checkpoint.json', {
                'path': str(folder.relative_to(destination)), 'best_epoch': validation_calls,
                'selection_split': 'validation', 'validation': metrics,
                'data_fingerprint': data.report['fingerprint'],
            })
            if len(checkpoints) > 2:
                _discard_old_checkpoint(checkpoints.pop(0), destination)
            best_value = value
        return value

    try:
        fit_torch(model, data.arrays['train'], data.n_users, data.n_items,
                  observed=data.arrays['train_seen'], item_features=features,
                  device=device, batch_size=int(batch_size), validation_score=validate, verbose=True)
        model.feature_info = feature_info
        model.training_info.update(**provenance, data_audit=audit)
        result = {
            'model': model_kind, 'best_epoch': model.best_epoch,
            'selection_split': 'validation', 'data_fingerprint': data.report['fingerprint'],
            'validation': evaluate(model, data.arrays['validation'], data.arrays['train_seen'], **validate_args),
            'popularity_validation': evaluate(popularity, data.arrays['validation'], data.arrays['train_seen'], **validate_args),
            'training_info': model.training_info,
            'note': 'Fresh training on all eligible TRAIN positives; test remains held back.',
        }
        save_bundle(destination / 'cpu', model, popularity, data, compact=True)
        if data.report.get('config',{}).get('coverage_policy')=='all_users':
            for name in ('model_info.json','weights.npz'):
                os.link(destination/'cpu'/name,destination/name)
            for folder in checkpoints:
                _discard_old_checkpoint(folder,destination)
            write_json(destination/'best_checkpoint.json',dict(path='cpu',best_epoch=model.best_epoch,
                selection_split='validation',validation=result['validation']))
        else:
            save_bundle(destination / '_full_export', model, popularity, data, compact=False)
            _install_full_export(destination / '_full_export', destination)
        write_json(destination / 'validation.json', result)
        return result
    except BaseException:
        model._is_fitted = False
        raise
