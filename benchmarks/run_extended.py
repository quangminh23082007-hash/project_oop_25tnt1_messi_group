"""Extended benchmark orchestration, config 2.0/2.1, Python 3.10+.

Install as benchmarks/run_extended.py and run from the repository root:
  python -B -m benchmarks.run_extended --config configs/benchmark_extended.json

Dependencies are loaded lazily. benchmarks.providers supplies:
  load_benchmark_source(kind, path)
  preflight_benchmark_provider(spec, context) -> ModelCapabilities (NO FIT)
  prepare_benchmark_provider(spec, context, *, feature_bundle=None)

Text variants additionally use benchmarks.feature_artifacts:
  preflight_variant_features(variant, context, *, artifact_store_root) -> None
  prepare_variant_features(variant, context, *, artifact_store_root)
      -> (ItemFeatureBundle | None, JSON metadata)
For pretrained, that helper audits an explicitly requested feature dependency;
it must return None and must never build/replace checkpoint features.

The runner never calls fit directly. The provider factory dispatches train vs
pretrained; every variant is preflighted before the first factory call. Models
are prepared, evaluated and released sequentially. A failed required variant
prevents a completed comparison report. There is no checkpoint/resume support.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import json
from math import ceil, isfinite
from numbers import Integral, Real
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from src.contracts.exceptions import ConfigurationError, DataValidationError, EmptyDatasetError, RecSysError
from src.contracts.extensions import (
    BenchmarkVariantSpec, CohortSpec, DatasetBundle, FeatureBuildSpec,
    ItemFeatureBundle, ModelCapabilities, ModelSpec, ReviewCapSpec,
    ReviewQualityConfig, canonical_sha256, to_jsonable,
)
from src.evaluation import (
    AUC, EvaluationProtocol, Evaluator, NDCGAtK, PrecisionAtK, RecallAtK,
    RankingEvaluationData, save_evaluation_reports,
)


ROOT = Path(__file__).resolve().parents[1]
__all__ = ['RunPlan', 'load_config', 'make_progress_reporter', 'run_extended', 'main']
_RANKING = {'recall': RecallAtK, 'ndcg': NDCGAtK, 'precision': PrecisionAtK}
_SCORE = {'auc': AUC}


def _emit(message):
    print(message, flush=True)


def _require(condition, message, error=ConfigurationError):
    if not condition:
        raise error(message)


def _integer(value, label, *, maximum=None):
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral) and value >= 0,
             f'{label} must be a nonnegative integer excluding bool.')
    _require(maximum is None or value <= maximum, f'{label} exceeds its supported range.')
    return int(value)


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), f'{label} must be nonblank text.')
    return value


def _object(value, label, *, required=(), optional=()):
    _require(isinstance(value, Mapping), f'{label} must be a JSON object.')
    _require(set(required).issubset(value) and set(value).issubset(set(required) | set(optional)),
             f'{label} has missing or unsupported fields; required={sorted(required)}, optional={sorted(optional)}.')
    return value


def _frozen(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _frozen(entry) for key, entry in value.items()})
    if isinstance(value, list):
        return tuple(_frozen(entry) for entry in value)
    return value


def _path(value, label):
    if not isinstance(value, Path):
        value = _text(value, label)
    result = Path(value).expanduser()
    return (result if result.is_absolute() else ROOT / result).resolve()


def _sha_file(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_object(pairs):
    values = {}
    for key, value in pairs:
        _require(key not in values, f'Duplicate JSON key: {key}.')
        values[key] = value
    return values


def _read_config(path):
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_json_object)
        json.dumps(config, allow_nan=False)
    except (UnicodeError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ConfigurationError(f'Cannot parse a finite JSON configuration: {path}.') from error
    _require(isinstance(config, dict), 'The configuration must be a JSON object.')
    return config, sha256(raw).hexdigest()


def _dto(kind, values, label):
    _require(isinstance(values, Mapping), f'{label} must be a JSON object.')
    _require(set(values).issubset({field.name for field in fields(kind)}), f'{label} has unsupported fields.')
    try:
        return kind(**dict(values))
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f'Invalid {label}: {error}') from error


def _feature_spec(value):
    if value is None:
        return None
    _object(value, 'feature_build', required=('quality', 'cap', 'encoder_name', 'encoder_revision', 'encoder_options'),
            optional=('aggregation',))
    return _dto(FeatureBuildSpec, {
        **value, 'quality': _dto(ReviewQualityConfig, value['quality'], 'feature_build.quality'),
        'cap': _dto(ReviewCapSpec, value['cap'], 'feature_build.cap'),
    }, 'feature_build')


def _model_spec(values):
    _object(values, 'model', required=('model_id', 'display_name', 'config_version', 'mode', 'parameters'),
            optional=('artifact_path',))
    model_id = _text(values['model_id'], 'model_id')
    model_id = 'text_bpr' if model_id == 'text-bpr' else model_id
    _require(re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', model_id) is not None, 'Invalid registered model_id.')
    name = _text(values['display_name'], 'display_name')
    _require(name == name.strip() and all(ord(char) >= 32 for char in name),
             'display_name must have no surrounding whitespace or control characters.')
    artifact = values.get('artifact_path')
    if artifact is not None:
        artifact = str(_path(artifact, 'artifact_path'))
    return _dto(ModelSpec, {**values, 'model_id': model_id, 'artifact_path': artifact}, 'model')


def _metric_ids(value, registry, label, *, required=False):
    _require(isinstance(value, list), f'{label} must be a list.')
    _require(not required or bool(value), f'{label} must not be empty.')
    _require(all(isinstance(name, str) and name in registry for name in value), f'{label} contains unsupported metric IDs.')
    _require(len(value) == len(set(value)), f'{label} must not repeat metric IDs.')
    return tuple(value)


@dataclass(frozen=True)
class RunPlan:
    config_path: Path
    config_sha256: str
    requested_config: Mapping
    schema_version: str
    run_name: str
    data_kind: str
    data_path: Path
    variants: tuple[BenchmarkVariantSpec, ...]
    protocol: EvaluationProtocol
    ranking_metric_ids: tuple[str, ...]
    score_metric_ids: tuple[str, ...]
    history_policy: str
    split: str
    max_users: int
    user_selection_seed: int
    cohort_spec: CohortSpec | None
    output_root: Path
    artifact_store_root: Path | None

    def resolved(self):
        return {
            'schema_version': 'resolved_benchmark_plan/1', 'input_schema_version': self.schema_version,
            'run_name': self.run_name, 'data': {'kind': self.data_kind, 'path': str(self.data_path)},
            'variants': to_jsonable(self.variants),
            'protocol': {**self.protocol.to_dict(), 'ranking_metrics': list(self.ranking_metric_ids),
                         'score_metrics': list(self.score_metric_ids), 'history_policy': self.history_policy,
                         'candidate_policy': 'full_train_catalog_minus_history',
                         'auc_negative_policy': 'catalog_complement'},
            'evaluation': {'split': self.split, 'max_users': self.max_users,
                           'user_selection_seed': self.user_selection_seed,
                           'cohort_boundaries': (list(self.cohort_spec.boundaries) if self.cohort_spec is not None else None)},
            'output_root': str(self.output_root),
            'artifact_store_root': str(self.artifact_store_root) if self.artifact_store_root is not None else None,
        }


def load_config(config_path, *, split=None, max_users=None, output_root=None) -> RunPlan:
    path = _path(config_path, 'config path')
    config, checksum = _read_config(path)
    _object(config, 'config', required=('schema_version', 'run_name', 'data', 'protocol', 'evaluation', 'output_root'),
            optional=('models', 'variants', 'artifact_store_root'))
    version = config['schema_version']
    _require(version in ('benchmark_config/2.0', 'benchmark_config/2.1'), 'Unsupported benchmark configuration schema.')
    entries_key = 'models' if version == 'benchmark_config/2.0' else 'variants'
    _require(entries_key in config and ('variants' if entries_key == 'models' else 'models') not in config,
             f'{version} requires {entries_key} and cannot mix models with variants.')
    name = config['run_name']
    _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', name) is not None,
             'run_name must be a safe name of at most 80 characters.')
    data = _object(config['data'], 'data', required=('kind', 'path'))
    _require(data['kind'] in ('legacy_prepared', 'native_bundle'), 'data.kind must be legacy_prepared or native_bundle.')
    data_path = _path(data['path'], 'data.path')
    raw_protocol = _object(config['protocol'], 'protocol', required=(
        'ks', 'ranking_metrics', 'score_metrics', 'history_policy', 'candidate_policy',
        'auc_negative_policy', 'empty_ground_truth_policy', 'cold_start_policy'),
        optional=('positive_threshold', 'exclude_seen'))
    _require(isinstance(raw_protocol['ks'], list), 'protocol.ks must be a list.')
    _require(raw_protocol['candidate_policy'] == 'full_train_catalog_minus_history', 'The benchmark requires the full catalog minus history.')
    _require(raw_protocol['auc_negative_policy'] == 'catalog_complement', 'Only catalog-complement AUC is supported.')
    _require(raw_protocol['empty_ground_truth_policy'] == 'skip' and raw_protocol['cold_start_policy'] == 'skip',
             'The strict benchmark profile requires empty/cold users to be skipped.')
    _require(raw_protocol.get('exclude_seen', True) is True, 'The strict benchmark requires exclude_seen=True.')
    protocol = EvaluationProtocol(ks=tuple(raw_protocol['ks']),
                                  positive_threshold=raw_protocol.get('positive_threshold', 1.0),
                                  exclude_seen=True, empty_ground_truth_policy='skip', cold_start_policy='skip')
    ranking_ids = _metric_ids(raw_protocol['ranking_metrics'], _RANKING, 'ranking_metrics', required=True)
    score_ids = _metric_ids(raw_protocol['score_metrics'], _SCORE, 'score_metrics')
    options = _object(config['evaluation'], 'evaluation', required=('split', 'max_users', 'user_selection_seed'),
                      optional=('cohort_boundaries',))
    _require(options['split'] in ('validation', 'test'), 'evaluation.split must be validation or test.')
    expected_history = 'train_only' if options['split'] == 'validation' else 'train_validation'
    _require(raw_protocol['history_policy'] == expected_history, f'{options["split"]} requires history_policy={expected_history}.')
    _integer(options['max_users'], 'max_users')
    seed = _integer(options['user_selection_seed'], 'user_selection_seed', maximum=2**32 - 1)
    effective_split = options['split'] if split is None else split
    _require(effective_split in ('validation', 'test'), 'split override must be validation or test.')
    effective_limit = _integer(options['max_users'] if max_users is None else max_users, 'max_users')
    boundaries = options.get('cohort_boundaries')
    _require(boundaries is None or isinstance(boundaries, list), 'cohort_boundaries must be a list or null.')
    cohort_spec = CohortSpec(tuple(boundaries)) if boundaries is not None else None
    store = config.get('artifact_store_root')
    store = _path(store, 'artifact_store_root') if store is not None else None
    raw_entries = config[entries_key]
    _require(isinstance(raw_entries, list) and bool(raw_entries), f'{entries_key} must be a nonempty list.')
    variants = []
    for index, entry in enumerate(raw_entries):
        if version == 'benchmark_config/2.0':
            variant = BenchmarkVariantSpec(f'model_{index:04d}', _model_spec(entry))
        else:
            entry = _object(entry, 'variant', required=('variant_id', 'model'), optional=('feature_build', 'feature_artifact_path'))
            variant_id = _text(entry['variant_id'], 'variant_id')
            _require(variant_id == variant_id.strip() and all(ord(c) >= 32 for c in variant_id), 'Invalid variant_id.')
            feature_path = entry.get('feature_artifact_path')
            variant = BenchmarkVariantSpec(
                variant_id, _model_spec(entry['model']), _feature_spec(entry.get('feature_build')),
                str(_path(feature_path, 'feature_artifact_path')) if feature_path is not None else None)
        if variant.feature_build is not None or variant.feature_artifact_path is not None:
            _require(data['kind'] == 'native_bundle', 'Quality/cap features require a native bundle with original reviews/evidence.')
            _require(store is not None, 'Feature operations require artifact_store_root.')
        if variant.feature_artifact_path is not None:
            _require(Path(variant.feature_artifact_path).is_relative_to(store), 'feature_artifact_path escapes artifact_store_root.')
        variants.append(variant)
    _require(len({v.variant_id for v in variants}) == len(variants), 'variant_id values must be unique.')
    _require(len({v.model.display_name for v in variants}) == len(variants), 'Model display names must be unique.')
    destination = _path(config['output_root'] if output_root is None else output_root, 'output_root')
    _require(not destination.exists() or destination.is_dir(), 'output_root must be a directory path.')
    return RunPlan(path, checksum, _frozen(config), version, name, data['kind'], data_path, tuple(variants), protocol,
                   ranking_ids, score_ids, 'train_only' if effective_split == 'validation' else 'train_validation',
                   effective_split, effective_limit, seed, cohort_spec, destination, store)


def _provider_api():
    try:
        module = import_module('benchmarks.providers')
    except ModuleNotFoundError as error:
        raise ConfigurationError('benchmarks/providers.py (step 13) and its source/model dependencies must be installed.') from error
    for name in ('load_benchmark_source', 'preflight_benchmark_provider', 'prepare_benchmark_provider'):
        _require(callable(getattr(module, name, None)), f'benchmarks.providers must implement {name}.')
    return module


def load_benchmark_source(kind, path):
    return _provider_api().load_benchmark_source(kind, path)


def preflight_benchmark_provider(spec, source):
    return _provider_api().preflight_benchmark_provider(spec, source)


def prepare_benchmark_provider(spec, source, *, feature_bundle=None):
    return _provider_api().prepare_benchmark_provider(spec, source, feature_bundle=feature_bundle)


def _feature_api():
    try:
        module = import_module('benchmarks.feature_artifacts')
    except ModuleNotFoundError as error:
        raise ConfigurationError('Text feature variants require benchmarks/feature_artifacts.py and Data/Model feature extensions.') from error
    for name in ('preflight_variant_features', 'prepare_variant_features'):
        _require(callable(getattr(module, name, None)), f'benchmarks.feature_artifacts must implement {name}.')
    return module


def _duration_text(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}'


def make_progress_reporter(model_name, *, interval_seconds=10.0, clock=perf_counter, emit=None) -> Callable[[int, int], None]:
    _text(model_name, 'model name')
    _require(not isinstance(interval_seconds, bool) and isinstance(interval_seconds, Real)
             and isfinite(interval_seconds) and interval_seconds > 0, 'Progress interval must be finite and positive.')
    _require(callable(clock), 'clock must be callable.')
    emit = _emit if emit is None else emit
    _require(callable(emit), 'emit must be callable.')
    started, last_emit, previous, total_users = clock(), None, -1, None
    last_seen_time = started

    def progress(processed, total):
        nonlocal last_emit, previous, total_users, last_seen_time
        processed, total = _integer(processed, 'processed_users'), _integer(total, 'total_users')
        _require(processed <= total and processed >= previous, 'Progress must be monotonic and within its total.')
        _require(total_users is None or total_users == total, 'Progress total cannot change during a model.')
        total_users = total
        if processed == previous:
            return
        previous = processed
        now = clock()
        _require(now >= last_seen_time, 'Progress clock must be monotonic.')
        last_seen_time = now
        if 0 < processed < total and last_emit is not None and now - last_emit < interval_seconds:
            return
        elapsed = now - started
        percentage = (processed * 1000 // total) / 10 if total else 100.0
        eta = '--:--:--' if not processed and total else _duration_text(ceil(elapsed * (total - processed) / processed) if processed else 0)
        emit(f'{model_name} | {percentage:5.1f}% | {processed:,}/{total:,} users | '
             f'elapsed {_duration_text(elapsed)} | ETA {eta}')
        last_emit = now

    return progress


def _producer_info(requested_revision=None):
    if requested_revision is not None:
        _require(isinstance(requested_revision, str) and re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', requested_revision) is not None,
                 'producer_revision must be a full lowercase Git revision.')
    try:
        process = subprocess.run(['git', '--no-optional-locks', '-C', str(ROOT), 'rev-parse', 'HEAD'], check=True,
                                 capture_output=True, text=True, timeout=10)
        actual = process.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        actual = None
    if actual is not None:
        _require(re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', actual) is not None, 'Invalid Git revision output.')
        _require(requested_revision is None or requested_revision == actual, 'Declared producer revision differs from this checkout HEAD.')
        try:
            status = subprocess.run(['git', '--no-optional-locks', '-C', str(ROOT), 'status', '--porcelain'], check=True,
                                    capture_output=True, text=True, timeout=10)
            dirty = bool(status.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            dirty = None
        return {'producer_revision': actual, 'producer_revision_origin': 'git_head', 'working_tree_dirty': dirty}
    _require(requested_revision is not None, 'Cannot resolve Git HEAD. For a source archive, pass --producer-revision with its original commit.')
    return {'producer_revision': requested_revision, 'producer_revision_origin': 'cli_declared', 'working_tree_dirty': None}


def _source_identity(source, plan):
    from .legacy_adapter import LegacyPrepared

    if plan.data_kind == 'legacy_prepared':
        _require(isinstance(source, LegacyPrepared), 'The legacy loader must return verified LegacyPrepared.', DataValidationError)
        files = {name: value['sha256'] for name, value in source.source_files.items()}
        return {'profile': 'legacy_prepared', 'data_fingerprint': source.data_fingerprint,
                'prepared_checksums': files, 'num_users': source.num_users, 'num_items': source.num_items}
    _require(isinstance(source, DatasetBundle), 'The native loader must return a verified shared DatasetBundle.', DataValidationError)
    manifest = source.manifest
    return {'profile': 'native_bundle', 'bundle_fingerprint': manifest.bundle_fingerprint,
            'mapping_fingerprint': manifest.mapping_fingerprint, 'train_fingerprint': manifest.train_fingerprint,
            'split_fingerprints': to_jsonable(manifest.split_fingerprints),
            'review_fingerprints': to_jsonable(manifest.review_fingerprints),
            'catalog_fingerprint': manifest.catalog_fingerprint,
            'manifest_sha256': _sha_file(plan.data_path), 'num_users': manifest.num_users, 'num_items': manifest.num_items}


def _source_payloads(source, plan):
    if plan.data_kind == 'legacy_prepared':
        return tuple((Path(value['path']), value['sha256']) for value in source.source_files.values())
    root = plan.data_path.parent.resolve()
    result = [(plan.data_path, _sha_file(plan.data_path))]
    for ref in source.manifest.artifact_refs:
        path = (root / ref.relative_path).resolve()
        _require(path.is_relative_to(root), 'Native payload escaped the source bundle.', DataValidationError)
        result.append((path, ref.sha256))
    return tuple(result)


def _evaluation_context(source, plan):
    from .legacy_adapter import LegacyPrepared

    if isinstance(source, LegacyPrepared):
        return source.context(plan.split, max_users=plan.max_users, seed=plan.user_selection_seed)
    # load_benchmark_source already verifies all native row/mapping/manifest
    # invariants. Preserve a snapshot independent of any model/text selection.
    train, validation, target = source.splits.train, source.splits.validation, getattr(source.splits, plan.split)
    truth = defaultdict(set)
    for row in target.interactions:
        if row.rating == 1.0:
            truth[int(row.user_id)].add(int(row.item_id))
    users = np.asarray(sorted(truth), dtype=np.int64)
    if plan.max_users and len(users) > plan.max_users:
        users = np.sort(np.random.default_rng(plan.user_selection_seed).choice(users, plan.max_users, replace=False))
    selected = frozenset(int(user) for user in users)
    seen, counts = defaultdict(set), defaultdict(int)
    for row in train.interactions:
        user = int(row.user_id)
        if user in selected:
            seen[user].add(int(row.item_id))
            if row.rating == 1.0:
                counts[user] += 1
    if plan.history_policy == 'train_validation':
        for row in validation.interactions:
            if int(row.user_id) in selected:
                seen[int(row.user_id)].add(int(row.item_id))
    relevant = {user: frozenset(truth[user]) for user in selected}
    histories = {user: frozenset(seen[user]) for user in selected}
    train_counts = {user: int(counts[user]) for user in selected}
    return RankingEvaluationData(
        split_name=plan.split, num_users=int(train.num_users), num_items=int(train.num_items),
        user_ids=tuple(int(user) for user in users),
        get_relevant_items=lambda user: relevant[user], get_seen_items=lambda user: histories[user],
        has_positive_train=lambda user: train_counts[user] > 0,
        data_fingerprint=source.manifest.bundle_fingerprint,
        get_positive_train_count=lambda user: train_counts[user],
    )


def _promote_verified_report(report, plan, source_identity, provider_metadata):
    # The evaluator truthfully calls an opaque provider history 'provided_context'.
    # Here the source-specific verified builder proves the resolved history.
    meta = to_jsonable(report.metadata)
    meta.update(history_policy=plan.history_policy, protocol_profile='topk_binary/2.0',
                history_verified_by='run_extended/source_specific_context/1',
                source_identity=source_identity, fit_performed=provider_metadata['fit_performed'],
                fit_seconds=provider_metadata['fit_seconds'])
    meta['comparison_key'] = canonical_sha256({
        'candidate_context_fingerprint': meta['candidate_context_fingerprint'],
        'cohort_fingerprint': meta['cohort_fingerprint'], 'protocol': plan.protocol.to_dict(),
        'history_policy': plan.history_policy, 'metric_definitions': report.metric_definitions,
    })
    if plan.cohort_spec is not None:
        meta['cohort_comparison_key'] = canonical_sha256({
            'comparison_key': meta['comparison_key'], 'boundaries': plan.cohort_spec.boundaries,
            'positive_train_count_fingerprint': meta['positive_train_count_fingerprint'],
        })
    fit_seconds = provider_metadata['fit_seconds'] if provider_metadata['fit_performed'] else 0.0
    return replace(report, ranking_result=replace(report.ranking_result, fit_seconds=fit_seconds), metadata=meta)


def _validated_provider(provider, metadata, variant, source, context, expected_caps):
    _require(isinstance(metadata, Mapping), 'Provider metadata must be a JSON mapping.', DataValidationError)
    meta = to_jsonable(metadata)
    required = ('model_spec', 'resolved_config', 'capabilities', 'artifact_checksums', 'fit_performed', 'fit_seconds')
    _require(all(key in meta for key in required), f'Provider metadata requires {required}.', DataValidationError)
    _require(meta['model_spec'] == to_jsonable(variant.model), 'Provider ModelSpec differs from the requested spec.', DataValidationError)
    _require(isinstance(meta['resolved_config'], dict) and isinstance(meta['artifact_checksums'], dict), 'Missing resolved config/checksums.', DataValidationError)
    caps = _dto(ModelCapabilities, meta['capabilities'], 'provider capabilities')
    _require(caps == expected_caps, 'Provider capabilities changed after preflight.', DataValidationError)
    fit = meta['fit_performed']
    _require(type(fit) is bool and fit == (variant.model.mode == 'train'), 'Provider fit flag disagrees with mode.', DataValidationError)
    if fit:
        _require(not isinstance(meta['fit_seconds'], bool) and isinstance(meta['fit_seconds'], Real)
                 and isfinite(meta['fit_seconds']) and meta['fit_seconds'] >= 0, 'Invalid fit duration.', DataValidationError)
    else:
        _require(meta['fit_seconds'] is None, 'Pretrained provider must record fit_seconds=null.', DataValidationError)
        _require(bool(meta['artifact_checksums']), 'Pretrained provider requires verified artifact checksums.', DataValidationError)
    for name, digest in meta['artifact_checksums'].items():
        _require(isinstance(name, str) and isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
                 'Provider artifact checksums must be SHA256 values.', DataValidationError)
    _require(getattr(provider, 'name', None) == variant.model.display_name, 'Provider display name mismatch.', DataValidationError)
    for name, expected in (('num_users', context.num_users), ('num_items', context.num_items)):
        _require(_integer(getattr(provider, name, None), f'provider.{name}') == expected,
                 'Provider dimensions mismatch.', DataValidationError)
    _require(getattr(provider, 'data_fingerprint', None) == context.data_fingerprint, 'Provider data identity mismatch.', DataValidationError)
    _require(callable(getattr(provider, 'rank_items', None)), 'Provider must implement rank_items.', DataValidationError)
    _require(caps.can_rank_items, 'Provider cannot rank items.', DataValidationError)
    return meta


def _producer_sources():
    names = (
        'benchmarks/run_extended.py', 'benchmarks/providers.py', 'benchmarks/legacy_adapter.py',
        'benchmarks/cornac_adapter.py', 'benchmarks/feature_artifacts.py',
        'src/pretrained_catalog.py', 'src/models/_array/service.py',
        'src/contracts/extensions.py', 'src/contracts/interfaces.py',
        'src/evaluation/protocol.py', 'src/evaluation/evaluator.py',
        'src/evaluation/metrics.py', 'src/evaluation/score_metrics.py', 'src/evaluation/reporting.py',
    )
    return {name: _sha_file(ROOT / name) for name in names if (ROOT / name).is_file()}


def run_extended(config_path, *, split=None, max_users=None, output_root=None,
                 producer_revision=None, check_only=False) -> dict[str, Path]:
    _require(type(check_only) is bool, 'check_only must be boolean.')
    plan = load_config(config_path, split=split, max_users=max_users, output_root=output_root)
    producer = _producer_info(producer_revision)
    created = datetime.now(timezone.utc)
    source_code = _producer_sources()
    _emit('[source] Loading and verifying the frozen dataset...')
    started = perf_counter()
    source = load_benchmark_source(plan.data_kind, plan.data_path)
    identity = _source_identity(source, plan)
    payloads = _source_payloads(source, plan)
    context = _evaluation_context(source, plan)
    _require(bool(context.user_ids), 'The selected split contains no positive-target users.', EmptyDatasetError)
    preparation_seconds = perf_counter() - started
    _emit(f'[source] Selected {len(context.user_ids):,} positive-target users before warm-start/candidate checks; '
          f'history={plan.history_policy}.')
    _emit('[preflight] Validating every model, mode, parameter set and capability before any fit...')
    capabilities = []
    feature_api = None
    for variant in plan.variants:
        caps = preflight_benchmark_provider(variant.model, source)
        _require(isinstance(caps, ModelCapabilities), 'Preflight must return shared ModelCapabilities.')
        _require(caps.can_rank_items, f'{variant.model.display_name} does not support ranking.')
        if plan.score_metric_ids:
            _require(caps.can_score_items, f'{variant.model.display_name} cannot provide full scores required by AUC.')
        if variant.model.mode == 'train':
            _require(caps.can_fit, f'{variant.model.display_name} cannot be fitted.')
            _require(caps.requires_item_features == (variant.feature_build is not None),
                     f'{variant.model.display_name} feature configuration disagrees with its capabilities.')
        needs_features = variant.feature_build is not None or variant.feature_artifact_path is not None
        if needs_features:
            _require(isinstance(source, DatasetBundle) and plan.artifact_store_root is not None,
                     'Feature operations require a verified native bundle and artifact_store_root.')
            feature_api = _feature_api() if feature_api is None else feature_api
            feature_api.preflight_variant_features(variant, source, artifact_store_root=plan.artifact_store_root)
        capabilities.append(caps)
    if check_only:
        _emit('[preflight] Passed. No model fit, scoring or report export was performed.')
        return {}
    metrics = tuple(_RANKING[name](k) for k in plan.protocol.ks for name in plan.ranking_metric_ids)
    score_metrics = tuple(_SCORE[name]() for name in plan.score_metric_ids)
    evaluator = Evaluator(plan.protocol, metrics=metrics)
    reports, model_settings, variant_models = [], {}, {}
    comparison_key, group_key = None, None
    for variant, caps in zip(plan.variants, capabilities):
        name = variant.model.display_name
        _emit(f'[{name}] prepare: mode={variant.model.mode}, variant={variant.variant_id}')
        features, feature_meta = None, {}
        if variant.feature_build is not None or variant.feature_artifact_path is not None:
            _emit(f'[{name}] features: resolving/building the verified TRAIN feature artifact...')
            features, feature_meta = feature_api.prepare_variant_features(
                variant, source, artifact_store_root=plan.artifact_store_root)
            _require(isinstance(feature_meta, Mapping), 'Feature preparation metadata must be a JSON mapping.', DataValidationError)
            feature_meta = to_jsonable(feature_meta)
            if variant.model.mode == 'train':
                _require(isinstance(features, ItemFeatureBundle), 'Text training requires a shared ItemFeatureBundle.', DataValidationError)
                _require(features.manifest.build_spec == variant.feature_build, 'Prepared features differ from expected FeatureBuildSpec.', DataValidationError)
            else:
                _require(features is None, 'Pretrained dependencies must not replace loaded checkpoint features.', DataValidationError)
        phase = 'fit' if variant.model.mode == 'train' else 'load (no fitting)'
        _emit(f'[{name}] {phase}: preparing the model...')
        started = perf_counter()
        provider, provider_meta = prepare_benchmark_provider(variant.model, source, feature_bundle=features)
        prepare_seconds = perf_counter() - started
        provider_meta = _validated_provider(provider, provider_meta, variant, source, context, caps)
        if score_metrics:
            _require(callable(getattr(provider, 'score_items', None)), f'{name} is missing its promised score_items API.', DataValidationError)
        if features is not None:
            _require(provider_meta.get('feature_artifact_id') == features.manifest.feature_artifact_id,
                     'Fitted TextBPR did not retain its verified feature dependency identity.', DataValidationError)
        _emit(f'[{name}] evaluate: {len(context.user_ids):,} selected users...')
        started = perf_counter()
        report = evaluator.evaluate_rankings_report(
            provider, context, score_metrics=score_metrics, cohort_spec=plan.cohort_spec,
            progress=make_progress_reporter(name))
        evaluate_wall_seconds = perf_counter() - started
        report = _promote_verified_report(report, plan, identity, provider_meta)
        current = report.metadata['comparison_key']
        current_groups = report.metadata.get('cohort_comparison_key')
        _require(comparison_key is None or current == comparison_key,
                 'Models were not evaluated on the same users/history/candidates/definitions.', DataValidationError)
        _require(group_key is None or current_groups == group_key, 'Cohort membership changed between models.', DataValidationError)
        comparison_key, group_key = current, current_groups
        reports.append(report)
        model_settings[name] = {
            **provider_meta, 'variant_id': variant.variant_id, 'variant_spec': to_jsonable(variant),
            'feature_preparation': feature_meta, 'prepare_seconds': prepare_seconds,
            'evaluate_wall_seconds': evaluate_wall_seconds,
        }
        variant_models[variant.variant_id] = name
        result = report.ranking_result
        score_means = {row.metric_name: row.value for row in report.score_summaries}
        _emit(f'[{name}] done: evaluated={len(result.per_user):,}, skipped={len(result.skipped_users):,}, '
              f'ranking={dict(result.metrics)}, score={score_means}')
        # Free large model/feature references before preparing the next model.
        del provider, features
    _emit('[export] Verifying source files and publishing the complete run...')
    for path, expected in payloads:
        _require(_sha_file(path) == expected, f'Source payload changed during evaluation: {path}.', DataValidationError)
    _require(_producer_sources() == source_code, 'Benchmark implementation files changed during evaluation.', DataValidationError)
    run_id = f'{plan.run_name}_{plan.split}_{created.strftime("%Y%m%dT%H%M%S%fZ")}_{uuid4().hex[:8]}'
    config = {
        **producer, 'run_id': run_id, 'created_at_utc': created.isoformat().replace('+00:00', 'Z'),
        'data_identity': identity, 'models': model_settings, 'variants': to_jsonable(plan.variants),
        'variant_models': variant_models,
        'selection': {'max_users': plan.max_users, 'user_selection_seed': plan.user_selection_seed,
                      'scope': 'source users with positive mapped targets before warm-start/candidate checks'},
        'config_file': str(plan.config_path), 'config_sha256': plan.config_sha256,
        'requested_config': to_jsonable(plan.requested_config), 'effective_config': plan.resolved(),
        'source_preparation_seconds': preparation_seconds, 'producer_source_files': source_code,
        'producer_source_fingerprint': canonical_sha256(source_code),
        'source_kind': 'recomputed_benchmark', 'recomputed': True,
    }
    paths = save_evaluation_reports(reports, plan.output_root / run_id, config)
    for key, path in paths.items():
        _emit(f'{key}: {path}')
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate frozen benchmark variants with Precision, AUC and cohort reports.')
    parser.add_argument('--config', default='configs/benchmark_extended.json')
    parser.add_argument('--split', choices=('validation', 'test'))
    parser.add_argument('--max-users', type=int)
    parser.add_argument('--output-root')
    parser.add_argument('--producer-revision', help='Original full Git commit for source archives without .git.')
    parser.add_argument('--check-only', action='store_true', help='Verify source/config/capabilities without fitting or scoring.')
    args = parser.parse_args(argv)
    try:
        run_extended(args.config, split=args.split, max_users=args.max_users, output_root=args.output_root,
                     producer_revision=args.producer_revision, check_only=args.check_only)
    except KeyboardInterrupt:
        _emit('Benchmark interrupted. A run is complete only when its result_manifest.json says completed.')
        return 130
    except (RecSysError, OSError, ValueError, TypeError) as error:
        print(f'Benchmark failed: {error}', file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
