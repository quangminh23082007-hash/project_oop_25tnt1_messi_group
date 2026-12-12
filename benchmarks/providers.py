"""Verified benchmark-source loading and explicit model/provider preparation.

Place this file at benchmarks/providers.py. Source loading and preflight never
fit a model. The runner must preflight every requested specification before
preparing its first provider. Native Data/Model APIs remain lazy dependencies.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
from importlib import import_module
import json
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np

from src.contracts.dto import ScoredItem
from src.contracts.exceptions import (
    ConfigurationError, DataValidationError, InvalidParameterError,
)
from src.contracts.extensions import (
    DatasetBundle, ItemFeatureBundle, JSONValue, ModelCapabilities, ModelSpec,
    canonical_sha256, to_jsonable,
)
from src.contracts.interfaces import BaseRecommender
from src.evaluation.protocol import RankingProviderProtocol
from src.evaluation.score_metrics import _score_keys

from .cornac_adapter import CornacMostPopAdapter, _load_cornac
from .legacy_adapter import (
    LegacyPrepared, SavedModelRanker, _item_indices, _load_verified_legacy_model,
    _seen_indices, _top_positions,
)


__all__ = [
    'load_benchmark_source', 'preflight_benchmark_provider',
    'prepare_benchmark_provider', 'NativeRankingProvider',
]

_LEGACY_TYPES = {
    'bpr': 'BPRMatrixFactorization',
    'text_bpr': 'TextBPRMatrixFactorization',
}


def _require(condition, message, error=ConfigurationError):
    if not condition:
        raise error(message)


def _json_mapping(value, label):
    _require(isinstance(value, Mapping), f'{label} must be a JSON mapping.', DataValidationError)
    try:
        # Config/source metadata must already be JSON, not arrays or model state.
        return json.loads(json.dumps(dict(value), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise DataValidationError(f'{label} must contain finite JSON values.') from exc


def _api(module_name, names, owner):
    try:
        module = import_module(module_name)
    except ImportError as exc:
        raise ConfigurationError(
            f'{owner} must provide {module_name} and its dependencies before this path can run: {exc}'
        ) from exc
    functions = tuple(getattr(module, name, None) for name in names)
    _require(all(callable(function) for function in functions),
             f'{owner} must provide public APIs: ' + ', '.join(f'{module_name}.{n}' for n in names))
    return functions


def _checked_spec(spec):
    _require(isinstance(spec, ModelSpec), 'spec must be a shared ModelSpec.')
    return replace(spec)


def _model_id(spec):
    return 'text_bpr' if spec.model_id == 'text-bpr' else spec.model_id


def _context_kind(context):
    if isinstance(context, LegacyPrepared):
        return 'legacy_benchmark'
    _require(isinstance(context, DatasetBundle),
             'context must be a verified LegacyPrepared or shared DatasetBundle.', DataValidationError)
    # Revalidate local identity/dimension relationships. The Data loader owns
    # payload checksums, split validity and reconstruction of the actual source.
    replace(context)
    return 'native_benchmark'


def load_benchmark_source(kind: str, path: Path) -> LegacyPrepared | DatasetBundle:
    """Load the declared source format without translating its identity scheme."""
    _require(kind in ('legacy_prepared', 'native_bundle'), 'Unsupported benchmark source kind.')
    try:
        path = Path(path).expanduser().resolve()
    except (TypeError, ValueError) as exc:
        raise ConfigurationError('Benchmark source path must be a valid path.') from exc
    if kind == 'legacy_prepared':
        return LegacyPrepared.load(path)
    load, validate = _api(
        'src.data.artifacts', ('load_dataset_bundle', 'validate_dataset_bundle'), 'Data')
    bundle = load(path)
    _require(isinstance(bundle, DatasetBundle),
             'Data load_dataset_bundle must return the shared DatasetBundle.', DataValidationError)
    validate(bundle)
    replace(bundle)
    return bundle


def _most_pop(spec):
    _require(spec.mode == 'train' and spec.config_version == '1',
             'cornac_most_pop requires mode=train and config_version=1.')
    _require(set(spec.parameters) <= {'random_seed', 'positive_threshold'},
             'Unsupported Cornac MostPop parameter.')
    return CornacMostPopAdapter(
        name=spec.display_name,
        seed=spec.parameters.get('random_seed', 42),
        positive_threshold=spec.parameters.get('positive_threshold', 1.0),
    )


def _legacy_spec(spec):
    model_id = _model_id(spec)
    _require(model_id in _LEGACY_TYPES and spec.mode == 'pretrained'
             and spec.config_version == '1',
             'Legacy BPR/TextBPR require mode=pretrained and config_version=1.')
    _require(not spec.parameters,
             'Legacy pretrained parameters must be empty; use the configuration stored in the artifact.')
    return _LEGACY_TYPES[model_id]


def _legacy_artifact(spec, context):
    expected_type = _legacy_spec(spec)
    verified = _load_verified_legacy_model(spec.artifact_path, context)
    _require(verified[1]['model_type'] == expected_type,
             'Saved artifact model type does not match ModelSpec.', DataValidationError)
    # No core/provider survives global preflight or is reused during prepare.
    del verified


def _native_model(spec):
    build, capabilities = _api(
        'src.models.registry', ('build_model', 'get_model_capabilities'), 'Model')
    normalized = replace(spec, model_id=_model_id(spec))
    caps = capabilities(normalized.model_id, mode='train', boundary='native_benchmark')
    _require(type(caps) is ModelCapabilities, 'Model registry must return shared ModelCapabilities.')
    caps = replace(caps)
    _require(caps.can_fit and caps.can_score_items,
             'Native training requires fit and full score_items capabilities.')
    model = build(normalized)
    _require(isinstance(model, BaseRecommender),
             'Model registry must build a shared BaseRecommender.')
    _require(model.is_fitted is False, 'Model registry must return an unfitted model.')
    _require(model.name == spec.display_name,
             'Model registry must preserve ModelSpec.display_name as the model name.')
    _json_mapping(model.config(), 'Model config')
    return model, caps


def _provider_caps(caps):
    # This wrapper supplies ranking from public score_items, but does not expose
    # a global/user-free scoring method. Fitting belongs to preparation.
    return replace(caps, can_rank_items=True, can_score_global=False)


def preflight_benchmark_provider(
    spec: ModelSpec, context: DatasetBundle | LegacyPrepared,
) -> ModelCapabilities:
    """Validate dispatch/configuration/dependencies without calling fit."""
    spec = _checked_spec(spec)
    boundary, model_id = _context_kind(context), _model_id(spec)
    if model_id == 'cornac_most_pop':
        model = _most_pop(spec)
        _load_cornac()
        return model.capabilities if boundary == 'legacy_benchmark' else _provider_caps(model.capabilities)
    if boundary == 'legacy_benchmark':
        _require(model_id in _LEGACY_TYPES,
                 f'Model {spec.model_id!r} is not registered for legacy prepared data.')
        _legacy_artifact(spec, context)
        return ModelCapabilities(False, True, True, False, False)
    _require(spec.mode == 'train',
             'Native pretrained benchmark loading requires a verified loader published by Model; it is not available here.')
    model, caps = _native_model(spec)
    del model
    return _provider_caps(caps)


def _training_features(bundle, context):
    _require(isinstance(bundle, ItemFeatureBundle),
             'Text training requires a verified shared ItemFeatureBundle.')
    # Reconstruct to validate matrix bytes and snapshot the exact features that
    # will be passed to fit. Feature filtering/encoding belongs to its producer.
    checked = replace(bundle, manifest=replace(bundle.manifest))
    train, manifest = context.splits.train, checked.manifest
    _require(manifest.mapping_fingerprint == train.mapping_fingerprint
             and manifest.train_fingerprint == train.fingerprint
             and manifest.source_review_fingerprint == train.review_fingerprint,
             'Feature mapping/train/source-review identities do not match TRAIN.', DataValidationError)
    ordered_ids = tuple(train.item_mapper.to_raw(index) for index in range(train.num_items))
    _require(checked.features.item_ids == ordered_ids,
             'Feature rows do not follow the frozen TRAIN item mapping.', DataValidationError)
    payload = to_jsonable(manifest)
    payload.pop('feature_artifact_id')
    _require(canonical_sha256(payload) == manifest.feature_artifact_id,
             'Feature artifact ID does not match its manifest.', DataValidationError)
    wanted = {(record.user_id, record.item_id): record for record in checked.selected_reviews}
    _require(all(user < train.num_users and item < train.num_items for user, item in wanted),
             'Selected feature review IDs exceed the TRAIN mapping.', DataValidationError)
    matched = set()
    for original in train.iter_reviews():
        pair = (original.user_id, original.item_id)
        if pair in wanted:
            _require(original == wanted[pair] and pair not in matched,
                     'Selected review must equal its unique original TRAIN record.', DataValidationError)
            matched.add(pair)
    _require(matched == set(wanted), 'Selected feature reviews are missing from TRAIN.', DataValidationError)
    return checked


def _dimension(value, expected, label):
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral)
             and int(value) == expected, f'Native {label} does not match the source mapping.', DataValidationError)


class NativeRankingProvider:
    """Inference-only benchmark facade over an already fitted native model."""

    def __init__(self, model: BaseRecommender, context: DatasetBundle, capabilities: ModelCapabilities):
        train = context.splits.train
        _require(isinstance(model, BaseRecommender) and model.is_fitted is True,
                 'Native benchmark model must be successfully fitted.', DataValidationError)
        _dimension(model.num_users, context.manifest.num_users, 'num_users')
        _dimension(model.num_items, context.manifest.num_items, 'num_items')
        _require(model.mapping_fingerprint == train.mapping_fingerprint
                 and model.train_fingerprint == train.fingerprint,
                 'Fitted native model identities do not match TRAIN.', DataValidationError)
        self._model = model
        self.name = model.name
        self.num_users, self.num_items = model.num_users, model.num_items
        self.data_fingerprint = context.manifest.bundle_fingerprint
        self.capabilities = _provider_caps(capabilities)

    def _user(self, user_id):
        if (isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, Integral)
                or not 0 <= user_id < self.num_users):
            raise InvalidParameterError('user_id is outside the native model mapping.')
        return int(user_id)

    def score_items(self, user_id: int, item_ids: Sequence[int]) -> np.ndarray:
        user_id = self._user(user_id)
        items = _item_indices(item_ids, self.num_items)
        if not len(items):
            return np.empty(0, dtype=float)
        values = self._model.score_items(user_id, items)
        if not isinstance(values, np.ndarray):
            _require(not isinstance(values, (str, bytes, bytearray, Mapping, Set)),
                     'Native scores must be an ordered numeric iterable.', DataValidationError)
            try:
                values = tuple(values)
            except TypeError as exc:
                raise DataValidationError('Native scores must be an ordered numeric iterable.') from exc
        return _score_keys(values, len(items))

    def rank_items(self, user_id, *, top_k, seen_items):
        user_id = self._user(user_id)
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k < 1:
            raise InvalidParameterError('top_k must be a positive integer.')
        seen = _seen_indices(seen_items, self.num_items)
        mask = np.ones(self.num_items, dtype=bool)
        if seen:
            mask[np.fromiter(seen, dtype=np.int64, count=len(seen))] = False
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return ()
        scores = self.score_items(user_id, candidates)
        order = _top_positions(scores, int(top_k))
        return tuple(ScoredItem(int(candidates[index]),
                               scores[index].item() if isinstance(scores[index], np.generic) else scores[index])
                     for index in order)


def prepare_benchmark_provider(
    spec: ModelSpec,
    context: DatasetBundle | LegacyPrepared,
    *,
    feature_bundle: ItemFeatureBundle | None = None,
) -> tuple[RankingProviderProtocol, Mapping[str, JSONValue]]:
    """Load or fit one provider after validating its current inputs.

    Native fits use the owner's configured epoch budget without an implicit
    validation callback. Validation selection/tuning must be explicit in the
    experiment, not silently invented by this factory.
    """
    started = perf_counter()
    spec = _checked_spec(spec)
    boundary, model_id = _context_kind(context), _model_id(spec)
    if boundary == 'legacy_benchmark' and model_id in _LEGACY_TYPES:
        expected_type = _legacy_spec(spec)
        # SavedModelRanker.load performs the same full audit against the files
        # now present. Avoid loading/discarding a third core through preflight.
        caps = ModelCapabilities(False, True, True, False, False)
    else:
        caps = preflight_benchmark_provider(spec, context)
    _require(feature_bundle is None or (boundary == 'native_benchmark' and spec.mode == 'train'
                                       and caps.requires_item_features),
             'This mode/model cannot receive a training feature bundle.')
    if boundary == 'legacy_benchmark':
        if model_id in _LEGACY_TYPES:
            provider = SavedModelRanker.load(spec.artifact_path, context, name=spec.display_name)
            _require(provider.model_type == expected_type,
                     'Saved artifact model type does not match ModelSpec.', DataValidationError)
        else:
            provider = _most_pop(spec).fit_legacy(context)
        source = _json_mapping(provider.metadata(), 'Provider source metadata')
        checksums = ({'weights.npz': source['weights_sha256'],
                      'model_info.json': source['model_info_sha256']} if spec.mode == 'pretrained' else {})
        fit_seconds = source['fit_seconds']
        resolved = _json_mapping(source['config'], 'Resolved model config')
        actual_caps = provider.capabilities
        load_seconds = source['load_seconds']
    else:
        if model_id == 'cornac_most_pop':
            model = _most_pop(spec)
        else:
            model, _ = _native_model(spec)
        features = _training_features(feature_bundle, context) if caps.requires_item_features else None
        fit_started = perf_counter()
        if features is None:
            model.fit(context.splits.train)
        else:
            model.fit(context.splits.train, item_features=features.features)
        fit_seconds = perf_counter() - fit_started
        _require(model.name == spec.display_name,
                 'Fitted native model changed ModelSpec.display_name.', DataValidationError)
        provider = NativeRankingProvider(model, context, caps)
        actual_caps, load_seconds = provider.capabilities, 0.0
        resolved = _json_mapping(model.config(), 'Resolved native model config')
        source = {
            'class': f'{type(model).__module__}.{type(model).__qualname__}',
            'mapping_fingerprint': model.mapping_fingerprint,
            'train_fingerprint': model.train_fingerprint,
            'bundle_fingerprint': context.manifest.bundle_fingerprint,
            'validation_callback_used': False,
        }
        metadata = getattr(model, 'metadata', None)
        if callable(metadata):
            source['model_metadata'] = _json_mapping(metadata(), 'Native model metadata')
        checksums = {}
    output = {
        'model_spec': to_jsonable(spec), 'resolved_config': resolved,
        'capabilities': to_jsonable(actual_caps), 'artifact_checksums': checksums,
        'fit_performed': spec.mode == 'train',
        'fit_seconds': fit_seconds if spec.mode == 'train' else None,
        'load_seconds': load_seconds, 'prepare_seconds': perf_counter() - started,
        'source': source,
    }
    if feature_bundle is not None:
        output['feature_artifact_id'] = features.manifest.feature_artifact_id
    return provider, output
