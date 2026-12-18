"""Additive shared DTOs for Contracts Extension v2.1 (Python 3.10+).

Copy this module to src/contracts/extensions.py. Existing DTOs stay in dto.py.
Constructors validate local structure and snapshot mutable metadata. They do not
read files, run models, verify original source events, or execute evaluation.
Those operations belong to the Data/Model/Evaluation/Service boundary validators.

Use to_jsonable() for configuration/manifest JSON. Matrix and dataset payloads
are not JSON documents; their dedicated artifact writers must serialize them.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field, fields, is_dataclass
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from numbers import Integral, Real
from pathlib import PurePosixPath
from typing import Literal, TypeAlias

import numpy as np

from .dto import (
    DatasetSplits, EvaluationResult, ItemFeatures, RecommendationResult,
    ReviewRecord, SkippedUser, UserEvaluation,
)
from .exceptions import ConfigurationError, DataValidationError


JSONValue: TypeAlias = (
    str | int | float | bool | None
    | Sequence['JSONValue'] | Mapping[str, 'JSONValue']
)


class _FrozenDict(dict):
    """Read-only snapshot compatible with dict-based legacy serializers."""

    def _blocked(self, *args, **kwargs):
        raise TypeError('Contract metadata is read-only; construct a new DTO')

    __setitem__ = __delitem__ = clear = pop = popitem = _blocked
    setdefault = update = __ior__ = _blocked

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce_ex__(self, protocol):
        return (_FrozenDict, (dict(self),))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('must be a nonblank string')
    return value


def _json_key(value):
    if not isinstance(value, str):
        raise ValueError('JSON keys must be strings')
    return value


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError('must be a nonnegative integer, excluding bool')
    return int(value)


def _positive(value):
    value = _integer(value)
    if value == 0:
        raise ValueError('must be positive')
    return value


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError('must be a finite real number, excluding bool')
    result = float(value)
    if not isfinite(result):
        raise ValueError('must be finite')
    return result


def _duration(value):
    value = _number(value)
    if value < 0:
        raise ValueError('must be nonnegative')
    return value


def _ratio(value):
    value = _number(value)
    if not 0 <= value <= 1:
        raise ValueError('must be in [0, 1]')
    return value


def _boolean(value):
    if type(value) is not bool:
        raise ValueError('must be a bool')
    return value


def _digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in '0123456789abcdef' for c in value)):
        raise ValueError('must be a lowercase SHA256 hex digest')
    return value


def _relative_path(value):
    value = _text(value)
    path = PurePosixPath(value)
    if (path.is_absolute() or '\\' in value or ':' in value
            or value != path.as_posix() or any(p in ('', '.', '..') for p in path.parts)
            or value == '.'):
        raise ValueError('must be a normalized relative POSIX path without traversal')
    return value


def _optional(check):
    return lambda value: None if value is None else check(value)


def _choice(*allowed):
    def check(value):
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f'must be one of {allowed!r}')
        return value
    return check


def _instance(kind):
    def check(value):
        if not isinstance(value, kind):
            raise ValueError(f'must be a shared {kind.__name__}')
        return value
    return check


def _tuple(check):
    def convert(value):
        if (isinstance(value, (str, bytes, bytearray, Mapping, Set))
                or not isinstance(value, Sequence)):
            raise ValueError('must be an ordered sequence')
        return tuple(check(entry) for entry in value)
    return convert


def _map(check):
    def convert(value):
        if not isinstance(value, Mapping):
            raise ValueError('must be a mapping')
        return _FrozenDict((_text(key), check(entry)) for key, entry in value.items())
    return convert


def _json_snapshot(value, active=None):
    if active is None:
        active = set()
    if value is None or isinstance(value, str) or type(value) is bool:
        return value
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        return _number(value)
    if isinstance(value, Mapping):
        if id(value) in active:
            raise ValueError('cyclic JSON mapping')
        active.add(id(value))
        try:
            return _FrozenDict((_json_key(k), _json_snapshot(v, active)) for k, v in value.items())
        finally:
            active.remove(id(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if isinstance(value, np.ndarray) or id(value) in active:
            raise ValueError('arrays/cycles are not JSON metadata')
        active.add(id(value))
        try:
            return tuple(_json_snapshot(v, active) for v in value)
        finally:
            active.remove(id(value))
    raise ValueError(f'{type(value).__name__} is not JSON metadata')


def _json_mapping(value):
    if not isinstance(value, Mapping):
        raise ValueError('must be a JSON mapping')
    return _json_snapshot(value)


def to_jsonable(value):
    """Return fresh plain JSON containers; reject cycles/nonfinite/opaque values."""
    active = set()

    def convert(obj):
        if is_dataclass(obj) and not isinstance(obj, type):
            if id(obj) in active:
                raise ValueError('cyclic dataclass')
            active.add(id(obj))
            try:
                result = {}
                for f in fields(obj):
                    entry = getattr(obj, f.name)
                    # This is a declared legacy DTO field, not arbitrary JSON
                    # metadata. Keep its wire representation deterministic.
                    if isinstance(obj, UserEvaluation) and f.name == 'relevant_items':
                        entry = sorted(entry)
                    result[f.name] = convert(entry)
                return result
            finally:
                active.remove(id(obj))
        if isinstance(obj, Mapping):
            if id(obj) in active:
                raise ValueError('cyclic mapping')
            active.add(id(obj))
            try:
                return {_json_key(k): convert(v) for k, v in obj.items()}
            finally:
                active.remove(id(obj))
        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
            if isinstance(obj, np.ndarray) or id(obj) in active:
                raise ValueError('arrays/cycles require a dedicated payload writer')
            active.add(id(obj))
            try:
                return [convert(v) for v in obj]
            finally:
                active.remove(id(obj))
        return _json_snapshot(obj)

    try:
        return convert(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataValidationError(f'Invalid JSON payload: {exc}') from exc


def canonical_sha256(value):
    """Hash exactly the supplied canonical JSON payload; no fields are omitted."""
    payload = json.dumps(to_jsonable(value), sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return sha256(payload).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(values, label):
    _require(len(values) == len(set(values)), f'{label} must be unique')


def _same_number(actual, expected, label):
    _require(isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12),
             f'{label} must match the defined-user mean')


class _ValidatedDTO:
    __slots__ = ()

    def __post_init__(self):
        error = ConfigurationError if type(self) in _CONFIG_TYPES else DataValidationError
        try:
            for name, check in _SCHEMAS[type(self)].items():
                try:
                    object.__setattr__(self, name, check(getattr(self, name)))
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(f'{name}: {exc}') from exc
            validate = _CROSS_CHECKS.get(type(self))
            if validate is not None:
                validate(self)
        except (ValueError, TypeError, OverflowError) as exc:
            raise error(f'{type(self).__name__}: {exc}') from exc


@dataclass(frozen=True)
class SourceArtifact(_ValidatedDTO):
    logical_name: str
    role: str
    sha256: str
    size_bytes: int
    locator: str | None = None


@dataclass(frozen=True)
class ArtifactRef(_ValidatedDTO):
    logical_name: str
    role: str
    relative_path: str
    sha256: str
    size_bytes: int
    records: int | None = None


@dataclass(frozen=True)
class DatasetManifest(_ValidatedDTO):
    schema_version: str
    bundle_fingerprint: str
    producer_revision: str
    source_artifacts: tuple[SourceArtifact, ...]
    preprocessing_spec: Mapping[str, JSONValue]
    split_spec: Mapping[str, JSONValue]
    num_users: int
    num_items: int
    mapping_fingerprint: str
    train_fingerprint: str
    split_fingerprints: Mapping[str, str]
    review_fingerprints: Mapping[str, str]
    split_counts: Mapping[str, Mapping[str, int]]
    timestamp_summary: Mapping[str, Mapping[str, JSONValue]]
    catalog_fingerprint: str
    artifact_refs: tuple[ArtifactRef, ...]


@dataclass(frozen=True)
class DatasetBundle(_ValidatedDTO):
    splits: DatasetSplits
    manifest: DatasetManifest


@dataclass(frozen=True)
class TemporalSplitSpec(_ValidatedDTO):
    scope: Literal['per_user', 'global_cutoff']
    unknown_time_policy: Literal['error', 'drop_and_report'] = 'error'
    equal_time_policy: Literal['keep_group'] = 'keep_group'
    train_end_ms: int | None = None
    validation_end_ms: int | None = None
    boundary_rule: str = 'closest_target_counts_earlier_cuts'


@dataclass(frozen=True)
class ModelSpec(_ValidatedDTO):
    model_id: str
    display_name: str
    config_version: str
    parameters: Mapping[str, JSONValue]
    mode: Literal['train', 'pretrained']
    artifact_path: str | None = None


@dataclass(frozen=True)
class ModelCapabilities(_ValidatedDTO):
    can_fit: bool
    can_score_items: bool
    can_rank_items: bool
    can_score_global: bool = False
    requires_item_features: bool = False


@dataclass(frozen=True)
class MetricDefinition(_ValidatedDTO):
    name: str
    definition_version: str
    family: Literal['ranking', 'score']
    k: int | None
    higher_is_better: bool
    unit: str
    aggregation: str
    normalization: str


@dataclass(frozen=True)
class ScoreMetricObservation(_ValidatedDTO):
    value: float | None
    undefined_reason: Literal['no_positive', 'no_negative'] | None = None


@dataclass(frozen=True)
class ScoreMetricValue(_ValidatedDTO):
    user_id: int
    metric_name: str
    value: float | None
    undefined_reason: Literal['no_positive', 'no_negative'] | None
    positive_count: int
    negative_count: int


@dataclass(frozen=True)
class MetricSummary(_ValidatedDTO):
    metric_name: str
    value: float | None
    num_defined_users: int
    num_undefined_users: int
    undefined_reasons: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CohortSpec(_ValidatedDTO):
    boundaries: tuple[int, ...] = (5, 20)


@dataclass(frozen=True)
class CohortMember(_ValidatedDTO):
    user_id: int
    positive_train_count: int


@dataclass(frozen=True)
class CohortSummary(_ValidatedDTO):
    cohort_id: str
    positive_train_min: int
    positive_train_max_exclusive: int | None
    num_users: int
    metrics: tuple[MetricSummary, ...]


@dataclass(frozen=True)
class EvaluationReport(_ValidatedDTO):
    ranking_result: EvaluationResult
    metric_definitions: tuple[MetricDefinition, ...]
    score_values: tuple[ScoreMetricValue, ...] = ()
    score_summaries: tuple[MetricSummary, ...] = ()
    cohort_summaries: tuple[CohortSummary, ...] = ()
    cohort_members: tuple[CohortMember, ...] = ()
    metadata: Mapping[str, JSONValue] = field(default_factory=dict)
    schema_version: str = 'evaluation_report/2.0'


@dataclass(frozen=True)
class BenchmarkRunInfo(_ValidatedDTO):
    run_id: str
    schema_version: str
    status: str
    split_name: str
    model_names: tuple[str, ...]
    created_at_utc: str | None
    comparison_key: str | None
    recomputed: bool | None


@dataclass(frozen=True)
class BenchmarkRunView(_ValidatedDTO):
    info: BenchmarkRunInfo
    metric_definitions: tuple[MetricDefinition, ...]
    ranking_rows: tuple[Mapping[str, JSONValue], ...]
    score_rows: tuple[Mapping[str, JSONValue], ...]
    cohort_rows: tuple[Mapping[str, JSONValue], ...]
    run_config: Mapping[str, JSONValue]


@dataclass(frozen=True)
class ReviewQualityConfig(_ValidatedDTO):
    min_text_chars: int | None
    spam_rule_id: str | None
    spam_rule_revision: str | None
    spam_parameters: Mapping[str, JSONValue]
    min_playtime_minutes: float | None
    missing_playtime_policy: Literal['error', 'keep', 'drop']


@dataclass(frozen=True)
class ReviewEvidence(_ValidatedDTO):
    user_id: int
    item_id: int
    source_event_id: str
    source_artifact_sha256: str
    review_timestamp_ms: int
    playtime_minutes: float | None
    playtime_source_field: str | None
    playtime_source_unit: str | None
    playtime_basis: Literal['at_review', 'snapshot', 'unknown']
    playtime_available_at_ms: int


@dataclass(frozen=True)
class ReviewQualityReport(_ValidatedDTO):
    input_review_count: int
    selected_review_count: int
    rejected_review_count: int
    reason_counts: Mapping[str, int]
    missing_playtime_count: int
    items_with_selected_reviews: int
    items_without_selected_reviews: int


@dataclass(frozen=True)
class ReviewDecision(_ValidatedDTO):
    user_id: int
    item_id: int
    timestamp: int
    source_text_sha256: str
    kept: bool
    rejection_reasons: tuple[str, ...]
    missing_playtime: bool


@dataclass(frozen=True)
class ReviewSelection(_ValidatedDTO):
    records: tuple[ReviewRecord, ...]
    mapping_fingerprint: str
    train_fingerprint: str
    source_review_fingerprint: str
    quality_config: ReviewQualityConfig
    quality_config_fingerprint: str
    evidence_fingerprint: str
    selection_fingerprint: str
    report: ReviewQualityReport
    decisions: tuple[ReviewDecision, ...]
    evidence: tuple[ReviewEvidence, ...] = ()
    source_bundle_fingerprint: str | None = None
    availability_validation: Mapping[str, JSONValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewCapSpec(_ValidatedDTO):
    max_reviews_per_item: int | None
    selection_policy: Literal['canonical_pair_order_v1', 'seeded_hash_v1'] = 'canonical_pair_order_v1'
    random_seed: int = 42


@dataclass(frozen=True)
class FeatureBuildSpec(_ValidatedDTO):
    quality: ReviewQualityConfig
    cap: ReviewCapSpec
    encoder_name: str
    encoder_revision: str
    encoder_options: Mapping[str, JSONValue]
    aggregation: str = 'mean_normalized_reviews_then_l2/1'


@dataclass(frozen=True)
class ItemFeatureManifest(_ValidatedDTO):
    feature_artifact_id: str
    mapping_fingerprint: str
    train_fingerprint: str
    source_review_fingerprint: str
    quality_selection_fingerprint: str
    training_review_fingerprint: str
    build_spec: FeatureBuildSpec
    num_items: int
    dimension: int
    matrix_dtype: str
    matrix_sha256: str
    quality_selection_ref: ArtifactRef
    feature_matrix_ref: ArtifactRef
    selected_reviews_ref: ArtifactRef
    schema_version: str = 'item_features/2.1'


@dataclass(frozen=True)
class ItemFeatureBundle(_ValidatedDTO):
    features: ItemFeatures
    manifest: ItemFeatureManifest
    selected_reviews: tuple[ReviewRecord, ...]


@dataclass(frozen=True)
class BenchmarkVariantSpec(_ValidatedDTO):
    variant_id: str
    model: ModelSpec
    feature_build: FeatureBuildSpec | None = None
    feature_artifact_path: str | None = None


@dataclass(frozen=True)
class ServingModelSpec(_ValidatedDTO):
    key: str
    model: ModelSpec
    allow_cold_start_fallback: bool


@dataclass(frozen=True)
class ServiceFailure(_ValidatedDTO):
    phase: Literal['load', 'recommend']
    code: str
    message: str


@dataclass(frozen=True)
class ServingModelInfo(_ValidatedDTO):
    key: str
    model_id: str
    display_name: str
    status: Literal['ready', 'error']
    supports_catalog_filters: bool
    provenance: Mapping[str, JSONValue]
    load_seconds: float | None
    error: ServiceFailure | None = None


@dataclass(frozen=True)
class ModelRecommendationOutcome(_ValidatedDTO):
    model: ServingModelInfo
    status: Literal['ok', 'error']
    recommendations: tuple[RecommendationResult, ...]
    fallback_used: bool | None
    elapsed_seconds: float | None
    error: ServiceFailure | None = None


@dataclass(frozen=True)
class RecommendationComparison(_ValidatedDTO):
    request_id: str
    outcomes: tuple[ModelRecommendationOutcome, ...]
    comparison_scope: Literal['matched', 'independent', 'unknown']
    comparison_note: str
    execution_mode: Literal['sequential', 'parallel']
    total_elapsed_seconds: float


@dataclass(frozen=True)
class ComparisonServiceConfig(_ValidatedDTO):
    models: tuple[ServingModelSpec, ...]
    execution_mode: Literal['sequential', 'parallel'] = 'sequential'


# Declarative, shared primitive checks. Cross-field validation follows below.
_SCHEMAS = {
    SourceArtifact: dict(logical_name=_text, role=_text, sha256=_digest,
                         size_bytes=_integer, locator=_optional(_text)),
    ArtifactRef: dict(logical_name=_text, role=_text, relative_path=_relative_path,
                      sha256=_digest, size_bytes=_integer, records=_optional(_integer)),
    DatasetManifest: dict(
        schema_version=_choice('dataset_bundle/2.0'), bundle_fingerprint=_digest,
        producer_revision=_text, source_artifacts=_tuple(_instance(SourceArtifact)),
        preprocessing_spec=_json_mapping, split_spec=_json_mapping,
        num_users=_positive, num_items=_positive, mapping_fingerprint=_text,
        train_fingerprint=_text, split_fingerprints=_map(_text),
        review_fingerprints=_map(_text), split_counts=_map(_map(_integer)),
        timestamp_summary=_map(_json_mapping), catalog_fingerprint=_digest,
        artifact_refs=_tuple(_instance(ArtifactRef))),
    DatasetBundle: dict(splits=_instance(DatasetSplits), manifest=_instance(DatasetManifest)),
    TemporalSplitSpec: dict(scope=_choice('per_user', 'global_cutoff'),
        unknown_time_policy=_choice('error', 'drop_and_report'),
        equal_time_policy=_choice('keep_group'), train_end_ms=_optional(_positive),
        validation_end_ms=_optional(_positive), boundary_rule=_choice('closest_target_counts_earlier_cuts')),
    ModelSpec: dict(model_id=_text, display_name=_text, config_version=_text,
        parameters=_json_mapping, mode=_choice('train', 'pretrained'), artifact_path=_optional(_text)),
    ModelCapabilities: dict(can_fit=_boolean, can_score_items=_boolean,
        can_rank_items=_boolean, can_score_global=_boolean, requires_item_features=_boolean),
    MetricDefinition: dict(name=_text, definition_version=_text,
        family=_choice('ranking', 'score'), k=_optional(_positive), higher_is_better=_boolean,
        unit=_text, aggregation=_text, normalization=_text),
    ScoreMetricObservation: dict(value=_optional(_ratio),
        undefined_reason=_optional(_choice('no_positive', 'no_negative'))),
    ScoreMetricValue: dict(user_id=_integer, metric_name=_text, value=_optional(_ratio),
        undefined_reason=_optional(_choice('no_positive', 'no_negative')),
        positive_count=_integer, negative_count=_integer),
    MetricSummary: dict(metric_name=_text, value=_optional(_ratio),
        num_defined_users=_integer, num_undefined_users=_integer, undefined_reasons=_map(_integer)),
    CohortSpec: dict(boundaries=_tuple(_positive)),
    CohortMember: dict(user_id=_integer, positive_train_count=_positive),
    CohortSummary: dict(cohort_id=_text, positive_train_min=_positive,
        positive_train_max_exclusive=_optional(_positive), num_users=_integer,
        metrics=_tuple(_instance(MetricSummary))),
    EvaluationReport: dict(ranking_result=_instance(EvaluationResult),
        metric_definitions=_tuple(_instance(MetricDefinition)),
        score_values=_tuple(_instance(ScoreMetricValue)), score_summaries=_tuple(_instance(MetricSummary)),
        cohort_summaries=_tuple(_instance(CohortSummary)), cohort_members=_tuple(_instance(CohortMember)),
        metadata=_json_mapping, schema_version=_choice('evaluation_report/2.0')),
    BenchmarkRunInfo: dict(run_id=_text, schema_version=_text, status=_text,
        split_name=_choice('validation', 'test'), model_names=_tuple(_text),
        created_at_utc=_optional(_text), comparison_key=_optional(_text), recomputed=_optional(_boolean)),
    BenchmarkRunView: dict(info=_instance(BenchmarkRunInfo),
        metric_definitions=_tuple(_instance(MetricDefinition)), ranking_rows=_tuple(_json_mapping),
        score_rows=_tuple(_json_mapping), cohort_rows=_tuple(_json_mapping), run_config=_json_mapping),
    ReviewQualityConfig: dict(min_text_chars=_optional(_positive), spam_rule_id=_optional(_text),
        spam_rule_revision=_optional(_text), spam_parameters=_json_mapping,
        min_playtime_minutes=_optional(_duration), missing_playtime_policy=_choice('error', 'keep', 'drop')),
    ReviewEvidence: dict(user_id=_integer, item_id=_integer, source_event_id=_text,
        source_artifact_sha256=_digest, review_timestamp_ms=_integer,
        playtime_minutes=_optional(_duration), playtime_source_field=_optional(_text),
        playtime_source_unit=_optional(_text), playtime_basis=_choice('at_review', 'snapshot', 'unknown'),
        playtime_available_at_ms=_integer),
    ReviewQualityReport: dict(input_review_count=_integer, selected_review_count=_integer,
        rejected_review_count=_integer, reason_counts=_map(_integer), missing_playtime_count=_integer,
        items_with_selected_reviews=_integer, items_without_selected_reviews=_integer),
    ReviewDecision: dict(user_id=_integer, item_id=_integer, timestamp=_integer,
        source_text_sha256=_digest, kept=_boolean, rejection_reasons=_tuple(_text), missing_playtime=_boolean),
    ReviewSelection: dict(records=_tuple(_instance(ReviewRecord)), mapping_fingerprint=_text,
        train_fingerprint=_text, source_review_fingerprint=_text,
        quality_config=_instance(ReviewQualityConfig), quality_config_fingerprint=_digest,
        evidence_fingerprint=_digest, selection_fingerprint=_digest, report=_instance(ReviewQualityReport),
        decisions=_tuple(_instance(ReviewDecision)), evidence=_tuple(_instance(ReviewEvidence)),
        source_bundle_fingerprint=_optional(_digest), availability_validation=_json_mapping),
    ReviewCapSpec: dict(max_reviews_per_item=_optional(_positive),
        selection_policy=_choice('canonical_pair_order_v1', 'seeded_hash_v1'), random_seed=_integer),
    FeatureBuildSpec: dict(quality=_instance(ReviewQualityConfig), cap=_instance(ReviewCapSpec),
        encoder_name=_text, encoder_revision=_text, encoder_options=_json_mapping,
        aggregation=_choice('mean_normalized_reviews_then_l2/1')),
    ItemFeatureManifest: dict(feature_artifact_id=_digest, mapping_fingerprint=_text,
        train_fingerprint=_text, source_review_fingerprint=_text, quality_selection_fingerprint=_digest,
        training_review_fingerprint=_digest, build_spec=_instance(FeatureBuildSpec),
        num_items=_positive, dimension=_positive, matrix_dtype=_choice('<f8'), matrix_sha256=_digest,
        quality_selection_ref=_instance(ArtifactRef), feature_matrix_ref=_instance(ArtifactRef),
        selected_reviews_ref=_instance(ArtifactRef), schema_version=_choice('item_features/2.1')),
    ItemFeatureBundle: dict(features=_instance(ItemFeatures), manifest=_instance(ItemFeatureManifest),
        selected_reviews=_tuple(_instance(ReviewRecord))),
    BenchmarkVariantSpec: dict(variant_id=_text, model=_instance(ModelSpec),
        feature_build=_optional(_instance(FeatureBuildSpec)), feature_artifact_path=_optional(_text)),
    ServingModelSpec: dict(key=_text, model=_instance(ModelSpec), allow_cold_start_fallback=_boolean),
    ServiceFailure: dict(phase=_choice('load', 'recommend'), code=_text, message=_text),
    ServingModelInfo: dict(key=_text, model_id=_text, display_name=_text,
        status=_choice('ready', 'error'), supports_catalog_filters=_boolean,
        provenance=_json_mapping, load_seconds=_optional(_duration), error=_optional(_instance(ServiceFailure))),
    ModelRecommendationOutcome: dict(model=_instance(ServingModelInfo), status=_choice('ok', 'error'),
        recommendations=_tuple(_instance(RecommendationResult)), fallback_used=_optional(_boolean),
        elapsed_seconds=_optional(_duration), error=_optional(_instance(ServiceFailure))),
    RecommendationComparison: dict(request_id=_text, outcomes=_tuple(_instance(ModelRecommendationOutcome)),
        comparison_scope=_choice('matched', 'independent', 'unknown'), comparison_note=_text,
        execution_mode=_choice('sequential', 'parallel'), total_elapsed_seconds=_duration),
    ComparisonServiceConfig: dict(models=_tuple(_instance(ServingModelSpec)),
        execution_mode=_choice('sequential', 'parallel')),
}


def _manifest_check(obj):
    split_keys = {'train', 'validation', 'test'}
    for name in ('split_fingerprints', 'review_fingerprints', 'split_counts', 'timestamp_summary'):
        _require(set(getattr(obj, name)) == split_keys, f'{name} needs exactly the three split keys')
    _require(obj.train_fingerprint == obj.split_fingerprints['train'], 'train fingerprint mismatch')
    _unique([a.logical_name for a in obj.source_artifacts], 'source logical names')
    _unique([a.logical_name for a in obj.artifact_refs], 'artifact logical names')
    _unique([a.relative_path for a in obj.artifact_refs], 'artifact paths')
    _require(all(a.relative_path != 'manifest.json' for a in obj.artifact_refs),
             'manifest cannot contain its own checksum')
    for split in split_keys:
        counts = obj.split_counts[split]
        needed = {'interactions', 'positive', 'negative', 'active_users', 'reviews_with_text'}
        _require(needed <= counts.keys(), f'{split} has missing count fields')
        _require(counts['interactions'] == counts['positive'] + counts['negative'], 'label counts mismatch')
        _require(counts['reviews_with_text'] <= counts['interactions'], 'review count exceeds interactions')
        _require(counts['active_users'] <= obj.num_users, 'active users exceeds mapping')
        time = obj.timestamp_summary[split]
        needed = {'unit', 'unknown_sentinel', 'known_count', 'unknown_count', 'min_known_ms', 'max_known_ms'}
        _require(needed <= time.keys(), f'{split} has missing timestamp fields')
        _require(time['unit'] == 'unix_ms_utc' and _integer(time['unknown_sentinel']) == 0,
                 'invalid timestamp unit/sentinel')
        known, unknown = _integer(time['known_count']), _integer(time['unknown_count'])
        _require(known + unknown == counts['interactions'], 'timestamp counts mismatch')
        if known:
            _require(_positive(time['min_known_ms']) <= _positive(time['max_known_ms']), 'timestamp range reversed')
        else:
            _require(time['min_known_ms'] is None and time['max_known_ms'] is None, 'empty known range must be None')
    p = obj.preprocessing_spec
    for key in ('label_policy', 'id_normalization', 'dedup_policy', 'input_order',
                'timestamp_conversion', 'review_alignment', 'mapping_filter', 'native_fingerprint_abi'):
        _text(p.get(key))
    _tuple(_text)(p.get('timestamp_source'))
    s = obj.split_spec
    for key in ('strategy', 'scope', 'split_size_rule'):
        _text(s.get(key))
    val, test = _ratio(s.get('val_ratio')), _ratio(s.get('test_ratio'))
    _require(val + test < 1, 'train proportion must be positive')
    _integer(s.get('split_seed'))
    _positive(s.get('min_interactions'))
    _require('temporal' in s, 'split_spec.temporal must be declared, including null for random')


def _dataset_bundle_check(obj):
    for name in ('train', 'validation', 'test'):
        data = getattr(obj.splits, name)
        _require(getattr(data, 'split_name', None) == name, f'{name} split name mismatch')
        for attr in ('num_users', 'num_items'):
            _require(_positive(getattr(data, attr, None)) == getattr(obj.manifest, attr), f'{name}.{attr} mismatch')
        _require(getattr(data, 'mapping_fingerprint', None) == obj.manifest.mapping_fingerprint,
                 f'{name}.mapping_fingerprint mismatch')
        _require(getattr(data, 'fingerprint', None) == obj.manifest.split_fingerprints[name], 'split identity mismatch')
        _require(getattr(data, 'review_fingerprint', None) == obj.manifest.review_fingerprints[name], 'review identity mismatch')
    snapshot = DatasetSplits(obj.splits.train, obj.splits.validation, obj.splits.test,
                             _json_mapping(obj.splits.report))
    object.__setattr__(obj, 'splits', snapshot)


def _temporal_check(obj):
    if obj.scope == 'global_cutoff':
        _require(obj.train_end_ms is not None and obj.validation_end_ms is not None,
                 'global scope requires both cutoffs')
        _require(obj.train_end_ms < obj.validation_end_ms, 'cutoffs must increase')
    else:
        _require(obj.train_end_ms is None and obj.validation_end_ms is None,
                 'per_user scope must not declare global cutoffs')


def _model_spec_check(obj):
    _require((obj.mode == 'pretrained') == (obj.artifact_path is not None),
             'pretrained needs artifact_path; train must not declare it')


def _metric_definition_check(obj):
    _require((obj.family == 'ranking') == (obj.k is not None),
             'ranking requires K; score metrics must have K=None')
    _require(obj.name != 'AUC' or obj.family == 'score', 'AUC is a score metric without K')


def _observation_check(obj):
    _require((obj.value is None) == (obj.undefined_reason is not None),
             'defined values have no reason; undefined values require a reason')


def _score_value_check(obj):
    _observation_check(obj)
    if obj.metric_name == 'AUC':
        expected = ('no_positive' if obj.positive_count == 0 else
                    'no_negative' if obj.negative_count == 0 else None)
        _require(obj.undefined_reason == expected, 'AUC reason does not match support counts')


def _summary_check(obj):
    _require((obj.num_defined_users == 0) == (obj.value is None),
             'aggregate is None exactly when no user has a defined value')
    _require(sum(obj.undefined_reasons.values()) == obj.num_undefined_users,
             'undefined reasons do not match undefined count')
    _require(all(n > 0 for n in obj.undefined_reasons.values()), 'omit zero-count undefined reasons')


def _cohort_spec_check(obj):
    _require(all(n > 1 for n in obj.boundaries), 'cohort boundaries must exceed 1')
    _require(all(a < b for a, b in zip(obj.boundaries, obj.boundaries[1:])),
             'cohort boundaries must strictly increase')


def _cohort_summary_check(obj):
    upper = obj.positive_train_max_exclusive
    _require(upper is None or upper > obj.positive_train_min, 'invalid cohort interval')
    _unique([m.metric_name for m in obj.metrics], 'cohort metric names')
    for summary in obj.metrics:
        _require(summary.num_defined_users + summary.num_undefined_users == obj.num_users,
                 'cohort metric coverage mismatch')


def _items(value):
    result = _tuple(_integer)(value)
    _unique(result, 'item IDs')
    return result


def _snapshot_ranking(result):
    model_name, split_name = _text(result.model_name), _choice('validation', 'test')(result.split_name)
    metrics = _map(_ratio)(result.metrics)
    rows, skipped = [], []
    for old in _tuple(_instance(UserEvaluation))(result.per_user):
        uid, count = _integer(old.user_id), _integer(old.candidate_count)
        scores = _map(_ratio)(old.metrics)
        recommendations = _items(old.recommended_items)
        if not isinstance(old.relevant_items, frozenset):
            raise ValueError('legacy relevant_items must be frozenset')
        relevant = frozenset(_integer(i) for i in old.relevant_items)
        _require(len(recommendations) <= count and len(relevant) <= count, 'candidate count too small')
        _require(scores.keys() == metrics.keys(), 'legacy per-user metric keys mismatch')
        rows.append(UserEvaluation(uid, scores, recommendations, relevant, count))
    _unique([r.user_id for r in rows], 'evaluated user IDs')
    for old in _tuple(_instance(SkippedUser))(result.skipped_users):
        skipped.append(SkippedUser(_integer(old.user_id), _text(old.reason)))
    _unique([r.user_id for r in skipped], 'skipped user IDs')
    _require(not ({r.user_id for r in rows} & {r.user_id for r in skipped}), 'evaluated/skipped overlap')
    _require(bool(rows) == bool(metrics), 'legacy aggregate presence must match evaluated cohort')
    for name, value in metrics.items():
        _same_number(value, fsum(r.metrics[name] for r in rows) / len(rows), name)
    return EvaluationResult(model_name, split_name, metrics, tuple(rows), tuple(skipped),
                            _duration(result.fit_seconds), _duration(result.evaluate_seconds))


def _check_summary(summary, values, reasons):
    reasons = Counter(reasons)
    _require(summary.num_defined_users == len(values), 'defined-user count mismatch')
    _require(summary.num_undefined_users == sum(reasons.values()), 'undefined-user count mismatch')
    _require(dict(summary.undefined_reasons) == dict(reasons), 'undefined reason histogram mismatch')
    if values:
        _same_number(summary.value, fsum(values) / len(values), summary.metric_name)
    else:
        _require(summary.value is None, 'empty aggregate must be None')


def _report_check(obj):
    result = _snapshot_ranking(obj.ranking_result)
    object.__setattr__(obj, 'ranking_result', result)
    _require(bool(obj.metric_definitions), 'requested metric definitions must be declared')
    _unique([d.name for d in obj.metric_definitions], 'metric definition names')
    rank_names = {d.name for d in obj.metric_definitions if d.family == 'ranking'}
    score_names = {d.name for d in obj.metric_definitions if d.family == 'score'}
    _require(set(result.metrics) == (rank_names if result.per_user else set()),
             'ranking metric definitions mismatch')
    _require('AUC' not in result.metrics, 'AUC must not be stored in legacy ranking metrics')
    users = {r.user_id: r for r in result.per_user}
    max_k = max((d.k for d in obj.metric_definitions if d.family == 'ranking'), default=0)
    for user in users.values():
        _require(user.candidate_count > 0, 'zero-candidate users must be whole-user skipped')
        _require(len(user.recommended_items) == min(max_k, user.candidate_count),
                 'ranking must fill the requested available top-K')
    by_score = {}
    for row in obj.score_values:
        key = (row.user_id, row.metric_name)
        _require(key not in by_score, 'duplicate score row')
        _require(row.user_id in users and row.metric_name in score_names, 'unrequested score row/user')
        user = users[row.user_id]
        _require(row.positive_count == len(user.relevant_items), 'score positive support mismatch')
        _require(row.negative_count == user.candidate_count - len(user.relevant_items),
                 'score negative support mismatch')
        by_score[key] = row
    _require(len(by_score) == len(users) * len(score_names), 'missing score rows')
    summaries = {s.metric_name: s for s in obj.score_summaries}
    _require(len(summaries) == len(obj.score_summaries) and set(summaries) == score_names,
             'score summaries must match requested score definitions')
    for name, summary in summaries.items():
        rows = [by_score[(uid, name)] for uid in users]
        _check_summary(summary, [r.value for r in rows if r.value is not None],
                       [r.undefined_reason for r in rows if r.value is None])
    if not obj.cohort_summaries:
        _require(not obj.cohort_members, 'cohort members require cohort summaries')
        return
    _unique([g.cohort_id for g in obj.cohort_summaries], 'cohort IDs')
    members = {m.user_id: m.positive_train_count for m in obj.cohort_members}
    _require(len(members) == len(obj.cohort_members) and set(members) == set(users), 'cohort membership mismatch')
    cursor = 1
    for i, group in enumerate(obj.cohort_summaries):
        _require(group.positive_train_min == cursor, 'cohort intervals have gaps/overlap')
        upper = group.positive_train_max_exclusive
        _require((upper is None) == (i == len(obj.cohort_summaries) - 1), 'last cohort must end at infinity')
        cursor = upper
        ids = [uid for uid, count in members.items()
               if count >= group.positive_train_min and (upper is None or count < upper)]
        _require(group.num_users == len(ids), 'cohort user count mismatch')
        group_metrics = {s.metric_name: s for s in group.metrics}
        _require(set(group_metrics) == rank_names | score_names, 'cohort metric definitions mismatch')
        for name, summary in group_metrics.items():
            if name in rank_names:
                _check_summary(summary, [users[uid].metrics[name] for uid in ids], [])
            else:
                rows = [by_score[(uid, name)] for uid in ids]
                _check_summary(summary, [r.value for r in rows if r.value is not None],
                               [r.undefined_reason for r in rows if r.value is None])


def _run_info_check(obj):
    _unique(obj.model_names, 'run model names')


def _run_view_check(obj):
    _unique([d.name for d in obj.metric_definitions], 'view metric names')


_REASONS = ('too_short', 'spam', 'low_playtime', 'playtime_missing')


def _quality_config_check(obj):
    if obj.spam_rule_id is None:
        _require(obj.spam_rule_revision is None and not obj.spam_parameters,
                 'disabled spam rule must not declare revision/parameters')
    else:
        _require(obj.spam_rule_revision is not None, 'spam rule requires an immutable revision')
        _require(obj.spam_rule_revision.lower() not in {'main', 'master', 'latest'}, 'spam revision must be pinned')


def _evidence_check(obj):
    if obj.playtime_minutes is not None:
        _require(obj.playtime_source_field is not None and obj.playtime_source_unit is not None,
                 'known playtime requires source field and source unit')
    # A value can have known units while its observation time/basis is unknown.
    # Whether it is usable for filtering/strict temporal work is owner policy.


def _quality_report_check(obj):
    _require(obj.input_review_count == obj.selected_review_count + obj.rejected_review_count,
             'input review counts do not balance')
    _require(obj.missing_playtime_count <= obj.input_review_count, 'missing count exceeds input')
    _require(set(obj.reason_counts) <= set(_REASONS), 'unknown quality reason')
    _require(all(n <= obj.rejected_review_count for n in obj.reason_counts.values()),
             'individual rejection reason exceeds rejected count')
    _require(obj.items_with_selected_reviews <= obj.selected_review_count, 'item coverage exceeds reviews')


def _decision_check(obj):
    expected = tuple(r for r in _REASONS if r in obj.rejection_reasons)
    _require(obj.rejection_reasons == expected, 'reasons must be unique and in canonical order')
    _require(obj.kept == (not obj.rejection_reasons), 'kept flag contradicts reasons')
    _require('playtime_missing' not in obj.rejection_reasons or obj.missing_playtime,
             'playtime_missing requires unavailable playtime')
    _require(not (obj.missing_playtime and 'low_playtime' in obj.rejection_reasons),
             'unavailable playtime cannot also be known low playtime')


def _copy_review(review):
    return ReviewRecord(review.user_id, review.item_id, review.rating, review.timestamp, review.text)


def _selection_check(obj):
    records = tuple(_copy_review(r) for r in obj.records)
    object.__setattr__(obj, 'records', records)
    pairs = [(r.user_id, r.item_id) for r in records]
    decision_pairs = [(r.user_id, r.item_id) for r in obj.decisions]
    _unique(pairs, 'selected review pairs')
    _unique(decision_pairs, 'decision pairs')
    _unique([(r.user_id, r.item_id) for r in obj.evidence], 'evidence pairs')
    decisions = {(d.user_id, d.item_id): d for d in obj.decisions}
    for evidence in obj.evidence:
        decision = decisions.get((evidence.user_id, evidence.item_id))
        if decision is not None:
            _require(evidence.review_timestamp_ms == decision.timestamp,
                     'evidence/decision source timestamp mismatch')
    kept = {(d.user_id, d.item_id): d for d in obj.decisions if d.kept}
    _require(set(kept) == set(pairs), 'kept decisions must match selected review records')
    for review in records:
        decision = kept[(review.user_id, review.item_id)]
        _require(review.timestamp == decision.timestamp, 'review/decision timestamp mismatch')
        _require(sha256(review.text.encode('utf-8')).hexdigest() == decision.source_text_sha256,
                 'review/decision text checksum mismatch')
    report = obj.report
    _require(report.input_review_count == len(obj.decisions), 'decision coverage/input count mismatch')
    _require(report.selected_review_count == len(records), 'selected review count mismatch')
    reasons = Counter(r for d in obj.decisions for r in d.rejection_reasons)
    _require(dict(reasons) == {k: v for k, v in report.reason_counts.items() if v}, 'reason histogram mismatch')
    _require(report.missing_playtime_count == sum(d.missing_playtime for d in obj.decisions),
             'missing playtime count mismatch')
    _require(report.items_with_selected_reviews == len({r.item_id for r in records}), 'review item coverage mismatch')
    q = obj.quality_config
    if q.min_playtime_minutes is not None:
        for decision in obj.decisions:
            if decision.missing_playtime:
                _require(q.missing_playtime_policy != 'error',
                         'missing-playtime error policy cannot produce a selection with missing data')
                if q.missing_playtime_policy == 'drop':
                    _require('playtime_missing' in decision.rejection_reasons,
                             'missing-playtime drop policy must reject every missing decision')
    enabled = {'too_short': q.min_text_chars is not None, 'spam': q.spam_rule_id is not None,
               'low_playtime': q.min_playtime_minutes is not None,
               'playtime_missing': q.min_playtime_minutes is not None and q.missing_playtime_policy == 'drop'}
    _require(all(enabled[r] for r in reasons), 'rejection reason belongs to a disabled quality rule')
    if 'availability_verified' in obj.availability_validation:
        _boolean(obj.availability_validation['availability_verified'])


def _feature_spec_check(obj):
    _require(obj.encoder_revision.lower() not in {'main', 'master', 'latest'}, 'encoder revision must be pinned')


def _feature_manifest_check(obj):
    _require(obj.quality_selection_ref.relative_path not in {
        obj.feature_matrix_ref.relative_path, obj.selected_reviews_ref.relative_path}, 'feature payload paths conflict')
    _require(obj.feature_matrix_ref.relative_path != obj.selected_reviews_ref.relative_path,
             'matrix and selected-review paths must differ')
    if obj.feature_matrix_ref.records is not None:
        _require(obj.feature_matrix_ref.records == obj.num_items, 'matrix row count mismatch')


def _feature_bundle_check(obj):
    old = obj.features
    copied = ItemFeatures(old.values, old.item_ids, old.mapping_fingerprint,
                          old.train_fingerprint, old.text_fingerprint, old.encoder_name)
    object.__setattr__(obj, 'features', copied)
    m = obj.manifest
    _require(copied.mapping_fingerprint == m.mapping_fingerprint, 'feature mapping mismatch')
    _require(copied.train_fingerprint == m.train_fingerprint, 'feature train mismatch')
    _require(copied.text_fingerprint == m.source_review_fingerprint, 'source text fingerprint mismatch')
    _require(copied.encoder_name == f'{m.build_spec.encoder_name}@{m.build_spec.encoder_revision}', 'encoder identity mismatch')
    _require(copied.values.shape == (m.num_items, m.dimension), 'feature matrix shape mismatch')
    matrix = np.ascontiguousarray(copied.values, dtype='<f8')
    _require(sha256(memoryview(matrix).cast('B')).hexdigest() == m.matrix_sha256, 'feature matrix checksum mismatch')
    records = tuple(_copy_review(r) for r in obj.selected_reviews)
    object.__setattr__(obj, 'selected_reviews', records)
    _require(bool(records), 'text feature bundle requires at least one post-cap review')
    _unique([(r.user_id, r.item_id) for r in records], 'post-cap review pairs')
    _require(all(r.item_id < m.num_items for r in records), 'selected review item outside matrix')
    if m.selected_reviews_ref.records is not None:
        _require(m.selected_reviews_ref.records == len(records), 'post-cap payload record count mismatch')
    cap = m.build_spec.cap.max_reviews_per_item
    if cap is not None:
        _require(all(n <= cap for n in Counter(r.item_id for r in records).values()), 'review cap exceeded')


def _variant_check(obj):
    if obj.model.mode == 'pretrained':
        _require(obj.feature_build is None, 'pretrained cannot rebuild/replace text features')
    elif obj.feature_artifact_path is not None:
        _require(obj.feature_build is not None, 'loaded train features require an expected build spec')
    if obj.model.model_id in {'lightgcn', 'bpr', 'popularity', 'cornac_bpr', 'cornac_most_pop'}:
        _require(obj.feature_build is None and obj.feature_artifact_path is None, 'non-text variant cannot use text features')
    if obj.model.model_id in {'text_bpr', 'text-bpr'} and obj.model.mode == 'train':
        _require(obj.feature_build is not None, 'TextBPR train requires a feature build spec')


def _serving_spec_check(obj):
    _require(obj.model.mode == 'pretrained', 'serving requires a pretrained model; never fit at startup')


def _serving_info_check(obj):
    if obj.status == 'ready':
        _require(obj.error is None, 'ready model cannot have a load error')
    else:
        _require(obj.error is not None and obj.error.phase == 'load', 'error model requires load failure')


def _copy_recommendation(old):
    rank, game_id = _positive(old.rank), _text(old.game_id)
    title, genres = _text(old.title), _tuple(_text)(old.genres)
    score, price = _number(old.predicted_score), _optional(_duration)(old.price)
    _require(isinstance(old.developer, str) and isinstance(old.model_name, str), 'model/developer names must be strings')
    developer, model_name = old.developer, old.model_name
    fallback = _boolean(old.is_fallback)
    return RecommendationResult(rank, game_id, title, genres, score, price, developer, model_name, fallback)


def _outcome_check(obj):
    rows = tuple(_copy_recommendation(r) for r in obj.recommendations)
    object.__setattr__(obj, 'recommendations', rows)
    if obj.status == 'ok':
        _require(obj.model.status == 'ready' and obj.error is None, 'success requires a ready model without error')
        _require(obj.elapsed_seconds is not None, 'successful invocation requires measured duration')
        _unique([r.game_id for r in rows], 'recommended game IDs')
        _require(tuple(r.rank for r in rows) == tuple(range(1, len(rows) + 1)), 'ranks must be contiguous from 1')
        if rows:
            _require(obj.fallback_used is not None and all(r.is_fallback == obj.fallback_used for r in rows),
                     'fallback metadata contradicts recommendations')
    else:
        _require(not rows and obj.error is not None and obj.fallback_used is None,
                 'failed outcome must contain only an error, not recommendations/fallback')
        if obj.model.status == 'error':
            _require(obj.error.phase == 'load' and obj.elapsed_seconds is None, 'unavailable slot is a load failure')
        else:
            _require(obj.error.phase == 'recommend', 'ready slot failure must be recommendation-phase')


def _comparison_check(obj):
    _require(bool(obj.outcomes), 'comparison must include selected model outcomes')
    _unique([r.model.key for r in obj.outcomes], 'comparison slot keys')
    successes = sum(r.status == 'ok' for r in obj.outcomes)
    _require(successes >= 2 or obj.comparison_scope == 'unknown', 'fewer than two successes requires unknown scope')


def _comparison_config_check(obj):
    _require(bool(obj.models), 'configure at least one model')
    _unique([m.key for m in obj.models], 'serving slot keys')


_CROSS_CHECKS = {
    DatasetManifest: _manifest_check, DatasetBundle: _dataset_bundle_check,
    TemporalSplitSpec: _temporal_check, ModelSpec: _model_spec_check,
    MetricDefinition: _metric_definition_check, ScoreMetricObservation: _observation_check,
    ScoreMetricValue: _score_value_check, MetricSummary: _summary_check,
    CohortSpec: _cohort_spec_check, CohortSummary: _cohort_summary_check,
    EvaluationReport: _report_check, BenchmarkRunInfo: _run_info_check, BenchmarkRunView: _run_view_check,
    ReviewQualityConfig: _quality_config_check, ReviewEvidence: _evidence_check,
    ReviewQualityReport: _quality_report_check, ReviewDecision: _decision_check,
    ReviewSelection: _selection_check, FeatureBuildSpec: _feature_spec_check,
    ItemFeatureManifest: _feature_manifest_check, ItemFeatureBundle: _feature_bundle_check,
    BenchmarkVariantSpec: _variant_check, ServingModelSpec: _serving_spec_check,
    ServingModelInfo: _serving_info_check, ModelRecommendationOutcome: _outcome_check,
    RecommendationComparison: _comparison_check, ComparisonServiceConfig: _comparison_config_check,
}

_CONFIG_TYPES = {
    TemporalSplitSpec, ModelSpec, ModelCapabilities, MetricDefinition, CohortSpec,
    ReviewQualityConfig, ReviewCapSpec, FeatureBuildSpec, BenchmarkVariantSpec,
    ServingModelSpec, ComparisonServiceConfig,
}

__all__ = ['JSONValue', 'to_jsonable', 'canonical_sha256',
           *(kind.__name__ for kind in _SCHEMAS)]
