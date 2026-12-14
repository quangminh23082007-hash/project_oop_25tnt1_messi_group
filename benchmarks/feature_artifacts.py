"""Resolve, build and verify TRAIN-only TextBPR feature artifacts.

Install as benchmarks/feature_artifacts.py. Data owns quality/evidence rules;
Model owns review cap, frozen encoding, aggregation and feature persistence.
This module never substitutes the old naked-ItemFeatures builder for v2.1.

The runner calls preflight_variant_features and prepare_variant_features with
variant/context/artifact_store_root. Direct callers may additionally provide
real ReviewEvidence via evidence=...; None uses Data's optional public
load_train_review_evidence(context), otherwise evidence is genuinely absent.
Missing evidence follows Data's configured policy, never a fabricated zero.

Required owner APIs are imported lazily:
  src.data.artifacts.validate_dataset_bundle
  src.data.review_quality.select_train_reviews/save_review_selection/
      load_review_selection
  src.models.text_features.build_selected_item_features/
      validate_item_feature_bundle/save_item_feature_bundle/
      load_item_feature_bundle

BUILD also requires these explicit additional integration hooks. They are not
implemented by this file or claimed to exist in the old Data/Model modules:
  Data.validate_review_quality_config(train, quality, *, evidence,
                                      dataset_manifest) -> None
      validates rules/dependencies WITHOUT fitting a detector or selecting rows.
  Model.validate_feature_encoder_spec(FeatureBuildSpec) -> None
      validates a registered pinned encoder/options WITHOUT loading/downloading.
  Model.load_frozen_feature_encoder(FeatureBuildSpec) -> (encode_batch, info)
      info declares encoder_name, encoder_revision and encoder_options exactly;
      encode_batch performs inference only. If it exposes close(), it is closed
      after the build, including on failure. No encoder is loaded for LOAD.

Selection manifest payloads are a list of ArtifactRef objects. JSONL payloads
are canonical UTF-8/LF sorted by (item_id,user_id). The post-cap review digest
is canonical_sha256 of the sorted complete ReviewRecord list. Feature matrix
bytes are NPY v1.0, C order, little-endian float64, never pickle/object arrays.
Feature/selection IDs and all referenced file bytes are verified on reuse.

Explicit pretrained-feature audits are rejected until Model publishes a
verified native checkpoint dependency loader; saved features are never rebuilt
or replaced beneath pretrained weights by this orchestration module.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import fields, replace
from hashlib import sha256
from importlib import import_module
import io
import json
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np

from src.contracts.dto import ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, EmptyDatasetError
from src.contracts.extensions import (
    ArtifactRef, BenchmarkVariantSpec, DatasetBundle, FeatureBuildSpec,
    ItemFeatureBundle, ItemFeatureManifest, ReviewCapSpec, ReviewEvidence,
    ReviewQualityConfig, ReviewSelection, canonical_sha256, to_jsonable,
)


__all__ = ['preflight_variant_features', 'prepare_variant_features']
_TEXT_IDS = {'text_bpr', 'text-bpr'}


def _require(condition, message, error=DataValidationError):
    if not condition:
        raise error(message)


def _owner_api(module_name, names, owner):
    try:
        module = import_module(module_name)
    except ImportError as error:
        raise ConfigurationError(f'{owner} must provide {module_name} and its dependencies: {error}') from error
    functions = tuple(getattr(module, name, None) for name in names)
    _require(all(callable(function) for function in functions),
             f'{owner} must implement these public APIs: ' + ', '.join(f'{module_name}.{name}' for name in names),
             ConfigurationError)
    return functions


def _data_api(names):
    return _owner_api('src.data.review_quality', names, 'Data')


def _model_api(names):
    return _owner_api('src.models.text_features', names, 'Model')


def _json(value):
    return json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f'Duplicate artifact JSON key: {key}.')
        result[key] = value
    return result


def _read_object(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
        _require(isinstance(value, dict), f'{path.name} must contain a JSON object.')
        json.dumps(value, allow_nan=False)
        return value
    except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError) as error:
        raise DataValidationError(f'Cannot read valid finite artifact metadata: {path}.') from error


def _dto(kind, value):
    _require(isinstance(value, Mapping), f'Expected {kind.__name__} object fields.')
    _require(set(value).issubset({field.name for field in fields(kind)}), f'Unknown {kind.__name__} field.')
    try:
        return kind(**dict(value))
    except (TypeError, ValueError) as error:
        raise DataValidationError(f'Invalid {kind.__name__}: {error}') from error


def _feature_spec(value):
    _require(isinstance(value, Mapping), 'A feature manifest must declare its build_spec.')
    _require('quality' in value and 'cap' in value, 'Feature build_spec requires quality and cap.')
    return _dto(FeatureBuildSpec, {
        **value, 'quality': _dto(ReviewQualityConfig, value['quality']),
        'cap': _dto(ReviewCapSpec, value['cap']),
    })


def _file_info(path):
    _require(path.is_file(), f'Artifact payload is missing or not a regular file: {path}.')
    digest, size = sha256(), 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _within(path, root):
    path = Path(path).expanduser()
    resolved = (path if path.is_absolute() else root / path).resolve()
    _require(resolved.is_relative_to(root), f'Artifact path escapes its trusted directory: {path}.')
    return resolved


def _store_root(value):
    _require(isinstance(value, (str, Path)) and (not isinstance(value, str) or bool(value.strip())),
             'artifact_store_root must be a nonempty trusted directory path.', ConfigurationError)
    root = Path(value).expanduser().resolve()
    _require(not root.exists() or root.is_dir(), 'artifact_store_root is not a directory.', ConfigurationError)
    return root


def _verify_ref(ref, root, *, expected_name=None, forbidden=()):
    ref = replace(ref)
    if expected_name is not None:
        _require(ref.relative_path == expected_name, f'{ref.logical_name} must use {expected_name}.')
    path = _within(ref.relative_path, root)
    _require(path not in forbidden, 'A manifest must not reference itself as a payload.')
    digest, size = _file_info(path)
    _require((digest, size) == (ref.sha256, ref.size_bytes), f'Artifact checksum/size mismatch: {path}.')
    return path


def _jsonl_info(records):
    digest, size, count = sha256(), 0, 0
    for record in records:
        block = (_json(record) + '\n').encode('utf-8')
        digest.update(block)
        size += len(block)
        count += 1
    return digest.hexdigest(), size, count


def _verify_jsonl(ref, records):
    digest, size, count = _jsonl_info(records)
    _require((ref.sha256, ref.size_bytes) == (digest, size),
             f'{ref.logical_name} is not the declared canonical JSONL record payload.')
    _require(ref.records is None or ref.records == count, f'{ref.logical_name} record count mismatch.')


def _ordered(records):
    return tuple(sorted(records, key=lambda record: (record.item_id, record.user_id)))


def _source_state(context):
    return (context.manifest.bundle_fingerprint,
            tuple((getattr(context.splits, split).mapping_fingerprint,
                   getattr(context.splits, split).fingerprint,
                   getattr(context.splits, split).review_fingerprint)
                  for split in ('train', 'validation', 'test')))


def _validate_context(context):
    _require(isinstance(context, DatasetBundle),
             'Quality/cap features require a verified native DatasetBundle, not legacy prepared data.', ConfigurationError)
    validate, = _owner_api('src.data.artifacts', ('validate_dataset_bundle',), 'Data')
    validate(context)
    replace(context)
    return context.splits.train


def _assert_unchanged(context, state):
    _validate_context(context)
    _require(_source_state(context) == state, 'Feature preparation modified the frozen source dataset.')


def _variant_route(variant):
    _require(isinstance(variant, BenchmarkVariantSpec), 'variant must be a shared BenchmarkVariantSpec.', ConfigurationError)
    variant = replace(variant, model=replace(variant.model))
    requested = variant.feature_build is not None or variant.feature_artifact_path is not None
    if not requested:
        return variant, 'none'
    _require(variant.model.model_id in _TEXT_IDS, 'Only registered TextBPR variants use this feature path.', ConfigurationError)
    _require(variant.model.mode == 'train',
             'Pretrained feature audits require a verified native checkpoint dependency loader, which providers.py does not yet support. '
             'Do not rebuild or replace pretrained features.', ConfigurationError)
    _require(variant.feature_build is not None, 'Text training requires an expected FeatureBuildSpec.', ConfigurationError)
    return variant, 'load' if variant.feature_artifact_path is not None else 'build'


def _resolve_evidence(context, evidence):
    origin = 'explicit'
    if evidence is None:
        try:
            module = import_module('src.data.review_quality')
        except ImportError as error:
            raise ConfigurationError('Data must provide src.data.review_quality.') from error
        resolver = getattr(module, 'load_train_review_evidence', None)
        if resolver is not None:
            _require(callable(resolver), 'Data.load_train_review_evidence must be callable.', ConfigurationError)
            evidence, origin = resolver(context), 'data.load_train_review_evidence'
        else:
            evidence, origin = (), 'unavailable'
    _require(not isinstance(evidence, (str, bytes, bytearray, Mapping, Set)) and isinstance(evidence, Sequence),
             'Evidence must be an ordered sequence of shared ReviewEvidence.')
    _require(all(isinstance(record, ReviewEvidence) for record in evidence), 'Expected shared ReviewEvidence records.')
    records = _ordered(tuple(replace(record) for record in evidence))
    _require(len({(record.user_id, record.item_id) for record in records}) == len(records), 'Duplicate evidence pair.')
    train = context.splits.train
    source_hashes = {ref.sha256 for ref in context.manifest.source_artifacts}
    for record in records:
        _require(record.user_id < train.num_users and record.item_id < train.num_items, 'Evidence ID outside TRAIN mapping.')
        _require(record.source_artifact_sha256 in source_hashes,
                 'Evidence is not bound to a source artifact declared by the dataset bundle.')
    return records, origin


def _snapshot_selection(selection):
    _require(isinstance(selection, ReviewSelection), 'Data must return shared ReviewSelection.')
    return replace(selection, quality_config=replace(selection.quality_config), report=replace(selection.report),
                   decisions=tuple(replace(record) for record in selection.decisions),
                   evidence=tuple(replace(record) for record in selection.evidence))


def _validate_selection(selection, context, quality, *, expected_evidence=None):
    selection = _snapshot_selection(selection)
    train = context.splits.train
    _require((selection.mapping_fingerprint, selection.train_fingerprint, selection.source_review_fingerprint)
             == (train.mapping_fingerprint, train.fingerprint, train.review_fingerprint), 'Selection TRAIN identity mismatch.')
    _require(selection.source_bundle_fingerprint == context.manifest.bundle_fingerprint, 'Selection source bundle mismatch.')
    _require(selection.quality_config == quality, 'Selection quality configuration differs from the requested spec.')
    for label in ('records', 'evidence', 'decisions'):
        records = getattr(selection, label)
        _require(tuple(records) == _ordered(records), f'Selection {label} must use canonical item/user order.')
    if expected_evidence is not None:
        _require(selection.evidence == expected_evidence, 'Data selector changed the supplied evidence records.')
    quality_hash = canonical_sha256({'schema': 'review_quality/1', 'config': quality})
    evidence_hash = canonical_sha256({
        'schema': 'review_evidence/1', 'mapping_fingerprint': train.mapping_fingerprint,
        'train_fingerprint': train.fingerprint, 'source_review_fingerprint': train.review_fingerprint,
        'records': selection.evidence,
    })
    _require(selection.quality_config_fingerprint == quality_hash, 'Quality config fingerprint mismatch.')
    _require(selection.evidence_fingerprint == evidence_hash, 'Selection evidence fingerprint mismatch.')
    selected_hash = canonical_sha256({
        'schema': 'review_selection/2.1', 'source_bundle_fingerprint': selection.source_bundle_fingerprint,
        'mapping_fingerprint': train.mapping_fingerprint, 'train_fingerprint': train.fingerprint,
        'source_review_fingerprint': train.review_fingerprint, 'quality_config_fingerprint': quality_hash,
        'evidence_fingerprint': evidence_hash, 'availability_validation': selection.availability_validation,
        'records': selection.records,
    })
    _require(selection.selection_fingerprint == selected_hash, 'Selection fingerprint does not match its records/provenance.')
    originals = {}
    for record in train.iter_reviews():
        _require(isinstance(record, ReviewRecord), 'TRAIN reviews must be shared ReviewRecord objects.')
        pair = (record.user_id, record.item_id)
        _require(pair not in originals, 'TRAIN contains duplicate review pairs.')
        originals[pair] = record
    decisions = {(record.user_id, record.item_id): record for record in selection.decisions}
    _require(set(decisions) == set(originals), 'Quality decisions do not cover exactly all original TRAIN reviews.')
    for pair, decision in decisions.items():
        original = originals[pair]
        _require(decision.timestamp == original.timestamp
                 and decision.source_text_sha256 == sha256(original.text.encode('utf-8')).hexdigest(),
                 'A quality decision changed the source review timestamp/text.')
    for record in selection.records:
        _require(record == originals[(record.user_id, record.item_id)], 'Selected review is not its exact TRAIN source record.')
    _require(selection.report.items_without_selected_reviews
             == train.num_items - selection.report.items_with_selected_reviews, 'Selection item coverage mismatch.')
    source_hashes = {ref.sha256 for ref in context.manifest.source_artifacts}
    for record in selection.evidence:
        pair = (record.user_id, record.item_id)
        _require(pair in originals and record.review_timestamp_ms == originals[pair].timestamp,
                 'Evidence is not aligned to its original TRAIN review event.')
        _require(record.source_artifact_sha256 in source_hashes,
                 'Saved selection evidence is not bound to a declared dataset source artifact.')
    available = selection.availability_validation.get('availability_verified')
    _require(type(available) is bool, 'Selection must explicitly declare review availability verification.')
    if context.manifest.split_spec.get('strategy') == 'temporal':
        _require(available, 'Temporal text features require verified evidence/text availability as of TRAIN.')
    return selection


def _selection_ref(path, root, selection):
    path = _within(path, root)
    expected = root / 'review_selections' / selection.selection_fingerprint / 'selection_manifest.json'
    _require(path == expected.resolve(), 'Selection manifest is not at its immutable content-addressed store path.')
    digest, size = _file_info(path)
    return ArtifactRef('quality_selection', 'review_selection_manifest', path.relative_to(root).as_posix(), digest, size)


def _verify_selection_files(path, selection, root):
    reference = _selection_ref(path, root, selection)
    path = _within(path, root)
    raw = _read_object(path)
    keys = ('source_bundle_fingerprint', 'mapping_fingerprint', 'train_fingerprint', 'source_review_fingerprint',
            'quality_config', 'quality_config_fingerprint', 'evidence_fingerprint', 'selection_fingerprint',
            'availability_validation', 'report')
    _require(set(raw) == set(keys) | {'schema_version', 'identity_profile', 'payloads'}, 'Invalid selection manifest schema.')
    _require(raw['schema_version'] == 'review_selection/2.1' and raw['identity_profile'] == 'native_dataset_v1',
             'Unsupported selection manifest profile/version.')
    for name in keys:
        _require(raw[name] == to_jsonable(getattr(selection, name)), f'Selection manifest {name} mismatch.')
    _require(isinstance(raw['payloads'], list), 'Selection payloads must be a list of ArtifactRef objects.')
    refs = tuple(_dto(ArtifactRef, value) for value in raw['payloads'])
    by_name = {ref.logical_name: ref for ref in refs}
    _require(len(by_name) == len(refs) and {'selection', 'evidence', 'decisions'}.issubset(by_name),
             'Selection payload logical names are missing or duplicated.')
    _require(len({ref.relative_path for ref in refs}) == len(refs), 'Selection payload paths must be unique.')
    for ref in refs:
        _verify_ref(ref, path.parent, forbidden=(path,))
    for name, records, filename in (
        ('selection', selection.records, 'selection.jsonl'),
        ('evidence', selection.evidence, 'evidence.jsonl'),
        ('decisions', selection.decisions, 'decisions.jsonl'),
    ):
        _require(by_name[name].relative_path == filename, f'{name} payload must be named {filename}.')
        _verify_jsonl(by_name[name], records)
    return reference


def _manifest_from_json(value):
    _require(isinstance(value, Mapping), 'Feature manifest must be an object.')
    values = dict(value)
    _require('build_spec' in values, 'Feature manifest requires build_spec.')
    values['build_spec'] = _feature_spec(values['build_spec'])
    for name in ('quality_selection_ref', 'feature_matrix_ref', 'selected_reviews_ref'):
        _require(name in values, f'Feature manifest requires {name}.')
        values[name] = _dto(ArtifactRef, values[name])
    return _dto(ItemFeatureManifest, values)


def _verify_feature_manifest(path, context, expected, root):
    path = _within(path, root)
    manifest = _manifest_from_json(_read_object(path))
    expected_path = root / 'item_features' / manifest.feature_artifact_id / 'feature_manifest.json'
    _require(path == expected_path.resolve(), 'Feature manifest is not at its immutable content-addressed store path.')
    payload = to_jsonable(manifest)
    payload.pop('feature_artifact_id')
    _require(canonical_sha256(payload) == manifest.feature_artifact_id, 'Feature artifact ID does not match its manifest.')
    train = context.splits.train
    _require((manifest.mapping_fingerprint, manifest.train_fingerprint, manifest.source_review_fingerprint)
             == (train.mapping_fingerprint, train.fingerprint, train.review_fingerprint), 'Feature manifest TRAIN identity mismatch.')
    _require(manifest.build_spec == expected and manifest.num_items == train.num_items, 'Feature build spec/row count mismatch.')
    matrix_path = _verify_ref(manifest.feature_matrix_ref, path.parent, expected_name='features.npy', forbidden=(path,))
    _verify_ref(manifest.selected_reviews_ref, path.parent, expected_name='selected_reviews.jsonl', forbidden=(path,))
    _verify_ref(manifest.quality_selection_ref, root, forbidden=(path,))
    # Inspect header BEFORE invoking the Model loader. An owner implementation
    # must still use allow_pickle=False; an object/pickle payload never passes.
    try:
        with matrix_path.open('rb') as stream:
            _require(np.lib.format.read_magic(stream) == (1, 0), 'Features must use NPY version 1.0.')
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            expected_size = stream.tell() + manifest.num_items * manifest.dimension * 8
        _require(shape == (manifest.num_items, manifest.dimension) and not fortran and dtype.str == '<f8',
                 'Feature NPY header has an invalid shape/order/dtype.')
        _require(matrix_path.stat().st_size == expected_size, 'Feature NPY contains missing or trailing array bytes.')
    except (ValueError, TypeError, EOFError) as error:
        raise DataValidationError('Invalid feature NPY header.') from error
    return path, manifest


def _verify_npy_content(reference, values):
    matrix = np.ascontiguousarray(values, dtype='<f8')
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(matrix))
    digest = sha256(header.getvalue())
    digest.update(memoryview(matrix).cast('B'))
    _require((reference.sha256, reference.size_bytes) == (digest.hexdigest(), len(header.getvalue()) + matrix.nbytes),
             'Persisted feature NPY bytes do not match the canonical in-memory matrix.')
    _require(reference.records is None or reference.records == len(matrix), 'Feature matrix record count mismatch.')


def _validate_feature_bundle(bundle, context, selection, expected):
    _require(isinstance(bundle, ItemFeatureBundle), 'Model must return a shared ItemFeatureBundle.')
    bundle = replace(bundle, manifest=replace(bundle.manifest))
    train, manifest = context.splits.train, bundle.manifest
    _require(manifest.build_spec == expected and selection.quality_config == expected.quality,
             'Feature/quality build specification mismatch.')
    _require((manifest.mapping_fingerprint, manifest.train_fingerprint, manifest.source_review_fingerprint)
             == (train.mapping_fingerprint, train.fingerprint, train.review_fingerprint), 'Feature bundle TRAIN identity mismatch.')
    ordered_ids = tuple(train.item_mapper.to_raw(index) for index in range(train.num_items))
    _require(bundle.features.item_ids == ordered_ids, 'Feature matrix rows do not follow the frozen item mapping.')
    _require(manifest.quality_selection_fingerprint == selection.selection_fingerprint, 'Feature quality selection identity mismatch.')
    _require(bundle.selected_reviews == _ordered(bundle.selected_reviews), 'Post-cap records must use canonical item/user order.')
    kept = {(record.user_id, record.item_id): record for record in selection.records}
    for record in bundle.selected_reviews:
        _require(record == kept.get((record.user_id, record.item_id)), 'Post-cap review is not its exact quality-selected source record.')
    _require(canonical_sha256(bundle.selected_reviews) == manifest.training_review_fingerprint,
             'Post-cap training-review fingerprint mismatch.')
    _verify_jsonl(manifest.selected_reviews_ref, bundle.selected_reviews)
    _verify_npy_content(manifest.feature_matrix_ref, bundle.features.values)
    declared = to_jsonable(manifest)
    declared.pop('feature_artifact_id')
    _require(canonical_sha256(declared) == manifest.feature_artifact_id, 'Feature artifact ID mismatch.')
    validate, = _model_api(('validate_item_feature_bundle',))
    validate(bundle, train, selection, expected)
    return bundle


def _load_existing(path, context, expected, root, *, expected_evidence=None):
    path, manifest = _verify_feature_manifest(path, context, expected, root)
    selection_path = _verify_ref(manifest.quality_selection_ref, root)
    load_selection, = _data_api(('load_review_selection',))
    selection = _validate_selection(load_selection(selection_path, context.splits.train), context, expected.quality,
                                    expected_evidence=expected_evidence)
    reference = _verify_selection_files(selection_path, selection, root)
    _require((reference.relative_path, reference.sha256, reference.size_bytes)
             == (manifest.quality_selection_ref.relative_path, manifest.quality_selection_ref.sha256,
                 manifest.quality_selection_ref.size_bytes), 'Feature quality manifest reference mismatch.')
    load_features, = _model_api(('load_item_feature_bundle',))
    bundle = load_features(path, context.splits.train, expected, artifact_store_root=root)
    bundle = _validate_feature_bundle(bundle, context, selection, expected)
    _require(bundle.manifest == manifest, 'Feature loader returned a different artifact manifest.')
    return bundle, selection, path


def _inputs(variant, context, artifact_store_root, evidence):
    variant, route = _variant_route(variant)
    if route == 'none':
        return variant, route, None, None, (), 'not_used'
    root = _store_root(artifact_store_root)
    train = _validate_context(context)
    spec = variant.feature_build
    if route == 'load':
        _data_api(('load_review_selection',))
        _model_api(('load_item_feature_bundle', 'validate_item_feature_bundle'))
        records, origin = (_resolve_evidence(context, evidence) if evidence is not None else (None, 'artifact'))
        return variant, route, root, train, records, origin
    _data_api(('select_train_reviews', 'save_review_selection', 'load_review_selection', 'validate_review_quality_config'))
    _model_api(('build_selected_item_features', 'validate_item_feature_bundle', 'save_item_feature_bundle',
                'load_item_feature_bundle', 'validate_feature_encoder_spec', 'load_frozen_feature_encoder'))
    records, origin = _resolve_evidence(context, evidence)
    state = _source_state(context)
    validate_quality, = _data_api(('validate_review_quality_config',))
    validate_encoder, = _model_api(('validate_feature_encoder_spec',))
    validate_quality(train, spec.quality, evidence=records, dataset_manifest=context.manifest)
    validate_encoder(spec)
    batch_size = spec.encoder_options.get('batch_size', 32)
    _require(not isinstance(batch_size, (bool, np.bool_)) and isinstance(batch_size, Integral) and batch_size > 0,
             'Encoder batch_size must be a positive integer.', ConfigurationError)
    _assert_unchanged(context, state)
    return variant, route, root, train, records, origin


def preflight_variant_features(variant: BenchmarkVariantSpec, context, *, artifact_store_root, evidence=None) -> None:
    """Validate without selection, encoder loading, persistence or model fitting.

    An existing feature artifact is fully loaded/verified but never encoded.
    Fresh build preflight requires the owner's explicit no-fit validators.
    """
    variant, route, root, _, records, _ = _inputs(variant, context, artifact_store_root, evidence)
    if route == 'load':
        state = _source_state(context)
        _load_existing(variant.feature_artifact_path, context, variant.feature_build, root, expected_evidence=records)
        _assert_unchanged(context, state)


def _metadata(bundle, selection, path, root, origin, seconds, encoder_info=None):
    meta = {
        'feature_source': origin, 'feature_artifact_id': bundle.manifest.feature_artifact_id,
        'feature_manifest_path': str(path), 'feature_manifest_sha256': _file_info(path)[0],
        'quality_selection_fingerprint': selection.selection_fingerprint,
        'quality_selection_manifest_path': str(_within(bundle.manifest.quality_selection_ref.relative_path, root)),
        'source_bundle_fingerprint': selection.source_bundle_fingerprint,
        'mapping_fingerprint': selection.mapping_fingerprint, 'train_fingerprint': selection.train_fingerprint,
        'source_review_fingerprint': selection.source_review_fingerprint,
        'training_review_fingerprint': bundle.manifest.training_review_fingerprint,
        'build_spec': to_jsonable(bundle.manifest.build_spec), 'quality_report': to_jsonable(selection.report),
        'availability_validation': to_jsonable(selection.availability_validation),
        'post_cap_review_count': len(bundle.selected_reviews),
        'items_with_text': len({review.item_id for review in bundle.selected_reviews}),
        'items_without_text': bundle.manifest.num_items - len({review.item_id for review in bundle.selected_reviews}),
        'zero_feature_rows': int(np.count_nonzero(np.all(bundle.features.values == 0, axis=1))),
        'dimension': bundle.manifest.dimension, 'matrix_dtype': bundle.manifest.matrix_dtype,
        'evidence_count': len(selection.evidence), 'feature_build_seconds': seconds,
    }
    if encoder_info is not None:
        meta['encoder_info'] = to_jsonable(encoder_info)
    return meta


def prepare_variant_features(variant: BenchmarkVariantSpec, context, *, artifact_store_root, evidence=None):
    """Return the verified feature bundle plus JSON provenance for one variant."""
    started = perf_counter()
    variant, route, root, train, records, evidence_origin = _inputs(variant, context, artifact_store_root, evidence)
    if route == 'none':
        return None, {}
    state = _source_state(context)
    if route == 'load':
        bundle, selection, path = _load_existing(variant.feature_artifact_path, context, variant.feature_build,
                                                root, expected_evidence=records)
        _assert_unchanged(context, state)
        meta = _metadata(bundle, selection, path, root, 'loaded', perf_counter() - started)
        meta['evidence_resolution'] = evidence_origin
        return bundle, meta
    spec = variant.feature_build
    select, save_selection, load_selection = _data_api(('select_train_reviews', 'save_review_selection', 'load_review_selection'))
    selection = _validate_selection(
        select(train, spec.quality, evidence=records, dataset_manifest=context.manifest),
        context, spec.quality, expected_evidence=records)
    _assert_unchanged(context, state)
    path = _within(save_selection(selection, artifact_store_root=root), root)
    selection_ref = _verify_selection_files(path, selection, root)
    reloaded_selection = _validate_selection(load_selection(path, train), context, spec.quality, expected_evidence=records)
    _require(reloaded_selection == selection, 'Persisted quality selection does not round-trip exactly.')
    if not selection.records:
        raise EmptyDatasetError('Quality selection contains no TRAIN reviews; TextBPR features cannot be built.')
    load_encoder, build_features, save_features = _model_api(
        ('load_frozen_feature_encoder', 'build_selected_item_features', 'save_item_feature_bundle'))
    result = load_encoder(spec)
    _require(isinstance(result, tuple) and len(result) == 2,
             'Model.load_frozen_feature_encoder must return (encode_batch, JSON info).', ConfigurationError)
    encode_batch, encoder_info = result
    close = getattr(encode_batch, 'close', None)
    try:
        _require(callable(encode_batch) and isinstance(encoder_info, Mapping),
                 'Model.load_frozen_feature_encoder must return (encode_batch, JSON info).', ConfigurationError)
        info = to_jsonable(encoder_info)
        _require(info.get('encoder_name') == spec.encoder_name and info.get('encoder_revision') == spec.encoder_revision
                 and info.get('encoder_options') == to_jsonable(spec.encoder_options),
                 'Loaded encoder identity/options do not match the pinned FeatureBuildSpec.')
        if 'resolved_revision' in info:
            _require(info['resolved_revision'] == spec.encoder_revision, 'Encoder resolved a different revision.')
        bundle = build_features(
            train, selection, encode_batch, cap_spec=spec.cap, artifact_store_root=root,
            quality_selection_ref=selection_ref, encoder_name=spec.encoder_name,
            encoder_revision=spec.encoder_revision, encoder_options=spec.encoder_options,
            batch_size=int(spec.encoder_options.get('batch_size', 32)))
        bundle = _validate_feature_bundle(bundle, context, selection, spec)
        actual_ref = bundle.manifest.quality_selection_ref
        _require((actual_ref.relative_path, actual_ref.sha256, actual_ref.size_bytes)
                 == (selection_ref.relative_path, selection_ref.sha256, selection_ref.size_bytes),
                 'Feature builder changed the verified quality-selection reference.')
        _assert_unchanged(context, state)
    finally:
        if callable(close):
            close()
    feature_path = _within(save_features(bundle, artifact_store_root=root), root)
    loaded, reloaded_selection, feature_path = _load_existing(feature_path, context, spec, root, expected_evidence=records)
    _require(loaded.manifest == bundle.manifest, 'Saved feature bundle changed its declared identity.')
    _assert_unchanged(context, state)
    meta = _metadata(loaded, reloaded_selection, feature_path, root, 'built', perf_counter() - started, info)
    meta['evidence_resolution'] = evidence_origin
    return loaded, meta
