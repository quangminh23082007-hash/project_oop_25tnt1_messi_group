"""Versioned TRAIN-only review features; legacy feature builders stay unchanged.

Data owns review quality decisions. This module consumes their published selection,
applies the Model-owned deterministic cap, and verifies immutable feature payloads.
No evaluation or serving code, model weights, or dataset splits are changed here.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import io
import json
from numbers import Integral
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from src.contracts.dto import ItemFeatures, ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, EmptyDatasetError
from src.contracts.extensions import (
    ArtifactRef, FeatureBuildSpec, ItemFeatureBundle, ItemFeatureManifest,
    ReviewCapSpec, ReviewQualityConfig, ReviewSelection, canonical_sha256, to_jsonable,
)
from ._adapter import training_pairs


def _require(condition, message, error=DataValidationError):
    if not condition:
        raise error(message)


def _json(value):
    return json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _jsonl(records):
    for record in records:
        yield _json(record) + b"\n"


def _payload_ref(name, role, path, blocks, records=None):
    digest, size = sha256(), 0
    for block in blocks:
        digest.update(block)
        size += len(block)
    return ArtifactRef(name, role, path, digest.hexdigest(), size, records)


def _npy_blocks(values):
    matrix = np.ascontiguousarray(values, dtype="<f8")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(matrix))
    yield header.getvalue()
    yield memoryview(matrix).cast("B")


def _root(value):
    _require(isinstance(value, (str, Path)) and str(value).strip(),
             "artifact_store_root must be a trusted directory", ConfigurationError)
    path = Path(value).expanduser().resolve()
    _require(not path.exists() or path.is_dir(), "artifact_store_root is not a directory")
    return path


def _within(path, root):
    path = Path(path)
    resolved = (path if path.is_absolute() else root / path).resolve()
    _require(resolved.is_relative_to(root), "Artifact path escapes the trusted directory")
    return resolved


def _file_ref(ref, root):
    _require(isinstance(ref, ArtifactRef), "Expected a shared ArtifactRef")
    ref = replace(ref)
    path = _within(ref.relative_path, root)
    _require(path.is_file(), f"Missing artifact payload: {path}")
    with path.open("rb") as stream:
        actual = _payload_ref(ref.logical_name, ref.role, ref.relative_path,
                              iter(lambda: stream.read(1024 * 1024), b""), ref.records)
    _require(actual == ref, f"Artifact checksum/size mismatch: {path}")
    return path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate artifact JSON key: {key}")
        result[key] = value
    return result


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        _require(isinstance(value, dict), "Artifact metadata must be a JSON object")
        _json(value)
        return value
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise DataValidationError(f"Cannot read valid artifact metadata: {path}") from exc


def _load_selection(ref, root, train):
    path = _file_ref(ref, root)
    try:
        loader = getattr(import_module("src.data.review_quality"), "load_review_selection")
    except (ImportError, AttributeError) as exc:
        raise ConfigurationError("Data must provide load_review_selection before native text features can run") from exc
    selection = loader(path, train)
    _require(isinstance(selection, ReviewSelection), "Data must return shared ReviewSelection")
    expected = root / "review_selections" / selection.selection_fingerprint / "selection_manifest.json"
    _require(path == expected.resolve(), "Quality selection must use its immutable store path")
    return replace(selection)


def _check_selection(train, selection):
    _require(isinstance(selection, ReviewSelection), "Expected shared ReviewSelection")
    selection = replace(selection)
    _require((selection.mapping_fingerprint, selection.train_fingerprint, selection.source_review_fingerprint)
             == (train.mapping_fingerprint, train.fingerprint, train.review_fingerprint),
             "Quality selection does not belong to this TRAIN source")
    for name in ("records", "decisions", "evidence"):
        rows = getattr(selection, name)
        _require(rows == tuple(sorted(rows, key=lambda r: (r.item_id, r.user_id))),
                 f"Quality selection {name} must use canonical item/user order")
    quality_hash = canonical_sha256({"schema": "review_quality/1", "config": selection.quality_config})
    evidence_hash = canonical_sha256({
        "schema": "review_evidence/1", "mapping_fingerprint": train.mapping_fingerprint,
        "train_fingerprint": train.fingerprint, "source_review_fingerprint": train.review_fingerprint,
        "records": selection.evidence,
    })
    _require(selection.quality_config_fingerprint == quality_hash, "Quality config fingerprint mismatch")
    _require(selection.evidence_fingerprint == evidence_hash, "Quality evidence fingerprint mismatch")
    identity = {
        "schema": "review_selection/2.1", "source_bundle_fingerprint": selection.source_bundle_fingerprint,
        "mapping_fingerprint": train.mapping_fingerprint, "train_fingerprint": train.fingerprint,
        "source_review_fingerprint": train.review_fingerprint, "quality_config_fingerprint": quality_hash,
        "evidence_fingerprint": evidence_hash, "availability_validation": selection.availability_validation,
        "records": selection.records,
    }
    _require(selection.selection_fingerprint == canonical_sha256(identity), "Quality selection fingerprint mismatch")
    interactions = {(r.user_id, r.item_id): (r.rating, r.timestamp) for r in train.interactions}
    originals = {}
    for record in train.iter_reviews():
        _require(isinstance(record, ReviewRecord), "TRAIN reviews must be shared ReviewRecord values")
        pair = record.user_id, record.item_id
        _require(pair not in originals, "Duplicate TRAIN review pair")
        _require(interactions.get(pair) == (record.rating, record.timestamp),
                 "TRAIN review pair/label/timestamp is not its TRAIN interaction")
        originals[pair] = record
    decisions = {(d.user_id, d.item_id): d for d in selection.decisions}
    _require(set(decisions) == set(originals), "Quality decisions must cover every TRAIN review exactly once")
    for pair, original in originals.items():
        decision = decisions[pair]
        _require((decision.timestamp, decision.source_text_sha256)
                 == (original.timestamp, sha256(original.text.encode("utf-8")).hexdigest()),
                 "Quality decision does not match its original TRAIN review")
    for record in selection.records:
        _require(record == originals.get((record.user_id, record.item_id)),
                 "Quality-selected review is not its exact original TRAIN record")
    for evidence in selection.evidence:
        original = originals.get((evidence.user_id, evidence.item_id))
        _require(original is not None and evidence.review_timestamp_ms == original.timestamp,
                 "Quality evidence does not match its original TRAIN review event")
    _require(selection.report.items_without_selected_reviews
             == train.num_items - len({r.item_id for r in selection.records}), "Quality report item coverage mismatch")
    return selection


def _cap_reviews(train, selection, cap):
    _require(isinstance(cap, ReviewCapSpec), "Expected shared ReviewCapSpec", ConfigurationError)
    cap = replace(cap)
    groups = defaultdict(list)
    for record in selection.records:
        groups[record.item_id].append(record)

    def key(record):
        user = train.user_mapper.to_raw(record.user_id)
        if cap.selection_policy == "canonical_pair_order_v1":
            return user
        # The hash includes original text, never cleaned/rewritten text. Neither
        # cap nor batch size enters the key, so increasing a cap nests subsets.
        digest = canonical_sha256({
            "seed": cap.random_seed, "raw_user_id": user,
            "raw_item_id": train.item_mapper.to_raw(record.item_id),
            "timestamp": record.timestamp,
            "source_text_sha256": sha256(record.text.encode("utf-8")).hexdigest(),
        })
        return digest, user

    chosen = []
    for rows in groups.values():
        chosen.extend(sorted(rows, key=key)[:cap.max_reviews_per_item])
    return tuple(sorted(chosen, key=lambda r: (r.item_id, r.user_id)))


def _check_content(bundle):
    _require(isinstance(bundle, ItemFeatureBundle), "Expected shared ItemFeatureBundle")
    bundle = replace(bundle, manifest=replace(bundle.manifest))
    m, values = bundle.manifest, bundle.features.values
    _require(m.schema_version == "item_features/2.1" and m.matrix_dtype == "<f8",
             "Unsupported feature schema or matrix dtype")
    _require(m.build_spec.aggregation == "mean_normalized_reviews_then_l2/1", "Unsupported feature aggregation")
    _require(bundle.selected_reviews == tuple(sorted(bundle.selected_reviews, key=lambda r: (r.item_id, r.user_id))),
             "Post-cap reviews must use canonical item/user order")
    _require(m.training_review_fingerprint == canonical_sha256(bundle.selected_reviews), "Post-cap review identity mismatch")
    norms = np.linalg.norm(values, axis=1)
    _require(np.all(np.isclose(norms, 1.0, rtol=1e-10, atol=1e-10) | (norms == 0)),
             "Item feature rows must be normalized or zero")
    covered = {r.item_id for r in bundle.selected_reviews}
    missing = [i for i in range(m.num_items) if i not in covered]
    _require(not missing or np.all(values[missing] == 0), "Items without selected reviews must have zero features")
    _require(m.feature_matrix_ref == _payload_ref("features", "item_feature_matrix", "features.npy",
                                                   _npy_blocks(values), m.num_items), "Canonical NPY payload mismatch")
    _require(m.selected_reviews_ref == _payload_ref("selected_reviews", "selected_train_reviews", "selected_reviews.jsonl",
                                                   _jsonl(bundle.selected_reviews), len(bundle.selected_reviews)),
             "Canonical selected-review payload mismatch")
    identity = to_jsonable(m)
    identity.pop("feature_artifact_id")
    _require(canonical_sha256(identity) == m.feature_artifact_id, "Feature artifact identity mismatch")
    return bundle


def build_selected_item_features(train_dataset, selection, encode_batch, *, cap_spec,
                                artifact_store_root, quality_selection_ref, encoder_name,
                                encoder_revision, encoder_options, batch_size=32):
    """Build v2.1 features from a verified, already published Data selection."""
    training_pairs(train_dataset)
    _require(callable(encode_batch), "encode_batch must be a frozen inference callable", ConfigurationError)
    _require(isinstance(batch_size, Integral) and not isinstance(batch_size, (bool, np.bool_)) and batch_size > 0,
             "batch_size must be a positive integer", ConfigurationError)
    selection = _check_selection(train_dataset, selection)
    spec = FeatureBuildSpec(selection.quality_config, cap_spec, encoder_name, encoder_revision, encoder_options)
    _require("batch_size" not in spec.encoder_options or spec.encoder_options["batch_size"] == batch_size,
             "Encoder batch_size differs from the declared build specification", ConfigurationError)
    root = _root(artifact_store_root)
    _require(_load_selection(quality_selection_ref, root, train_dataset) == selection,
             "Published quality selection differs from the supplied selection")
    selected = _cap_reviews(train_dataset, selection, cap_spec)
    if not selected:
        raise EmptyDatasetError("No reviews remain after quality/cap selection")
    sums = None
    for start in range(0, len(selected), batch_size):
        batch = selected[start:start + batch_size]
        try:
            vectors = np.asarray(encode_batch([record.text for record in batch]))
            _require(vectors.dtype.kind in "fiu" and vectors.ndim == 2 and vectors.shape[0] == len(batch)
                     and vectors.shape[1] > 0 and np.isfinite(vectors).all(), "Encoder must return finite real batch vectors")
            vectors = vectors.astype(np.float64)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            _require(np.isfinite(norms).all() and np.all(norms > 0), "Invalid or zero review embedding")
            vectors /= norms
        except (TypeError, ValueError, RuntimeError) as exc:
            raise DataValidationError(f"Frozen review encoder failed: {exc}") from exc
        if sums is None:
            sums = np.zeros((train_dataset.num_items, vectors.shape[1]), dtype="<f8")
        _require(vectors.shape[1] == sums.shape[1], "Encoder dimension changed between batches")
        np.add.at(sums, [r.item_id for r in batch], vectors)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    np.divide(sums, norms, out=sums, where=norms > 0)
    features = ItemFeatures(sums, tuple(train_dataset.item_mapper.to_raw(i) for i in range(train_dataset.num_items)),
                            train_dataset.mapping_fingerprint, train_dataset.fingerprint,
                            train_dataset.review_fingerprint, f"{encoder_name}@{encoder_revision}")
    manifest = ItemFeatureManifest(
        "0" * 64, train_dataset.mapping_fingerprint, train_dataset.fingerprint, train_dataset.review_fingerprint,
        selection.selection_fingerprint, canonical_sha256(selected), spec, len(sums), sums.shape[1], "<f8",
        sha256(memoryview(np.ascontiguousarray(sums, dtype="<f8")).cast("B")).hexdigest(), quality_selection_ref,
        _payload_ref("features", "item_feature_matrix", "features.npy", _npy_blocks(sums), len(sums)),
        _payload_ref("selected_reviews", "selected_train_reviews", "selected_reviews.jsonl", _jsonl(selected), len(selected)))
    identity = to_jsonable(manifest)
    identity.pop("feature_artifact_id")
    bundle = ItemFeatureBundle(features, replace(manifest, feature_artifact_id=canonical_sha256(identity)), selected)
    validate_item_feature_bundle(bundle, train_dataset, selection, spec)
    return bundle


def validate_item_feature_bundle(bundle, train_dataset, selection, expected_spec):
    """Recheck source, exact deterministic cap, matrix and canonical payload IDs."""
    training_pairs(train_dataset)
    _require(isinstance(expected_spec, FeatureBuildSpec), "Expected shared FeatureBuildSpec", ConfigurationError)
    expected_spec = replace(expected_spec)
    selection = _check_selection(train_dataset, selection)
    bundle = _check_content(bundle)
    m = bundle.manifest
    _require(m.build_spec == expected_spec and selection.quality_config == expected_spec.quality,
             "Feature/quality build spec mismatch")
    _require((m.mapping_fingerprint, m.train_fingerprint, m.source_review_fingerprint)
             == (train_dataset.mapping_fingerprint, train_dataset.fingerprint, train_dataset.review_fingerprint),
             "Feature source identity does not match TRAIN")
    _require(m.num_items == train_dataset.num_items and bundle.features.item_ids
             == tuple(train_dataset.item_mapper.to_raw(i) for i in range(train_dataset.num_items)),
             "Feature rows do not match the frozen TRAIN item mapping")
    _require(m.quality_selection_fingerprint == selection.selection_fingerprint, "Quality selection identity mismatch")
    _require(bundle.selected_reviews == _cap_reviews(train_dataset, selection, expected_spec.cap),
             "Selected reviews do not follow the declared deterministic cap policy")


def _immutable_write(path, blocks):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            for block in blocks:
                _require(stream.read(len(block)) == block, f"Immutable artifact already contains different bytes: {path}")
            _require(not stream.read(1), f"Immutable artifact contains trailing bytes: {path}")
        return
    # Stage complete bytes first. An interrupted build must not leave a partial
    # final payload which then poisons every retry of this content-addressed ID.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".feature-", delete=False) as stream:
            temporary = Path(stream.name)
            for block in blocks:
                stream.write(block)
        try:
            # link is atomic and fails if another producer published this path;
            # unlike replace/Unix rename, it cannot overwrite immutable bytes.
            os.link(temporary, path)
        except FileExistsError:
            with temporary.open("rb") as staged, path.open("rb") as existing:
                for block in iter(lambda: staged.read(1024 * 1024), b""):
                    _require(existing.read(len(block)) == block, f"Conflicting immutable artifact: {path}")
                _require(not existing.read(1), f"Immutable artifact contains trailing bytes: {path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_item_feature_bundle(bundle, *, artifact_store_root):
    """Persist canonical payloads then the manifest; never overwrite other bytes."""
    bundle = _check_content(bundle)
    root = _root(artifact_store_root)
    m = bundle.manifest
    selection_path = _file_ref(m.quality_selection_ref, root)
    _require(selection_path == _within(Path("review_selections") / m.quality_selection_fingerprint
                                       / "selection_manifest.json", root),
             "Quality selection reference does not use the declared immutable path")
    selection_metadata = _read_json(selection_path)
    for name, expected in (("selection_fingerprint", m.quality_selection_fingerprint),
                           ("mapping_fingerprint", m.mapping_fingerprint),
                           ("train_fingerprint", m.train_fingerprint),
                           ("source_review_fingerprint", m.source_review_fingerprint),
                           ("quality_config", to_jsonable(m.build_spec.quality))):
        _require(selection_metadata.get(name) == expected, f"Published quality selection {name} mismatch")
    folder = _within(Path("item_features") / bundle.manifest.feature_artifact_id, root)
    for name, blocks in (("features.npy", _npy_blocks(bundle.features.values)),
                          ("selected_reviews.jsonl", _jsonl(bundle.selected_reviews)),
                          ("feature_manifest.json", (_json(bundle.manifest) + b"\n",))):
        _immutable_write(_within(name, folder), blocks)
    return folder / "feature_manifest.json"


def load_item_feature_bundle(manifest_path, train_dataset, expected_spec, *, artifact_store_root):
    """Load without pickle/encoding and reverify full source/selection provenance."""
    root = _root(artifact_store_root)
    path = _within(manifest_path, root)
    try:
        raw = _read_json(path)
        spec = raw["build_spec"]
        raw["build_spec"] = FeatureBuildSpec(**{**spec, "quality": ReviewQualityConfig(**spec["quality"]),
                                               "cap": ReviewCapSpec(**spec["cap"])})
        for key in ("quality_selection_ref", "feature_matrix_ref", "selected_reviews_ref"):
            raw[key] = ArtifactRef(**raw[key])
        m = ItemFeatureManifest(**raw)
        _require(path == _within(Path("item_features") / m.feature_artifact_id / "feature_manifest.json", root),
                 "Feature manifest is not at its immutable store path")
        matrix_path = _file_ref(m.feature_matrix_ref, path.parent)
        review_path = _file_ref(m.selected_reviews_ref, path.parent)
        with matrix_path.open("rb") as stream:
            _require(np.lib.format.read_magic(stream) == (1, 0), "Expected NPY version 1.0")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            _require(shape == (m.num_items, m.dimension) and not fortran and dtype.str == "<f8",
                     "Feature NPY shape/order/dtype mismatch")
            _require(matrix_path.stat().st_size == stream.tell() + m.num_items * m.dimension * 8,
                     "Feature NPY has missing or trailing bytes")
        values = np.load(matrix_path, allow_pickle=False)
        with review_path.open(encoding="utf-8") as stream:
            selected = tuple(ReviewRecord(**json.loads(line, object_pairs_hook=_unique_object)) for line in stream)
        features = ItemFeatures(values, tuple(train_dataset.item_mapper.to_raw(i) for i in range(train_dataset.num_items)),
                                m.mapping_fingerprint, m.train_fingerprint, m.source_review_fingerprint,
                                f"{m.build_spec.encoder_name}@{m.build_spec.encoder_revision}")
        bundle = ItemFeatureBundle(features, m, selected)
        selection = _load_selection(m.quality_selection_ref, root, train_dataset)
        validate_item_feature_bundle(bundle, train_dataset, selection, expected_spec)
        return bundle
    except (OSError, TypeError, ValueError, KeyError, UnicodeError, EOFError) as exc:
        raise DataValidationError(f"Cannot load a verified item feature bundle: {exc}") from exc


_ENCODER_OPTIONS = {"device", "max_tokens", "embedding_dimension", "local_files_only", "batch_size",
                    "pooling", "padding_side", "prompt", "aggregation"}


def validate_feature_encoder_spec(spec):
    """No imports/downloads of model weights: check the static registered profile."""
    _require(isinstance(spec, FeatureBuildSpec), "Expected shared FeatureBuildSpec", ConfigurationError)
    spec = replace(spec)
    from ._array.text_features import QWEN_DIMENSIONS, _qwen_dimensions
    _require(spec.encoder_name in QWEN_DIMENSIONS, "Only the registered Qwen3 embedding family is supported", ConfigurationError)
    _require(re.fullmatch(r"[0-9a-fA-F]{40}", spec.encoder_revision) is not None,
             "Native encoder revision must be an immutable 40-character Hugging Face commit", ConfigurationError)
    options = spec.encoder_options
    _require(not set(options) - _ENCODER_OPTIONS, "Unsupported frozen encoder option", ConfigurationError)
    try:
        _qwen_dimensions(spec.encoder_name, options.get("max_tokens", 256), options.get("embedding_dimension"))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from exc
    batch = options.get("batch_size", 32)
    _require(isinstance(batch, Integral) and not isinstance(batch, (bool, np.bool_)) and batch > 0,
             "Encoder batch_size must be a positive integer", ConfigurationError)
    _require(re.fullmatch(r"cpu|cuda(?::[0-9]+)?", str(options.get("device", "cpu"))) is not None,
             "Encoder device must be cpu or cuda[:index]", ConfigurationError)
    _require(type(options.get("local_files_only", False)) is bool, "local_files_only must be boolean", ConfigurationError)
    for key, expected in (("pooling", "last_token"), ("padding_side", "left"), ("prompt", ""),
                           ("aggregation", "mean_normalized_reviews_then_l2/1")):
        _require(key not in options or options[key] == expected, f"Unsupported encoder {key}", ConfigurationError)
    _require(spec.aggregation == "mean_normalized_reviews_then_l2/1", "Unsupported feature aggregation", ConfigurationError)


class _FrozenEncoder:
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, texts):
        _require(self.encoder is not None, "Frozen encoder has already been closed", ConfigurationError)
        return self.encoder.encode(texts)

    def close(self):
        # Drop this callable's ownership on both successful and failed builds.
        self.encoder = None


def load_frozen_feature_encoder(spec):
    """Load a pinned registered encoder for preparation; never needed for serving."""
    validate_feature_encoder_spec(spec)
    from ._array.text_features import QwenSentenceEncoder
    options = spec.encoder_options
    encoder = QwenSentenceEncoder(spec.encoder_name, revision=spec.encoder_revision,
                                  device=options.get("device", "cpu"), max_tokens=options.get("max_tokens", 256),
                                  embedding_dimension=options.get("embedding_dimension"),
                                  local_files_only=options.get("local_files_only", False))
    _require(encoder.info.get("resolved_revision") == spec.encoder_revision,
             "Frozen encoder resolved a different revision")
    info = {"encoder_name": spec.encoder_name, "encoder_revision": spec.encoder_revision,
            "encoder_options": to_jsonable(options), "resolved_revision": spec.encoder_revision,
            "resolved_options": {"device": options.get("device", "cpu"), "batch_size": options.get("batch_size", 32),
                                 "max_tokens": options.get("max_tokens", 256), "dimension": encoder.dimension,
                                 "pooling": "last_token", "padding_side": "left", "prompt": "",
                                 "aggregation": spec.aggregation}, "backend": encoder.info}
    return _FrozenEncoder(encoder), info
