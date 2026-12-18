"""Review quality selection, validation và persistence theo Contracts Extension v2.1."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from src.contracts.dto import ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, InvalidParameterError
from src.contracts.interfaces import InteractionDataset
from src.data.artifacts import (
    _ext,
    _read_json_object,
    _read_jsonl_objects,
    _safe_child_path,
    canonical_json_bytes,
    canonical_jsonl_bytes,
    file_sha256_and_size,
    get_bundle_directory,
    get_in_memory_bundle_evidence,
)
from src.data.parsing import is_missing

if TYPE_CHECKING:
    from src.contracts.extensions import (
        ArtifactRef,
        DatasetBundle,
        DatasetManifest,
        JSONValue,
        ReviewDecision,
        ReviewEvidence,
        ReviewQualityConfig,
        ReviewQualityReport,
        ReviewSelection,
    )

_BBCODE_RE = re.compile(r"\[/?[a-zA-Z0-9*]+(?:=[^\]]*)?\]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

CANONICAL_REASONS = ("too_short", "spam", "low_playtime", "playtime_missing")
SELECTION_SCHEMA_VERSION = "review_selection/2.1"
SELECTION_IDENTITY_PROFILE = "native_dataset_v1"

SPAM_RULE_ID = "heuristic_spam_v1"
SPAM_RULE_REVISION = "1.0.0"

_SPAM_PARAM_KEYS = frozenset(
    {"min_words", "min_alpha_ratio", "max_repeated_char_run", "strip_urls_and_bbcode_for_check"}
)


def _has_repeated_run(text: str, threshold: int) -> bool:
    if threshold <= 1:
        return False
    prev = ""
    run = 0
    for ch in text:
        if ch.isspace():
            prev = ""
            run = 0
            continue
        if ch == prev:
            run += 1
            if run >= threshold:
                return True
        else:
            prev = ch
            run = 1
    return False


def _validate_spam_rule(config: ReviewQualityConfig) -> None:
    if config.spam_rule_id is None:
        return
    if config.spam_rule_id != SPAM_RULE_ID:
        raise ConfigurationError(f"spam_rule_id không được hỗ trợ: {config.spam_rule_id!r}.")
    if config.spam_rule_revision != SPAM_RULE_REVISION:
        raise ConfigurationError(
            f"spam_rule_revision không khớp cho {SPAM_RULE_ID!r}: "
            f"chờ {SPAM_RULE_REVISION!r}, nhận {config.spam_rule_revision!r}."
        )
    params = config.spam_parameters
    unknown = set(params) - _SPAM_PARAM_KEYS
    if unknown:
        raise ConfigurationError(f"spam_parameters chứa tham số không được hỗ trợ: {sorted(unknown)}.")
    if "min_words" in params:
        val = params["min_words"]
        if isinstance(val, bool) or not isinstance(val, Integral) or int(val) < 0:
            raise ConfigurationError(f"spam_parameters.min_words phải là int >= 0, nhận {val!r}.")
    if "min_alpha_ratio" in params:
        val = params["min_alpha_ratio"]
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(float(val)) or not 0.0 <= float(val) <= 1.0:
            raise ConfigurationError(f"spam_parameters.min_alpha_ratio phải nằm trong [0.0, 1.0], nhận {val!r}.")
    if "max_repeated_char_run" in params:
        val = params["max_repeated_char_run"]
        if isinstance(val, bool) or not isinstance(val, Integral) or int(val) < 0:
            raise ConfigurationError(f"spam_parameters.max_repeated_char_run phải là int >= 0, nhận {val!r}.")
    if "strip_urls_and_bbcode_for_check" in params:
        if type(params["strip_urls_and_bbcode_for_check"]) is not bool:
            raise ConfigurationError("spam_parameters.strip_urls_and_bbcode_for_check phải là bool.")


def _is_spam_text(raw_text: str, config: ReviewQualityConfig) -> bool:
    if config.spam_rule_id is None:
        return False
    params = config.spam_parameters
    view = raw_text
    if params.get("strip_urls_and_bbcode_for_check", False):
        view = _BBCODE_RE.sub(" ", view)
        view = _URL_RE.sub(" ", view)
        view = _WHITESPACE_RE.sub(" ", view).strip()
    if not view.strip():
        return True

    min_words = int(params.get("min_words", 0))
    if min_words > 0 and len(view.split()) < min_words:
        return True

    min_alpha_ratio = float(params.get("min_alpha_ratio", 0.0))
    if min_alpha_ratio > 0.0:
        non_ws = [ch for ch in view if not ch.isspace()]
        if not non_ws:
            return True
        alpha_ratio = sum(1 for ch in non_ws if ch.isalpha()) / len(non_ws)
        if alpha_ratio < min_alpha_ratio:
            return True

    max_run = int(params.get("max_repeated_char_run", 0))
    if max_run > 0 and _has_repeated_run(view, max_run):
        return True

    return False


def disabled_review_quality_config() -> ReviewQualityConfig:
    """Preset tắt toàn bộ quy tắc lọc (dùng cho baseline quality off)."""
    return _ext().ReviewQualityConfig(
        min_text_chars=None,
        spam_rule_id=None,
        spam_rule_revision=None,
        spam_parameters={},
        min_playtime_minutes=None,
        missing_playtime_policy="keep",
    )


def standard_review_quality_config() -> ReviewQualityConfig:
    """Preset đề xuất mức cân bằng (đơn vị phút, spam rule đã đăng ký)."""
    return _ext().ReviewQualityConfig(
        min_text_chars=15,
        spam_rule_id=SPAM_RULE_ID,
        spam_rule_revision=SPAM_RULE_REVISION,
        spam_parameters={
            "min_words": 3,
            "min_alpha_ratio": 0.45,
            "max_repeated_char_run": 8,
            "strip_urls_and_bbcode_for_check": True,
        },
        min_playtime_minutes=30.0,
        missing_playtime_policy="keep",
    )


def strict_review_quality_config() -> ReviewQualityConfig:
    """Preset đề xuất mức chặt (đơn vị phút, bỏ review thiếu playtime)."""
    return _ext().ReviewQualityConfig(
        min_text_chars=30,
        spam_rule_id=SPAM_RULE_ID,
        spam_rule_revision=SPAM_RULE_REVISION,
        spam_parameters={
            "min_words": 6,
            "min_alpha_ratio": 0.55,
            "max_repeated_char_run": 6,
            "strip_urls_and_bbcode_for_check": True,
        },
        min_playtime_minutes=60.0,
        missing_playtime_policy="drop",
    )


def _check_train_dataset(train_dataset: InteractionDataset) -> None:
    if getattr(train_dataset, "split_name", None) != "train":
        raise DataValidationError("Review quality selection chỉ chấp nhận train_dataset (split_name='train').")
    for attr in ("num_users", "num_items"):
        val = getattr(train_dataset, attr, None)
        if isinstance(val, bool) or not isinstance(val, Integral) or int(val) <= 0:
            raise DataValidationError(f"train_dataset.{attr} không hợp lệ.")
    for attr in ("mapping_fingerprint", "fingerprint", "review_fingerprint"):
        val = getattr(train_dataset, attr, None)
        if not isinstance(val, str) or not val.strip():
            raise DataValidationError(f"train_dataset thiếu {attr}.")


def _normalize_and_validate_evidence(
    train_dataset: InteractionDataset,
    evidence: Sequence[ReviewEvidence],
    dataset_manifest: Optional[DatasetManifest],
    originals_by_pair: Mapping[Tuple[int, int], ReviewRecord],
) -> Tuple[ReviewEvidence, ...]:
    if isinstance(evidence, (str, bytes, bytearray, Mapping, Set)) or not isinstance(evidence, Sequence):
        raise DataValidationError("evidence phải là chuỗi có thứ tự các shared ReviewEvidence.")
    normalized: List[ReviewEvidence] = []
    seen_pairs = set()
    source_hashes = (
        {ref.sha256 for ref in dataset_manifest.source_artifacts}
        if dataset_manifest is not None
        else None
    )
    ext = _ext()
    for item in evidence:
        if not isinstance(item, ext.ReviewEvidence):
            raise DataValidationError(f"Phần tử evidence phải là shared ReviewEvidence, nhận {type(item).__name__}.")
        checked = replace(item)
        if checked.user_id >= train_dataset.num_users or checked.item_id >= train_dataset.num_items:
            raise DataValidationError(
                f"Evidence ({checked.user_id}, {checked.item_id}) nằm ngoài mapping train."
            )
        pair = (checked.user_id, checked.item_id)
        if pair in seen_pairs:
            raise DataValidationError(f"Trùng cặp evidence {pair}.")
        seen_pairs.add(pair)
        orig = originals_by_pair.get(pair)
        if orig is None:
            raise DataValidationError(f"Evidence {pair} không gắn với review nguồn nào trong tập train.")
        if checked.review_timestamp_ms != orig.timestamp:
            raise DataValidationError(
                f"Evidence {pair} lệch review_timestamp_ms ({checked.review_timestamp_ms} != {orig.timestamp})."
            )
        if source_hashes is not None and checked.source_artifact_sha256 not in source_hashes:
            raise DataValidationError(
                f"Evidence {pair} trỏ tới source_artifact_sha256 không thuộc DatasetManifest."
            )
        normalized.append(checked)
    normalized.sort(key=lambda r: (r.item_id, r.user_id))
    return tuple(normalized)


def validate_review_availability(
    train_dataset: InteractionDataset,
    evidence: Sequence[ReviewEvidence],
    dataset_manifest: Optional[DatasetManifest],
) -> Mapping[str, JSONValue]:
    """Kiểm chứng availability của review/evidence đối với strict temporal."""
    _check_train_dataset(train_dataset)
    if dataset_manifest is None:
        return {
            "availability_verified": False,
            "reason": "no_dataset_manifest",
            "strategy": "unknown",
        }
    if not isinstance(dataset_manifest, _ext().DatasetManifest):
        raise DataValidationError("dataset_manifest phải là shared DatasetManifest hoặc None.")
    strategy = str(dataset_manifest.split_spec.get("strategy", "unknown"))
    if strategy != "temporal":
        return {
            "availability_verified": False,
            "reason": "non_temporal_split",
            "strategy": strategy,
        }

    temporal_spec = dataset_manifest.split_spec.get("temporal")
    if not isinstance(temporal_spec, Mapping):
        return {
            "availability_verified": False,
            "reason": "missing_temporal_spec",
            "strategy": strategy,
        }
    scope = temporal_spec.get("scope")
    if scope == "global_cutoff":
        cutoff_ms = temporal_spec.get("train_end_ms")
        if isinstance(cutoff_ms, bool) or not isinstance(cutoff_ms, Integral) or int(cutoff_ms) <= 0:
            return {"availability_verified": False, "reason": "invalid_train_end_ms", "strategy": strategy}
        cutoff = int(cutoff_ms)
        for ev in evidence:
            if ev.playtime_basis == "unknown" or ev.playtime_available_at_ms <= 0 or ev.playtime_available_at_ms > cutoff:
                return {
                    "availability_verified": False,
                    "reason": "evidence_unavailable_as_of_train_cutoff",
                    "strategy": strategy,
                    "scope": scope,
                }
        return {
            "availability_verified": True,
            "reason": "verified_global_cutoff",
            "strategy": strategy,
            "scope": scope,
            "train_end_ms": cutoff,
        }
    if scope == "per_user":
        max_train_ts: Dict[int, int] = {}
        for inter in train_dataset.interactions:
            if inter.timestamp > max_train_ts.get(inter.user_id, 0):
                max_train_ts[inter.user_id] = int(inter.timestamp)
        for ev in evidence:
            user_cut = max_train_ts.get(ev.user_id, 0)
            if user_cut <= 0 or ev.playtime_basis == "unknown" or ev.playtime_available_at_ms <= 0 or ev.playtime_available_at_ms > user_cut:
                return {
                    "availability_verified": False,
                    "reason": "evidence_unavailable_as_of_user_train_max",
                    "strategy": strategy,
                    "scope": scope,
                }
        return {
            "availability_verified": True,
            "reason": "verified_per_user_train_max",
            "strategy": strategy,
            "scope": scope,
        }
    return {"availability_verified": False, "reason": "unsupported_temporal_scope", "strategy": strategy}


def validate_review_quality_config(
    train_dataset: InteractionDataset,
    config: ReviewQualityConfig,
    *,
    evidence: Sequence[ReviewEvidence] = (),
    dataset_manifest: Optional[DatasetManifest] = None,
) -> None:
    """Preflight validator: kiểm tra config, spam rule, evidence và manifest (không chọn hay ghi file)."""
    ext = _ext()
    _check_train_dataset(train_dataset)
    if not isinstance(config, ext.ReviewQualityConfig):
        raise ConfigurationError(f"config phải là shared ReviewQualityConfig, nhận {type(config).__name__}.")
    checked_config = replace(config)
    _validate_spam_rule(checked_config)

    if dataset_manifest is not None:
        if not isinstance(dataset_manifest, ext.DatasetManifest):
            raise DataValidationError("dataset_manifest phải là shared DatasetManifest.")
        if (
            dataset_manifest.mapping_fingerprint != train_dataset.mapping_fingerprint
            or dataset_manifest.train_fingerprint != train_dataset.fingerprint
            or dataset_manifest.review_fingerprints.get("train") != train_dataset.review_fingerprint
        ):
            raise DataValidationError("dataset_manifest không khớp identity của train_dataset.")

    originals = {(r.user_id, r.item_id): r for r in train_dataset.iter_reviews()}
    ordered_evidence = _normalize_and_validate_evidence(train_dataset, evidence, dataset_manifest, originals)

    if dataset_manifest is not None and dataset_manifest.split_spec.get("strategy") == "temporal":
        avail = validate_review_availability(train_dataset, ordered_evidence, dataset_manifest)
        if not avail.get("availability_verified"):
            raise DataValidationError(
                f"Strict temporal yêu cầu evidence/text availability đã xác minh: {avail.get('reason')}."
            )


def _selection_identities(
    train_dataset: InteractionDataset,
    config: ReviewQualityConfig,
    ordered_evidence: Tuple[ReviewEvidence, ...],
    selected_records: Tuple[ReviewRecord, ...],
    availability_validation: Mapping[str, JSONValue],
    source_bundle_fingerprint: Optional[str],
) -> Tuple[str, str, str]:
    ext = _ext()
    quality_hash = ext.canonical_sha256({"schema": "review_quality/1", "config": config})
    evidence_hash = ext.canonical_sha256(
        {
            "schema": "review_evidence/1",
            "mapping_fingerprint": train_dataset.mapping_fingerprint,
            "train_fingerprint": train_dataset.fingerprint,
            "source_review_fingerprint": train_dataset.review_fingerprint,
            "records": ordered_evidence,
        }
    )
    selection_hash = ext.canonical_sha256(
        {
            "schema": SELECTION_SCHEMA_VERSION,
            "source_bundle_fingerprint": source_bundle_fingerprint,
            "mapping_fingerprint": train_dataset.mapping_fingerprint,
            "train_fingerprint": train_dataset.fingerprint,
            "source_review_fingerprint": train_dataset.review_fingerprint,
            "quality_config_fingerprint": quality_hash,
            "evidence_fingerprint": evidence_hash,
            "availability_validation": availability_validation,
            "records": selected_records,
        }
    )
    return quality_hash, evidence_hash, selection_hash


def select_train_reviews(
    train_dataset: InteractionDataset,
    config: ReviewQualityConfig,
    *,
    evidence: Sequence[ReviewEvidence] = (),
    dataset_manifest: Optional[DatasetManifest] = None,
) -> ReviewSelection:
    """Lọc review từ train_dataset.iter_reviews() thành derived ReviewSelection bất biến."""
    validate_review_quality_config(
        train_dataset,
        config,
        evidence=evidence,
        dataset_manifest=dataset_manifest,
    )
    source_reviews = sorted(train_dataset.iter_reviews(), key=lambda r: (r.item_id, r.user_id))
    originals_by_pair = {(r.user_id, r.item_id): r for r in source_reviews}
    ordered_evidence = _normalize_and_validate_evidence(
        train_dataset, evidence, dataset_manifest, originals_by_pair
    )
    evidence_by_pair = {(ev.user_id, ev.item_id): ev for ev in ordered_evidence}

    selected_records: List[ReviewRecord] = []
    decisions: List[ReviewDecision] = []
    reason_counts: Counter[str] = Counter()
    missing_playtime_count = 0

    for review in source_reviews:
        reasons: List[str] = []
        if config.min_text_chars is not None and len(review.text.strip()) < config.min_text_chars:
            reasons.append("too_short")
        if config.spam_rule_id is not None and _is_spam_text(review.text, config):
            reasons.append("spam")

        ev = evidence_by_pair.get((review.user_id, review.item_id))
        playtime_minutes = ev.playtime_minutes if ev is not None else None
        missing_playtime = playtime_minutes is None
        if missing_playtime:
            missing_playtime_count += 1
            if config.min_playtime_minutes is not None:
                if config.missing_playtime_policy == "error":
                    raise DataValidationError(
                        f"Thiếu playtime evidence cho review ({review.user_id}, {review.item_id}) "
                        "khi missing_playtime_policy='error'."
                    )
                if config.missing_playtime_policy == "drop":
                    reasons.append("playtime_missing")
        else:
            if config.min_playtime_minutes is not None and playtime_minutes < config.min_playtime_minutes:
                reasons.append("low_playtime")

        canonical_reasons = tuple(r for r in CANONICAL_REASONS if r in reasons)
        for reason in canonical_reasons:
            reason_counts[reason] += 1

        kept = not canonical_reasons
        if kept:
            selected_records.append(review)

        decisions.append(
            _ext().ReviewDecision(
                user_id=review.user_id,
                item_id=review.item_id,
                timestamp=review.timestamp,
                source_text_sha256=hashlib.sha256(review.text.encode("utf-8")).hexdigest(),
                kept=kept,
                rejection_reasons=canonical_reasons,
                missing_playtime=missing_playtime,
            )
        )

    ext = _ext()
    selected_tuple = tuple(selected_records)
    decisions_tuple = tuple(decisions)
    items_with_selected = len({r.item_id for r in selected_tuple})
    report = ext.ReviewQualityReport(
        input_review_count=len(source_reviews),
        selected_review_count=len(selected_tuple),
        rejected_review_count=len(source_reviews) - len(selected_tuple),
        reason_counts={r: int(reason_counts[r]) for r in CANONICAL_REASONS if reason_counts[r]},
        missing_playtime_count=missing_playtime_count,
        items_with_selected_reviews=items_with_selected,
        items_without_selected_reviews=train_dataset.num_items - items_with_selected,
    )

    availability_validation = validate_review_availability(
        train_dataset, ordered_evidence, dataset_manifest
    )
    source_bundle_fp = dataset_manifest.bundle_fingerprint if dataset_manifest is not None else None
    quality_hash, evidence_hash, selection_hash = _selection_identities(
        train_dataset,
        config,
        ordered_evidence,
        selected_tuple,
        availability_validation,
        source_bundle_fp,
    )

    return ext.ReviewSelection(
        records=selected_tuple,
        mapping_fingerprint=train_dataset.mapping_fingerprint,
        train_fingerprint=train_dataset.fingerprint,
        source_review_fingerprint=train_dataset.review_fingerprint,
        quality_config=config,
        quality_config_fingerprint=quality_hash,
        evidence_fingerprint=evidence_hash,
        selection_fingerprint=selection_hash,
        report=report,
        decisions=decisions_tuple,
        evidence=ordered_evidence,
        source_bundle_fingerprint=source_bundle_fp,
        availability_validation=availability_validation,
    )


def save_review_selection(
    selection: ReviewSelection,
    *,
    artifact_store_root: Path,
) -> Path:
    """Lưu ReviewSelection vào <artifact_store_root>/review_selections/<selection_fingerprint>/."""
    ext = _ext()
    if not isinstance(selection, ext.ReviewSelection):
        raise DataValidationError(f"selection phải là shared ReviewSelection, nhận {type(selection).__name__}.")
    replace(selection)

    root = Path(artifact_store_root).expanduser().resolve()
    parent_dir = root / "review_selections"
    parent_dir.mkdir(parents=True, exist_ok=True)
    target_dir = parent_dir / selection.selection_fingerprint

    payload_specs = (
        ("selection", "review_selection_records", "selection.jsonl", selection.records),
        ("evidence", "review_selection_evidence", "evidence.jsonl", selection.evidence),
        ("decisions", "review_selection_decisions", "decisions.jsonl", selection.decisions),
    )

    staging = Path(tempfile.mkdtemp(prefix=f".{selection.selection_fingerprint}.staging.", dir=str(parent_dir)))
    try:
        refs: List[ArtifactRef] = []
        for logical_name, role, filename, records in payload_specs:
            raw_bytes = canonical_jsonl_bytes(records)
            dest = _safe_child_path(staging, filename)
            dest.write_bytes(raw_bytes)
            digest, size = file_sha256_and_size(dest)
            refs.append(
                ext.ArtifactRef(
                    logical_name=logical_name,
                    role=role,
                    relative_path=filename,
                    sha256=digest,
                    size_bytes=size,
                    records=len(records),
                )
            )

        manifest_obj = {
            "schema_version": SELECTION_SCHEMA_VERSION,
            "identity_profile": SELECTION_IDENTITY_PROFILE,
            "source_bundle_fingerprint": selection.source_bundle_fingerprint,
            "mapping_fingerprint": selection.mapping_fingerprint,
            "train_fingerprint": selection.train_fingerprint,
            "source_review_fingerprint": selection.source_review_fingerprint,
            "quality_config": ext.to_jsonable(selection.quality_config),
            "quality_config_fingerprint": selection.quality_config_fingerprint,
            "evidence_fingerprint": selection.evidence_fingerprint,
            "selection_fingerprint": selection.selection_fingerprint,
            "availability_validation": ext.to_jsonable(selection.availability_validation),
            "report": ext.to_jsonable(selection.report),
            "payloads": [ext.to_jsonable(ref) for ref in refs],
        }
        (staging / "selection_manifest.json").write_bytes(canonical_json_bytes(manifest_obj))

        if target_dir.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{selection.selection_fingerprint}.old.", dir=str(parent_dir)))
            shutil.rmtree(backup)
            os.replace(target_dir, backup)
            try:
                os.replace(staging, target_dir)
            except BaseException:
                os.replace(backup, target_dir)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(staging, target_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return target_dir / "selection_manifest.json"


def load_review_selection(
    manifest_path: Path,
    train_dataset: InteractionDataset,
) -> ReviewSelection:
    """Nạp và xác minh đầy đủ ReviewSelection từ selection_manifest.json đối chiếu với train_dataset."""
    _check_train_dataset(train_dataset)
    try:
        manifest_file = Path(manifest_path).expanduser().resolve()
    except (TypeError, ValueError, OSError) as exc:
        raise DataValidationError(f"manifest_path không hợp lệ: {exc}") from exc
    if not manifest_file.is_file():
        raise DataValidationError(f"Không tìm thấy selection_manifest.json: {manifest_file}")
    sel_dir = manifest_file.parent

    raw = _read_json_object(manifest_file)
    expected_keys = {
        "schema_version",
        "identity_profile",
        "source_bundle_fingerprint",
        "mapping_fingerprint",
        "train_fingerprint",
        "source_review_fingerprint",
        "quality_config",
        "quality_config_fingerprint",
        "evidence_fingerprint",
        "selection_fingerprint",
        "availability_validation",
        "report",
        "payloads",
    }
    if set(raw) != expected_keys:
        raise DataValidationError(f"selection_manifest.json sai schema keys: {sorted(raw)}.")
    if raw["schema_version"] != SELECTION_SCHEMA_VERSION or raw["identity_profile"] != SELECTION_IDENTITY_PROFILE:
        raise DataValidationError("selection_manifest.json sai schema_version hoặc identity_profile.")

    if (
        raw["mapping_fingerprint"] != train_dataset.mapping_fingerprint
        or raw["train_fingerprint"] != train_dataset.fingerprint
        or raw["source_review_fingerprint"] != train_dataset.review_fingerprint
    ):
        raise DataValidationError("selection_manifest.json không khớp identity của train_dataset.")

    ext = _ext()
    try:
        quality_config = ext.ReviewQualityConfig(**raw["quality_config"])
        report = ext.ReviewQualityReport(**raw["report"])
        payloads_raw = raw["payloads"]
        if not isinstance(payloads_raw, list):
            raise TypeError("payloads must be a list")
        refs = tuple(ext.ArtifactRef(**item) for item in payloads_raw)
    except (KeyError, TypeError) as exc:
        raise DataValidationError(f"Trường trong selection_manifest.json không hợp lệ: {exc}") from exc

    _validate_spam_rule(quality_config)

    refs_by_name = {ref.logical_name: ref for ref in refs}
    if len(refs_by_name) != len(refs) or not {"selection", "evidence", "decisions"}.issubset(refs_by_name):
        raise DataValidationError("selection_manifest.json thiếu hoặc trùng payload logical_name.")
    if len({ref.relative_path for ref in refs}) != len(refs):
        raise DataValidationError("selection_manifest.json có relative_path trùng nhau.")

    verified_paths: Dict[str, Path] = {}
    for ref in refs:
        resolved = _safe_child_path(sel_dir, ref.relative_path, forbidden=(manifest_file,))
        if not resolved.is_file():
            raise DataValidationError(f"Thiếu payload '{ref.relative_path}' của review selection.")
        actual_sha, actual_size = file_sha256_and_size(resolved)
        if actual_sha != ref.sha256 or actual_size != ref.size_bytes:
            raise DataValidationError(f"Checksum/size không khớp cho payload '{ref.logical_name}'.")
        verified_paths[ref.logical_name] = resolved

    for name, expected_file in (
        ("selection", "selection.jsonl"),
        ("evidence", "evidence.jsonl"),
        ("decisions", "decisions.jsonl"),
    ):
        if refs_by_name[name].relative_path != expected_file:
            raise DataValidationError(f"Payload '{name}' phải có tên '{expected_file}'.")

    sel_objs = _read_jsonl_objects(verified_paths["selection"])
    ev_objs = _read_jsonl_objects(verified_paths["evidence"])
    dec_objs = _read_jsonl_objects(verified_paths["decisions"])

    if refs_by_name["selection"].records is not None and refs_by_name["selection"].records != len(sel_objs):
        raise DataValidationError("Số lượng bản ghi selection.jsonl không khớp manifest.")
    if refs_by_name["evidence"].records is not None and refs_by_name["evidence"].records != len(ev_objs):
        raise DataValidationError("Số lượng bản ghi evidence.jsonl không khớp manifest.")
    if refs_by_name["decisions"].records is not None and refs_by_name["decisions"].records != len(dec_objs):
        raise DataValidationError("Số lượng bản ghi decisions.jsonl không khớp manifest.")

    try:
        records = tuple(ReviewRecord(**obj) for obj in sel_objs)
        evidence = tuple(ext.ReviewEvidence(**obj) for obj in ev_objs)
        decisions = tuple(ext.ReviewDecision(**obj) for obj in dec_objs)
    except (KeyError, TypeError) as exc:
        raise DataValidationError(f"Bản ghi payload của review selection không hợp lệ: {exc}") from exc

    for label, seq in (("records", records), ("evidence", evidence), ("decisions", decisions)):
        ordered = tuple(sorted(seq, key=lambda r: (r.item_id, r.user_id)))
        if seq != ordered:
            raise DataValidationError(f"Selection {label} không theo thứ tự canonical (item_id, user_id).")

    originals = {(r.user_id, r.item_id): r for r in train_dataset.iter_reviews()}
    if len(decisions) != len(originals):
        raise DataValidationError("decisions.jsonl không bao phủ đúng số lượng review nguồn của tập train.")
    for dec in decisions:
        orig = originals.get((dec.user_id, dec.item_id))
        if orig is None:
            raise DataValidationError(f"Decision ({dec.user_id}, {dec.item_id}) không thuộc tập train.")
        if dec.timestamp != orig.timestamp:
            raise DataValidationError(f"Decision ({dec.user_id}, {dec.item_id}) lệch timestamp với nguồn.")
        orig_sha = hashlib.sha256(orig.text.encode("utf-8")).hexdigest()
        if dec.source_text_sha256 != orig_sha:
            raise DataValidationError(f"Decision ({dec.user_id}, {dec.item_id}) lệch hash text nguồn.")
    for rec in records:
        orig = originals.get((rec.user_id, rec.item_id))
        if orig != rec:
            raise DataValidationError(f"Selected ReviewRecord ({rec.user_id}, {rec.item_id}) khác bản ghi gốc.")
    for ev in evidence:
        orig = originals.get((ev.user_id, ev.item_id))
        if orig is None or ev.review_timestamp_ms != orig.timestamp:
            raise DataValidationError(f"Evidence ({ev.user_id}, {ev.item_id}) không khớp review nguồn.")

    if report.items_without_selected_reviews != train_dataset.num_items - report.items_with_selected_reviews:
        raise DataValidationError("items_without_selected_reviews không khớp num_items của tập train.")

    quality_hash, evidence_hash, selection_hash = _selection_identities(
        train_dataset,
        quality_config,
        evidence,
        records,
        raw["availability_validation"],
        raw["source_bundle_fingerprint"],
    )
    if raw["quality_config_fingerprint"] != quality_hash:
        raise DataValidationError("quality_config_fingerprint không khớp.")
    if raw["evidence_fingerprint"] != evidence_hash:
        raise DataValidationError("evidence_fingerprint không khớp.")
    if raw["selection_fingerprint"] != selection_hash:
        raise DataValidationError("selection_fingerprint không khớp.")

    return ext.ReviewSelection(
        records=records,
        mapping_fingerprint=raw["mapping_fingerprint"],
        train_fingerprint=raw["train_fingerprint"],
        source_review_fingerprint=raw["source_review_fingerprint"],
        quality_config=quality_config,
        quality_config_fingerprint=quality_hash,
        evidence_fingerprint=evidence_hash,
        selection_fingerprint=selection_hash,
        report=report,
        decisions=decisions,
        evidence=evidence,
        source_bundle_fingerprint=raw["source_bundle_fingerprint"],
        availability_validation=raw["availability_validation"],
    )


def load_train_review_evidence(context: DatasetBundle) -> Tuple[ReviewEvidence, ...]:
    """Hook tùy chọn cho Evaluation để nạp ReviewEvidence thật gắn với DatasetBundle."""
    ext = _ext()
    if not isinstance(context, ext.DatasetBundle):
        raise DataValidationError(f"context phải là shared DatasetBundle, nhận {type(context).__name__}.")

    in_mem = get_in_memory_bundle_evidence(context)
    if in_mem is not None:
        return in_mem

    refs_by_name = {ref.logical_name: ref for ref in context.manifest.artifact_refs}
    ev_ref = refs_by_name.get("review_evidence")
    if ev_ref is None:
        return ()

    bundle_dir = get_bundle_directory(context)
    if bundle_dir is None:
        return ()
    ev_path = _safe_child_path(bundle_dir, ev_ref.relative_path)
    if not ev_path.is_file():
        raise DataValidationError(f"Thiếu file review_evidence '{ev_ref.relative_path}' trong bundle.")
    actual_sha, actual_size = file_sha256_and_size(ev_path)
    if actual_sha != ev_ref.sha256 or actual_size != ev_ref.size_bytes:
        raise DataValidationError("Checksum/size của review_evidence.jsonl không khớp manifest.")

    objs = _read_jsonl_objects(ev_path)
    if ev_ref.records is not None and ev_ref.records != len(objs):
        raise DataValidationError("Số bản ghi review_evidence.jsonl không khớp manifest.")
    records = tuple(sorted((ext.ReviewEvidence(**obj) for obj in objs), key=lambda r: (r.item_id, r.user_id)))
    return records


# ------------------------------------------------------------------ Legacy (Phase 1 opt-in)

LEGACY_REJECTION_REASONS = (
    "blank",
    "low_playtime",
    "low_helpfulness",
    "too_short",
    "too_few_words",
    "low_alpha_ratio",
    "repeated_chars",
)


def _check_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise InvalidParameterError(f"{name} phải là số nguyên >= 0, nhận {value!r}.")
    return int(value)


def _check_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise InvalidParameterError(f"{name} phải là số thực hữu hạn >= 0, nhận {value!r}.")
    return float(value)


@dataclass(frozen=True)
class LegacyReviewQualityConfig:
    """Cấu hình lọc nội bộ legacy (Phase 1); không dùng thay shared ReviewQualityConfig."""

    min_chars: int = 1
    min_words: int = 1
    min_alpha_ratio: float = 0.0
    max_repeated_char_run: int = 0
    min_playtime: float = 0.0
    min_helpfulness: float = 0.0
    strip_urls_and_bbcode: bool = False
    normalize_whitespace: bool = False
    max_chars: Optional[int] = None

    def __post_init__(self) -> None:
        _check_nonneg_int(self.min_chars, "min_chars")
        _check_nonneg_int(self.min_words, "min_words")
        alpha = _check_nonneg_float(self.min_alpha_ratio, "min_alpha_ratio")
        if alpha > 1.0:
            raise InvalidParameterError(f"min_alpha_ratio phải nằm trong [0.0, 1.0], nhận {self.min_alpha_ratio!r}.")
        _check_nonneg_int(self.max_repeated_char_run, "max_repeated_char_run")
        _check_nonneg_float(self.min_playtime, "min_playtime")
        _check_nonneg_float(self.min_helpfulness, "min_helpfulness")
        for flag in ("strip_urls_and_bbcode", "normalize_whitespace"):
            if not isinstance(getattr(self, flag), bool):
                raise InvalidParameterError(f"{flag} phải là bool.")
        if self.max_chars is not None and _check_nonneg_int(self.max_chars, "max_chars") == 0:
            raise InvalidParameterError("max_chars phải > 0 hoặc None.")

    def to_shared_config(self, *, playtime_unit: str = "hours") -> ReviewQualityConfig:
        """Chuyển đổi cấu hình legacy sang shared ReviewQualityConfig (phút + spam rule)."""
        factor = 60.0 if playtime_unit == "hours" else 1.0
        min_pt_min = self.min_playtime * factor if self.min_playtime > 0.0 else None
        spam_params: Dict[str, JSONValue] = {}
        if self.min_words > 1:
            spam_params["min_words"] = self.min_words
        if self.min_alpha_ratio > 0.0:
            spam_params["min_alpha_ratio"] = self.min_alpha_ratio
        if self.max_repeated_char_run > 0:
            spam_params["max_repeated_char_run"] = self.max_repeated_char_run
        if self.strip_urls_and_bbcode:
            spam_params["strip_urls_and_bbcode_for_check"] = True
        use_spam = bool(spam_params)
        return _ext().ReviewQualityConfig(
            min_text_chars=self.min_chars if self.min_chars > 1 else None,
            spam_rule_id=SPAM_RULE_ID if use_spam else None,
            spam_rule_revision=SPAM_RULE_REVISION if use_spam else None,
            spam_parameters=spam_params,
            min_playtime_minutes=min_pt_min,
            missing_playtime_policy="keep",
        )


@dataclass(frozen=True)
class LegacyReviewDecision:
    text: Optional[str]
    reason: Optional[str]
    quality_score: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.text is not None and self.reason is None


class LegacyReviewQualityStats:
    def __init__(self) -> None:
        self.evaluated = 0
        self.accepted = 0
        self.rejected: Counter[str] = Counter()

    def record(self, decision: LegacyReviewDecision) -> None:
        self.evaluated += 1
        if decision.accepted:
            self.accepted += 1
        elif decision.reason:
            self.rejected[decision.reason] += 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "evaluated": self.evaluated,
            "accepted": self.accepted,
            "rejected_total": sum(self.rejected.values()),
            "rejected_by_reason": {
                r: int(self.rejected[r]) for r in LEGACY_REJECTION_REASONS if self.rejected[r]
            },
        }


def compute_review_quality_score(
    text: str,
    *,
    playtime_minutes: Optional[float] = None,
    helpfulness: Optional[float] = None,
) -> float:
    """Điểm xếp hạng tương đối để so sánh chất lượng giữa các review khác nhau."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    non_ws = [ch for ch in stripped if not ch.isspace()]
    alpha_ratio = sum(1 for ch in non_ws if ch.isalpha()) / len(non_ws)
    word_count = len(stripped.split())
    length_term = math.log1p(min(word_count, 200))
    pt_term = 0.5 * math.log1p(max(0.0, playtime_minutes / 60.0)) if playtime_minutes is not None else 0.0
    hf_term = 0.5 * math.log1p(max(0.0, helpfulness)) if helpfulness is not None else 0.0
    return round(length_term + alpha_ratio + pt_term + hf_term, 6)


class LegacyReviewQualityFilter:
    """Bộ lọc heuristic nội bộ cho đường ingest/loader legacy."""

    def __init__(self, config: Optional[LegacyReviewQualityConfig] = None) -> None:
        if config is not None and not isinstance(config, LegacyReviewQualityConfig):
            raise InvalidParameterError("config phải là LegacyReviewQualityConfig.")
        self._config = config if config is not None else LegacyReviewQualityConfig()

    @property
    def config(self) -> LegacyReviewQualityConfig:
        return self._config

    def clean(self, value: object) -> Optional[str]:
        if is_missing(value) or not isinstance(value, str):
            return None
        text = value
        if self._config.strip_urls_and_bbcode:
            text = _BBCODE_RE.sub(" ", text)
            text = _URL_RE.sub(" ", text)
        if self._config.normalize_whitespace:
            text = _WHITESPACE_RE.sub(" ", text).strip()
        if not text.strip():
            return None
        if self._config.max_chars is not None and len(text) > self._config.max_chars:
            text = text[: self._config.max_chars].rstrip()
            if not text.strip():
                return None
        return text

    def evaluate(
        self,
        value: object,
        *,
        playtime: Optional[float] = None,
        helpfulness: Optional[float] = None,
    ) -> LegacyReviewDecision:
        text = self.clean(value)
        if text is None:
            return LegacyReviewDecision(text=None, reason="blank")
        if playtime is not None and playtime < self._config.min_playtime:
            return LegacyReviewDecision(text=None, reason="low_playtime")
        if helpfulness is not None and helpfulness < self._config.min_helpfulness:
            return LegacyReviewDecision(text=None, reason="low_helpfulness")
        non_ws = [ch for ch in text if not ch.isspace()]
        if len(non_ws) < self._config.min_chars:
            return LegacyReviewDecision(text=None, reason="too_short")
        words = text.split()
        if len(words) < self._config.min_words:
            return LegacyReviewDecision(text=None, reason="too_few_words")
        alpha_ratio = sum(1 for ch in non_ws if ch.isalpha()) / len(non_ws)
        if alpha_ratio < self._config.min_alpha_ratio:
            return LegacyReviewDecision(text=None, reason="low_alpha_ratio")
        if self._config.max_repeated_char_run > 0 and _has_repeated_run(text, self._config.max_repeated_char_run):
            return LegacyReviewDecision(text=None, reason="repeated_chars")
        pt_min = playtime * 60.0 if playtime is not None else None
        return LegacyReviewDecision(
            text=text,
            reason=None,
            quality_score=compute_review_quality_score(text, playtime_minutes=pt_min, helpfulness=helpfulness),
        )


def resolve_legacy_review_filter(
    review_filter: Optional[Union[LegacyReviewQualityFilter, LegacyReviewQualityConfig]],
) -> Optional[LegacyReviewQualityFilter]:
    if review_filter is None:
        return None
    if isinstance(review_filter, LegacyReviewQualityFilter):
        return review_filter
    if isinstance(review_filter, LegacyReviewQualityConfig):
        return LegacyReviewQualityFilter(review_filter)
    raise InvalidParameterError(
        f"review_filter phải là LegacyReviewQualityFilter, LegacyReviewQualityConfig hoặc None, nhận {type(review_filter).__name__}."
    )


__all__ = [
    "CANONICAL_REASONS",
    "LEGACY_REJECTION_REASONS",
    "LegacyReviewDecision",
    "LegacyReviewQualityConfig",
    "LegacyReviewQualityFilter",
    "LegacyReviewQualityStats",
    "SELECTION_IDENTITY_PROFILE",
    "SELECTION_SCHEMA_VERSION",
    "SPAM_RULE_ID",
    "SPAM_RULE_REVISION",
    "compute_review_quality_score",
    "disabled_review_quality_config",
    "load_review_selection",
    "load_train_review_evidence",
    "resolve_legacy_review_filter",
    "save_review_selection",
    "select_train_reviews",
    "standard_review_quality_config",
    "strict_review_quality_config",
    "validate_review_availability",
    "validate_review_quality_config",
]
