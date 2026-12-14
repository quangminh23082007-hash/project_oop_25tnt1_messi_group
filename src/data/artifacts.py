"""Persist, load và validate native DatasetBundle theo Contracts Extension v2.1."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from src.contracts.dto import DatasetSplits, GameItem, Interaction, ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, UnknownItemError, UnknownUserError
from src.data.dataset import Catalog, IdMapper, InteractionDataset
from src.data.entities import GameStats

if TYPE_CHECKING:
    from src.contracts.extensions import (
        ArtifactRef,
        DatasetBundle,
        DatasetManifest,
        JSONValue,
        ReviewEvidence,
        SourceArtifact,
    )


def _ext() -> Any:
    try:
        from src.contracts import extensions
    except ImportError as exc:
        raise ConfigurationError(
            "Tính năng Phase 2 (DatasetBundle/ReviewSelection) yêu cầu src/contracts/extensions.py."
        ) from exc
    return extensions

DATASET_BUNDLE_SCHEMA = "dataset_bundle/2.0"
NATIVE_FINGERPRINT_ABI = "numpy_i8_f8_little_endian_v1"
SPLIT_NAMES = ("train", "validation", "test")

REQUIRED_ARTIFACT_NAMES = (
    "mapping",
    "catalog",
    "game_stats",
    "catalog_metadata",
    "train",
    "validation",
    "test",
    "train_reviews",
    "validation_reviews",
    "test_reviews",
    "dataset_report",
)


def _reject_json_constant(token: str) -> Any:
    raise DataValidationError(f"JSON không được chứa hằng số phi hữu hạn: {token!r}.")


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize đối tượng sang JSON UTF-8 canonical (LF, không NaN/Infinity)."""
    ext = _ext()
    payload = json.dumps(
        ext.to_jsonable(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (payload + "\n").encode("utf-8")


def canonical_jsonl_bytes(records: Sequence[Any]) -> bytes:
    """Serialize chuỗi bản ghi sang JSONL UTF-8 canonical (mỗi dòng kết thúc LF)."""
    if not records:
        return b""
    ext = _ext()
    lines = [
        json.dumps(
            ext.to_jsonable(record),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        for record in records
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256_and_size(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _safe_child_path(root: Path, relative_path: str, *, forbidden: Sequence[Path] = ()) -> Path:
    root_resolved = root.resolve()
    candidate = root_resolved / relative_path
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise DataValidationError(f"Đường dẫn artifact không hợp lệ '{relative_path}': {exc}") from exc
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise DataValidationError(f"Đường dẫn artifact thoát khỏi thư mục gốc: '{relative_path}'.")
    if candidate.is_symlink():
        raise DataValidationError(f"Không chấp nhận symlink trong bundle: '{relative_path}'.")
    for blocked in forbidden:
        if resolved == blocked.resolve():
            raise DataValidationError(f"Artifact không được tự tham chiếu tới '{blocked.name}'.")
    return resolved


def _read_json_object(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except DataValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Không thể đọc JSON từ {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DataValidationError(f"Tệp JSON phải là object: {path}.")
    return raw


def _read_jsonl_objects(path: Path) -> List[Dict[str, Any]]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DataValidationError(f"Không thể đọc JSONL từ {path}: {exc}") from exc
    if b"\r" in raw_bytes:
        raise DataValidationError(f"Tệp JSONL phải dùng ký tự xuống dòng LF: {path}.")
    if not raw_bytes:
        return []
    if not raw_bytes.endswith(b"\n"):
        raise DataValidationError(f"Tệp JSONL phải kết thúc bằng LF: {path}.")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataValidationError(f"Tệp JSONL không đúng UTF-8 ({path}): {exc}") from exc
    rows: List[Dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        try:
            obj = json.loads(line, parse_constant=_reject_json_constant)
        except DataValidationError:
            raise
        except json.JSONDecodeError as exc:
            raise DataValidationError(f"Dòng {line_no} JSONL hỏng trong {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise DataValidationError(f"Dòng {line_no} trong {path} phải là JSON object.")
        rows.append(obj)
    return rows


def detect_producer_revision(repo_root: Optional[Path] = None) -> str:
    """Lấy git commit hiện tại hoặc fallback chuỗi cố định nếu ngoài git."""
    cwd = str(repo_root) if repo_root is not None else str(Path(__file__).resolve().parents[2])
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        rev = result.stdout.strip()
        if result.returncode == 0 and rev:
            return rev
    except OSError:
        pass
    return "unknown"


def compute_catalog_fingerprint(
    games: Mapping[str, GameItem],
    stats: Mapping[str, GameStats],
    synthetic_item_ids: Sequence[str],
    *,
    snapshot_at_utc: Optional[str] = None,
    source_stats_scope: str = "catalog_source",
) -> str:
    ordered_games = [games[k] for k in sorted(games)]
    ordered_stats = [
        {
            "item_id": stats[k].item_id,
            "positive": int(stats[k].positive),
            "negative": int(stats[k].negative),
            "tags": list(stats[k].tags),
        }
        for k in sorted(stats)
    ]
    payload = {
        "games": ordered_games,
        "stats": ordered_stats,
        "synthetic_item_ids": sorted(synthetic_item_ids),
        "snapshot_at_utc": snapshot_at_utc,
        "source_stats_scope": source_stats_scope,
    }
    return _ext().canonical_sha256(payload)


def compute_bundle_fingerprint(manifest_or_dict: DatasetManifest | Mapping[str, Any]) -> str:
    ext = _ext()
    payload = ext.to_jsonable(manifest_or_dict)
    if not isinstance(payload, dict):
        raise DataValidationError("Manifest payload phải là JSON object.")
    payload.pop("bundle_fingerprint", None)
    return ext.canonical_sha256(payload)


def _timestamp_summary_for(dataset: InteractionDataset) -> Dict[str, JSONValue]:
    stamps = [int(r.timestamp) for r in dataset.interactions]
    known = [t for t in stamps if t > 0]
    unknown_count = len(stamps) - len(known)
    return {
        "unit": "unix_ms_utc",
        "unknown_sentinel": 0,
        "known_count": len(known),
        "unknown_count": unknown_count,
        "min_known_ms": min(known) if known else None,
        "max_known_ms": max(known) if known else None,
    }


def _split_counts_for(dataset: InteractionDataset) -> Dict[str, int]:
    return {
        "interactions": int(dataset.num_interactions),
        "positive": int(dataset.num_positive),
        "negative": int(dataset.num_negative),
        "active_users": int(dataset.num_active_users),
        "reviews_with_text": int(dataset.num_reviews),
    }


def _build_payload_map(
    splits: DatasetSplits,
    *,
    snapshot_at_utc: Optional[str] = None,
    source_stats_scope: str = "catalog_source",
    review_evidence: Sequence[ReviewEvidence] = (),
) -> Tuple[Dict[str, Tuple[str, str, bytes, Optional[int]]], str]:
    train: InteractionDataset = splits.train
    games_map: Mapping[str, GameItem] = train.games
    stats_map: Mapping[str, GameStats] = train.game_stats
    synthetic_ids = sorted(getattr(train._catalog, "synthetic_ids", ()))

    ordered_games = [games_map[k] for k in sorted(games_map)]
    ordered_stats = [
        {
            "item_id": stats_map[k].item_id,
            "positive": int(stats_map[k].positive),
            "negative": int(stats_map[k].negative),
            "tags": list(stats_map[k].tags),
        }
        for k in sorted(stats_map)
    ]
    catalog_fp = compute_catalog_fingerprint(
        games_map,
        stats_map,
        synthetic_ids,
        snapshot_at_utc=snapshot_at_utc,
        source_stats_scope=source_stats_scope,
    )

    payloads: Dict[str, Tuple[str, str, bytes, Optional[int]]] = {}
    mapping_bytes = canonical_json_bytes(
        {
            "user_ids": list(train.user_mapper.raw_ids),
            "item_ids": list(train.item_mapper.raw_ids),
        }
    )
    payloads["mapping"] = ("mapping", "mapping.json", mapping_bytes, train.num_users + train.num_items)

    catalog_bytes = canonical_jsonl_bytes(ordered_games)
    payloads["catalog"] = ("catalog", "catalog.jsonl", catalog_bytes, len(ordered_games))

    stats_bytes = canonical_jsonl_bytes(ordered_stats)
    payloads["game_stats"] = ("game_stats", "game_stats.jsonl", stats_bytes, len(ordered_stats))

    catalog_meta_bytes = canonical_json_bytes(
        {
            "synthetic_item_ids": synthetic_ids,
            "snapshot_at_utc": snapshot_at_utc,
            "source_stats_scope": source_stats_scope,
        }
    )
    payloads["catalog_metadata"] = ("catalog_metadata", "catalog_metadata.json", catalog_meta_bytes, None)

    for name in SPLIT_NAMES:
        ds: InteractionDataset = getattr(splits, name)
        inter_rows = sorted(ds.interactions, key=lambda r: (r.user_id, r.item_id))
        payloads[name] = ("interactions", f"{name}.jsonl", canonical_jsonl_bytes(inter_rows), len(inter_rows))

        review_rows = sorted(ds.iter_reviews(), key=lambda r: (r.user_id, r.item_id))
        payloads[f"{name}_reviews"] = (
            "reviews",
            f"{name}_reviews.jsonl",
            canonical_jsonl_bytes(review_rows),
            len(review_rows),
        )

    report_bytes = canonical_json_bytes(splits.report)
    payloads["dataset_report"] = ("report", "dataset_report.json", report_bytes, None)

    if review_evidence:
        ordered_evidence = sorted(review_evidence, key=lambda r: (r.item_id, r.user_id))
        payloads["review_evidence"] = (
            "review_evidence",
            "review_evidence.jsonl",
            canonical_jsonl_bytes(ordered_evidence),
            len(ordered_evidence),
        )

    return payloads, catalog_fp


def build_dataset_bundle(
    splits: DatasetSplits,
    *,
    source_artifacts: Sequence[SourceArtifact],
    preprocessing_spec: Mapping[str, JSONValue],
    split_spec: Mapping[str, JSONValue],
    producer_revision: Optional[str] = None,
    snapshot_at_utc: Optional[str] = None,
    source_stats_scope: str = "catalog_source",
    review_evidence: Sequence[ReviewEvidence] = (),
    output_dir: Optional[Path] = None,
) -> DatasetBundle:
    """Tạo DatasetBundle (in-memory hoặc xuất trọn bộ native bundle ra output_dir)."""
    ext = _ext()
    payloads, catalog_fp = _build_payload_map(
        splits,
        snapshot_at_utc=snapshot_at_utc,
        source_stats_scope=source_stats_scope,
        review_evidence=review_evidence,
    )
    ordered_sources = tuple(sorted(source_artifacts, key=lambda s: s.logical_name))
    artifact_refs = tuple(
        ext.ArtifactRef(
            logical_name=logical_name,
            role=role,
            relative_path=rel_path,
            sha256=_sha256_bytes(raw_bytes),
            size_bytes=len(raw_bytes),
            records=records,
        )
        for logical_name, (role, rel_path, raw_bytes, records) in sorted(payloads.items())
    )

    train: InteractionDataset = splits.train
    split_fps = {name: getattr(splits, name).fingerprint for name in SPLIT_NAMES}
    review_fps = {name: getattr(splits, name).review_fingerprint for name in SPLIT_NAMES}
    split_counts = {name: _split_counts_for(getattr(splits, name)) for name in SPLIT_NAMES}
    ts_summary = {name: _timestamp_summary_for(getattr(splits, name)) for name in SPLIT_NAMES}

    manifest_body: Dict[str, Any] = {
        "schema_version": DATASET_BUNDLE_SCHEMA,
        "producer_revision": producer_revision or detect_producer_revision(),
        "source_artifacts": ordered_sources,
        "preprocessing_spec": preprocessing_spec,
        "split_spec": split_spec,
        "num_users": train.num_users,
        "num_items": train.num_items,
        "mapping_fingerprint": train.mapping_fingerprint,
        "train_fingerprint": train.fingerprint,
        "split_fingerprints": split_fps,
        "review_fingerprints": review_fps,
        "split_counts": split_counts,
        "timestamp_summary": ts_summary,
        "catalog_fingerprint": catalog_fp,
        "artifact_refs": artifact_refs,
    }
    bundle_fp = ext.canonical_sha256(manifest_body)
    manifest = ext.DatasetManifest(bundle_fingerprint=bundle_fp, **manifest_body)
    bundle = ext.DatasetBundle(splits=splits, manifest=manifest)
    _CATALOG_META_BY_CATALOG[train._catalog] = (snapshot_at_utc, source_stats_scope)
    if review_evidence:
        _IN_MEMORY_BUNDLE_EVIDENCE[manifest.bundle_fingerprint] = tuple(
            sorted(review_evidence, key=lambda r: (r.item_id, r.user_id))
        )
    validate_dataset_bundle(bundle)

    if output_dir is not None:
        _publish_bundle_files(Path(output_dir), manifest, payloads)
        _LOADED_BUNDLE_DIRS[manifest.bundle_fingerprint] = Path(output_dir).resolve()
    return bundle


def _publish_bundle_files(
    output_dir: Path,
    manifest: DatasetManifest,
    payloads: Mapping[str, Tuple[str, str, bytes, Optional[int]]],
) -> Path:
    target = output_dir.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging.", dir=str(target.parent)))
    try:
        for _, (_, rel_path, raw_bytes, _) in sorted(payloads.items()):
            dest = _safe_child_path(staging, rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_bytes)
            actual_sha, actual_size = file_sha256_and_size(dest)
            if actual_sha != _sha256_bytes(raw_bytes) or actual_size != len(raw_bytes):
                raise DataValidationError(f"Checksum không khớp sau khi ghi staging payload '{rel_path}'.")

        manifest_dest = staging / "manifest.json"
        manifest_dest.write_bytes(canonical_json_bytes(manifest))

        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.old.", dir=str(target.parent)))
            shutil.rmtree(backup)
            os.replace(target, backup)
            try:
                os.replace(staging, target)
            except BaseException:
                os.replace(backup, target)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target / "manifest.json"


def _rebuild_catalog(
    games: Mapping[str, GameItem],
    stats: Mapping[str, GameStats],
    synthetic_ids: Sequence[str],
) -> Catalog:
    synth_set = set(synthetic_ids)
    missing_synth = synth_set - set(games)
    if missing_synth:
        raise DataValidationError(f"synthetic_item_ids chứa ID không có trong catalog: {sorted(missing_synth)[:5]}.")
    real_games = {k: v for k, v in games.items() if k not in synth_set}
    catalog = Catalog(real_games, stats, extra_item_ids=synthetic_ids)
    # Bảo toàn đối tượng GameItem đã đọc cho synthetic IDs (nếu khác mặc định)
    for synth_id in synthetic_ids:
        catalog.games[synth_id] = games[synth_id]
    return catalog


def validate_dataset_bundle(bundle: DatasetBundle) -> None:
    """Kiểm chứng toàn diện DatasetBundle in-memory theo Contracts Extension v2.1."""
    ext = _ext()
    if not isinstance(bundle, ext.DatasetBundle):
        raise DataValidationError(f"bundle phải là shared DatasetBundle, nhận {type(bundle).__name__}.")
    replace(bundle)
    manifest = bundle.manifest
    splits = bundle.splits

    expected_bundle_fp = compute_bundle_fingerprint(manifest)
    if manifest.bundle_fingerprint != expected_bundle_fp:
        raise DataValidationError("bundle_fingerprint không khớp canonical hash của DatasetManifest.")

    if manifest.preprocessing_spec.get("native_fingerprint_abi") != NATIVE_FINGERPRINT_ABI:
        raise DataValidationError(
            f"native_fingerprint_abi không được hỗ trợ: {manifest.preprocessing_spec.get('native_fingerprint_abi')!r}."
        )

    ref_names = {ref.logical_name for ref in manifest.artifact_refs}
    missing_refs = set(REQUIRED_ARTIFACT_NAMES) - ref_names
    if missing_refs:
        raise DataValidationError(f"Manifest thiếu artifact_refs bắt buộc: {sorted(missing_refs)}.")

    train: InteractionDataset = splits.train
    expected_users = tuple(train.user_mapper.raw_ids)
    expected_items = tuple(train.item_mapper.raw_ids)
    if len(expected_users) != manifest.num_users or len(expected_items) != manifest.num_items:
        raise DataValidationError("Kích thước mapping không khớp manifest.num_users/num_items.")

    seen_across_splits: Dict[Tuple[int, int], str] = {}
    for name in SPLIT_NAMES:
        ds: InteractionDataset = getattr(splits, name)
        if ds.split_name != name:
            raise DataValidationError(f"split_name không khớp: chờ {name!r}, nhận {ds.split_name!r}.")
        if tuple(ds.user_mapper.raw_ids) != expected_users or tuple(ds.item_mapper.raw_ids) != expected_items:
            raise DataValidationError(f"Thứ tự mapping ở split '{name}' khác với tập train.")

        split_pairs: Dict[Tuple[int, int], Tuple[float, int]] = {}
        for inter in ds.interactions:
            if not isinstance(inter, Interaction):
                raise DataValidationError(f"Split '{name}' chứa phần tử không phải Interaction.")
            if inter.user_id < 0 or inter.user_id >= manifest.num_users:
                raise DataValidationError(f"user_id ngoài phạm vi ở split '{name}': {inter.user_id}.")
            if inter.item_id < 0 or inter.item_id >= manifest.num_items:
                raise DataValidationError(f"item_id ngoài phạm vi ở split '{name}': {inter.item_id}.")
            pair = (inter.user_id, inter.item_id)
            if pair in split_pairs:
                raise DataValidationError(f"Trùng cặp {pair} trong split '{name}'.")
            if pair in seen_across_splits:
                raise DataValidationError(
                    f"Cặp {pair} xuất hiện đồng thời ở '{seen_across_splits[pair]}' và '{name}'."
                )
            seen_across_splits[pair] = name
            split_pairs[pair] = (float(inter.rating), int(inter.timestamp))

        seen_reviews = set()
        for review in ds.iter_reviews():
            if not isinstance(review, ReviewRecord):
                raise DataValidationError(f"Split '{name}' chứa phần tử không phải ReviewRecord.")
            pair = (review.user_id, review.item_id)
            if pair in seen_reviews:
                raise DataValidationError(f"Trùng review cho cặp {pair} trong split '{name}'.")
            seen_reviews.add(pair)
            if pair not in split_pairs:
                raise DataValidationError(f"Review {pair} không có interaction tương ứng trong split '{name}'.")
            if (float(review.rating), int(review.timestamp)) != split_pairs[pair]:
                raise DataValidationError(f"Review {pair} lệch rating/timestamp với interaction ở split '{name}'.")

        actual_counts = _split_counts_for(ds)
        if dict(manifest.split_counts[name]) != actual_counts:
            raise DataValidationError(f"split_counts['{name}'] không khớp dữ liệu thực tế.")
        actual_ts = _timestamp_summary_for(ds)
        if dict(manifest.timestamp_summary[name]) != actual_ts:
            raise DataValidationError(f"timestamp_summary['{name}'] không khớp dữ liệu thực tế.")

    for key, game in train.games.items():
        if key != game.item_id:
            raise DataValidationError(f"Catalog key {key!r} không khớp GameItem.item_id {game.item_id!r}.")
    for key, st in train.game_stats.items():
        if key != st.item_id or key not in train.games:
            raise DataValidationError(f"GameStats key {key!r} không hợp lệ hoặc không thuộc catalog.")

    for name in ("validation", "test"):
        ds_other: InteractionDataset = getattr(splits, name)
        if dict(ds_other.games) != dict(train.games) or dict(ds_other.game_stats) != dict(train.game_stats):
            raise DataValidationError(f"Catalog/GameStats ở split '{name}' không đồng nhất với tập train.")

    # Tính lại catalog_fingerprint và toàn bộ payload dựng lại được từ bundle trong bộ nhớ
    catalog_obj = getattr(train, "_catalog", None)
    snapshot_at_utc, source_stats_scope = (
        _CATALOG_META_BY_CATALOG.get(catalog_obj, (None, "catalog_source"))
        if catalog_obj is not None
        else (None, "catalog_source")
    )
    in_mem_evidence = _IN_MEMORY_BUNDLE_EVIDENCE.get(manifest.bundle_fingerprint, ())
    rebuilt_payloads, actual_catalog_fp = _build_payload_map(
        splits,
        snapshot_at_utc=snapshot_at_utc,
        source_stats_scope=source_stats_scope,
        review_evidence=in_mem_evidence,
    )
    if actual_catalog_fp != manifest.catalog_fingerprint:
        raise DataValidationError(
            "catalog_fingerprint trong manifest không khớp dữ liệu catalog/GameStats/synthetic thực tế."
        )

    refs_by_name = {ref.logical_name: ref for ref in manifest.artifact_refs}
    for logical_name, (_, _, raw_bytes, expected_records) in rebuilt_payloads.items():
        ref = refs_by_name.get(logical_name)
        if ref is None:
            raise DataValidationError(f"Manifest thiếu artifact_ref '{logical_name}'.")
        actual_sha = _sha256_bytes(raw_bytes)
        actual_size = len(raw_bytes)
        if ref.sha256 != actual_sha:
            raise DataValidationError(
                f"Checksum artifact_ref '{logical_name}' không khớp nội dung thực tế trong bộ nhớ."
            )
        if ref.size_bytes != actual_size:
            raise DataValidationError(
                f"Kích thước artifact_ref '{logical_name}' không khớp nội dung thực tế trong bộ nhớ."
            )
        if expected_records is not None and ref.records is not None and ref.records != expected_records:
            raise DataValidationError(
                f"Số bản ghi artifact_ref '{logical_name}' ({ref.records}) không khớp thực tế ({expected_records})."
            )


def load_dataset_bundle(manifest_path: Path) -> DatasetBundle:
    """Nạp và xác minh đầy đủ native DatasetBundle từ file manifest.json."""
    try:
        manifest_file = Path(manifest_path).expanduser().resolve()
    except (TypeError, ValueError, OSError) as exc:
        raise DataValidationError(f"manifest_path không hợp lệ: {exc}") from exc
    if not manifest_file.is_file():
        raise DataValidationError(f"Không tìm thấy manifest bundle: {manifest_file}")
    bundle_dir = manifest_file.parent

    ext = _ext()
    raw_manifest = _read_json_object(manifest_file)
    try:
        source_artifacts = tuple(ext.SourceArtifact(**item) for item in raw_manifest["source_artifacts"])
        artifact_refs = tuple(ext.ArtifactRef(**item) for item in raw_manifest["artifact_refs"])
        manifest = ext.DatasetManifest(
            schema_version=raw_manifest["schema_version"],
            bundle_fingerprint=raw_manifest["bundle_fingerprint"],
            producer_revision=raw_manifest["producer_revision"],
            source_artifacts=source_artifacts,
            preprocessing_spec=raw_manifest["preprocessing_spec"],
            split_spec=raw_manifest["split_spec"],
            num_users=raw_manifest["num_users"],
            num_items=raw_manifest["num_items"],
            mapping_fingerprint=raw_manifest["mapping_fingerprint"],
            train_fingerprint=raw_manifest["train_fingerprint"],
            split_fingerprints=raw_manifest["split_fingerprints"],
            review_fingerprints=raw_manifest["review_fingerprints"],
            split_counts=raw_manifest["split_counts"],
            timestamp_summary=raw_manifest["timestamp_summary"],
            catalog_fingerprint=raw_manifest["catalog_fingerprint"],
            artifact_refs=artifact_refs,
        )
    except (KeyError, TypeError) as exc:
        raise DataValidationError(f"DatasetManifest thiếu hoặc sai trường: {exc}") from exc

    if manifest.bundle_fingerprint != compute_bundle_fingerprint(manifest):
        raise DataValidationError("bundle_fingerprint trong manifest.json không khớp nội dung manifest.")

    refs_by_name: Dict[str, ArtifactRef] = {ref.logical_name: ref for ref in manifest.artifact_refs}
    missing_refs = set(REQUIRED_ARTIFACT_NAMES) - set(refs_by_name)
    if missing_refs:
        raise DataValidationError(f"Manifest thiếu artifact bắt buộc: {sorted(missing_refs)}.")

    verified_paths: Dict[str, Path] = {}
    for ref in manifest.artifact_refs:
        resolved = _safe_child_path(bundle_dir, ref.relative_path, forbidden=(manifest_file,))
        if not resolved.is_file():
            raise DataValidationError(f"Thiếu file payload '{ref.relative_path}' trong bundle.")
        actual_sha, actual_size = file_sha256_and_size(resolved)
        if actual_sha != ref.sha256:
            raise DataValidationError(f"Checksum sai cho payload '{ref.logical_name}' ({ref.relative_path}).")
        if actual_size != ref.size_bytes:
            raise DataValidationError(f"Kích thước sai cho payload '{ref.logical_name}' ({ref.relative_path}).")
        verified_paths[ref.logical_name] = resolved

    mapping_raw = _read_json_object(verified_paths["mapping"])
    user_ids = mapping_raw.get("user_ids")
    item_ids = mapping_raw.get("item_ids")
    if not isinstance(user_ids, list) or not isinstance(item_ids, list):
        raise DataValidationError("mapping.json phải chứa danh sách user_ids và item_ids.")
    if refs_by_name["mapping"].records is not None and refs_by_name["mapping"].records != len(user_ids) + len(item_ids):
        raise DataValidationError("Số lượng bản ghi trong mapping.json không khớp manifest.")
    user_mapper = IdMapper(user_ids, missing_error=UnknownUserError, kind="user")
    item_mapper = IdMapper(item_ids, missing_error=UnknownItemError, kind="item")
    if user_mapper.size != manifest.num_users or item_mapper.size != manifest.num_items:
        raise DataValidationError("Kích thước IdMapper không khớp manifest.")

    catalog_rows = _read_jsonl_objects(verified_paths["catalog"])
    if refs_by_name["catalog"].records is not None and refs_by_name["catalog"].records != len(catalog_rows):
        raise DataValidationError("Số bản ghi catalog.jsonl không khớp manifest.")
    games: Dict[str, GameItem] = {}
    for row in catalog_rows:
        try:
            game = GameItem(
                item_id=row["item_id"],
                title=row["title"],
                genres=tuple(row.get("genres", ())),
                price=row.get("price"),
                developer=row.get("developer", "Unknown"),
            )
        except (KeyError, TypeError) as exc:
            raise DataValidationError(f"Bản ghi catalog.jsonl không hợp lệ: {exc}") from exc
        if game.item_id in games:
            raise DataValidationError(f"Trùng item_id trong catalog.jsonl: {game.item_id!r}.")
        games[game.item_id] = game

    stats_rows = _read_jsonl_objects(verified_paths["game_stats"])
    if refs_by_name["game_stats"].records is not None and refs_by_name["game_stats"].records != len(stats_rows):
        raise DataValidationError("Số bản ghi game_stats.jsonl không khớp manifest.")
    stats: Dict[str, GameStats] = {}
    for row in stats_rows:
        try:
            gs = GameStats(
                item_id=row["item_id"],
                positive=int(row["positive"]),
                negative=int(row["negative"]),
                tags=tuple(row.get("tags", ())),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataValidationError(f"Bản ghi game_stats.jsonl không hợp lệ: {exc}") from exc
        if gs.item_id in stats:
            raise DataValidationError(f"Trùng item_id trong game_stats.jsonl: {gs.item_id!r}.")
        stats[gs.item_id] = gs

    catalog_meta = _read_json_object(verified_paths["catalog_metadata"])
    synthetic_ids = catalog_meta.get("synthetic_item_ids")
    if not isinstance(synthetic_ids, list) or any(not isinstance(x, str) for x in synthetic_ids):
        raise DataValidationError("catalog_metadata.json thiếu danh sách synthetic_item_ids hợp lệ.")
    snapshot_at_utc = catalog_meta.get("snapshot_at_utc")
    source_stats_scope = catalog_meta.get("source_stats_scope", "catalog_source")
    if snapshot_at_utc is not None and not isinstance(snapshot_at_utc, str):
        raise DataValidationError("snapshot_at_utc phải là chuỗi hoặc null.")
    if not isinstance(source_stats_scope, str) or not source_stats_scope.strip():
        raise DataValidationError("source_stats_scope phải là chuỗi không rỗng.")

    actual_catalog_fp = compute_catalog_fingerprint(
        games,
        stats,
        synthetic_ids,
        snapshot_at_utc=snapshot_at_utc,
        source_stats_scope=source_stats_scope,
    )
    if actual_catalog_fp != manifest.catalog_fingerprint:
        raise DataValidationError("catalog_fingerprint không khớp dữ liệu catalog đã nạp.")
    catalog = _rebuild_catalog(games, stats, synthetic_ids)
    _CATALOG_META_BY_CATALOG[catalog] = (snapshot_at_utc, source_stats_scope)

    stride = max(item_mapper.size, 1)
    loaded_splits: Dict[str, InteractionDataset] = {}
    for name in SPLIT_NAMES:
        inter_objs = _read_jsonl_objects(verified_paths[name])
        if refs_by_name[name].records is not None and refs_by_name[name].records != len(inter_objs):
            raise DataValidationError(f"Số bản ghi {name}.jsonl không khớp manifest.")

        inter_dtos: List[Interaction] = []
        for obj in inter_objs:
            try:
                inter_dtos.append(
                    Interaction(
                        user_id=obj["user_id"],
                        item_id=obj["item_id"],
                        rating=obj["rating"],
                        timestamp=obj.get("timestamp", 0),
                    )
                )
            except (KeyError, TypeError) as exc:
                raise DataValidationError(f"Bản ghi không hợp lệ trong {name}.jsonl: {exc}") from exc

        pairs_order = [(r.user_id, r.item_id) for r in inter_dtos]
        if pairs_order != sorted(pairs_order):
            raise DataValidationError(f"{name}.jsonl phải được sắp tăng theo (user_id, item_id).")
        if len(set(pairs_order)) != len(pairs_order):
            raise DataValidationError(f"{name}.jsonl chứa cặp (user_id, item_id) trùng lặp.")

        review_key = f"{name}_reviews"
        review_objs = _read_jsonl_objects(verified_paths[review_key])
        if refs_by_name[review_key].records is not None and refs_by_name[review_key].records != len(review_objs):
            raise DataValidationError(f"Số bản ghi {review_key}.jsonl không khớp manifest.")

        texts: Dict[int, str] = {}
        prev_rpair: Optional[Tuple[int, int]] = None
        inter_lookup = {(r.user_id, r.item_id): (r.rating, r.timestamp) for r in inter_dtos}
        for obj in review_objs:
            try:
                review = ReviewRecord(
                    user_id=obj["user_id"],
                    item_id=obj["item_id"],
                    rating=obj["rating"],
                    timestamp=obj["timestamp"],
                    text=obj["text"],
                )
            except (KeyError, TypeError) as exc:
                raise DataValidationError(f"Bản ghi không hợp lệ trong {review_key}.jsonl: {exc}") from exc
            pair = (review.user_id, review.item_id)
            if prev_rpair is not None and pair <= prev_rpair:
                raise DataValidationError(f"{review_key}.jsonl phải sắp tăng chặt theo (user_id, item_id).")
            prev_rpair = pair
            if inter_lookup.get(pair) != (review.rating, review.timestamp):
                raise DataValidationError(f"Review {pair} không khớp interaction tương ứng trong {name}.jsonl.")
            texts[review.user_id * stride + review.item_id] = review.text

        users_arr = np.fromiter((r.user_id for r in inter_dtos), dtype=np.int64, count=len(inter_dtos))
        items_arr = np.fromiter((r.item_id for r in inter_dtos), dtype=np.int64, count=len(inter_dtos))
        ratings_arr = np.fromiter((r.rating for r in inter_dtos), dtype=np.float64, count=len(inter_dtos))
        stamps_arr = np.fromiter((r.timestamp for r in inter_dtos), dtype=np.int64, count=len(inter_dtos))

        loaded_splits[name] = InteractionDataset.from_arrays(
            split_name=name,
            catalog=catalog,
            user_mapper=user_mapper,
            item_mapper=item_mapper,
            users=users_arr,
            items=items_arr,
            ratings=ratings_arr,
            timestamps=stamps_arr,
            texts=texts,
        )

    report = _read_json_object(verified_paths["dataset_report"])
    # Gắn đường dẫn thư mục bundle nội bộ vào splits.report hoặc helper để hook evidence có thể tra cứu
    splits = DatasetSplits(
        train=loaded_splits["train"],
        validation=loaded_splits["validation"],
        test=loaded_splits["test"],
        report=report,
    )
    bundle = ext.DatasetBundle(splits=splits, manifest=manifest)
    validate_dataset_bundle(bundle)

    # Lưu vị trí file manifest trên ổ đĩa trong registry nội bộ theo bundle_fingerprint (read-only lookup)
    _LOADED_BUNDLE_DIRS[manifest.bundle_fingerprint] = bundle_dir
    return bundle


_LOADED_BUNDLE_DIRS: Dict[str, Path] = {}
_IN_MEMORY_BUNDLE_EVIDENCE: Dict[str, Tuple[ReviewEvidence, ...]] = {}
_CATALOG_META_BY_CATALOG: "weakref.WeakKeyDictionary[Any, Tuple[Optional[str], str]]" = weakref.WeakKeyDictionary()


def get_bundle_directory(bundle: DatasetBundle) -> Optional[Path]:
    """Trả về thư mục gốc trên đĩa của bundle đã nạp (nếu có)."""
    return _LOADED_BUNDLE_DIRS.get(bundle.manifest.bundle_fingerprint)


def get_in_memory_bundle_evidence(bundle: DatasetBundle) -> Optional[Tuple[ReviewEvidence, ...]]:
    """Trả về ReviewEvidence lưu kèm bundle in-memory (nếu có)."""
    return _IN_MEMORY_BUNDLE_EVIDENCE.get(bundle.manifest.bundle_fingerprint)


__all__ = [
    "DATASET_BUNDLE_SCHEMA",
    "NATIVE_FINGERPRINT_ABI",
    "REQUIRED_ARTIFACT_NAMES",
    "build_dataset_bundle",
    "canonical_json_bytes",
    "canonical_jsonl_bytes",
    "compute_bundle_fingerprint",
    "compute_catalog_fingerprint",
    "detect_producer_revision",
    "file_sha256_and_size",
    "get_bundle_directory",
    "load_dataset_bundle",
    "validate_dataset_bundle",
]
