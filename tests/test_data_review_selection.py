"""Tests cho derived ReviewSelection, decisions, persistence và bất biến nguồn."""

from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from src.contracts.exceptions import DataValidationError
from src.contracts.extensions import ReviewEvidence, ReviewQualityConfig, canonical_sha256
from src.data import (
    DataPipeline,
    disabled_review_quality_config,
    load_review_selection,
    load_train_review_evidence,
    save_review_selection,
    select_train_reviews,
    standard_review_quality_config,
)
from tests.test_review_quality import _write_event_dataset


class TestReviewSelection(unittest.TestCase):
    def test_quality_off_keeps_all_and_preserves_source_immutability(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _write_event_dataset(root)
            bundle = DataPipeline().prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            train = bundle.splits.train
            before_state = (
                train.mapping_fingerprint,
                train.fingerprint,
                train.review_fingerprint,
                train.interactions,
                list(train.iter_reviews()),
            )

            selection = select_train_reviews(
                train,
                disabled_review_quality_config(),
                evidence=load_train_review_evidence(bundle),
                dataset_manifest=bundle.manifest,
            )
            after_state = (
                train.mapping_fingerprint,
                train.fingerprint,
                train.review_fingerprint,
                train.interactions,
                list(train.iter_reviews()),
            )
            self.assertEqual(before_state, after_state)
            self.assertEqual(selection.report.input_review_count, train.num_reviews)
            self.assertEqual(selection.report.selected_review_count, train.num_reviews)
            self.assertEqual(selection.report.rejected_review_count, 0)
            self.assertEqual(len(selection.decisions), train.num_reviews)

    def test_overlapping_reasons_empty_selection_and_disk_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _write_event_dataset(root)
            bundle = DataPipeline().prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            train = bundle.splits.train
            evidence = load_train_review_evidence(bundle)
            cfg = standard_review_quality_config()

            selection = select_train_reviews(
                train,
                cfg,
                evidence=evidence,
                dataset_manifest=bundle.manifest,
            )
            # Kiểm tra canonical order (item_id, user_id) và 3 hashes
            self.assertEqual(selection.records, tuple(sorted(selection.records, key=lambda r: (r.item_id, r.user_id))))
            self.assertEqual(selection.decisions, tuple(sorted(selection.decisions, key=lambda r: (r.item_id, r.user_id))))
            self.assertEqual(selection.evidence, tuple(sorted(selection.evidence, key=lambda r: (r.item_id, r.user_id))))
            self.assertEqual(
                selection.quality_config_fingerprint,
                canonical_sha256({"schema": "review_quality/1", "config": cfg}),
            )

            # Save/Load thật trên ổ đĩa phải round-trip chính xác
            store_root = root / "artifact_store"
            manifest_path = save_review_selection(selection, artifact_store_root=store_root)
            self.assertEqual(
                manifest_path,
                (store_root / "review_selections" / selection.selection_fingerprint / "selection_manifest.json").resolve(),
            )
            reloaded = load_review_selection(manifest_path, train)
            self.assertEqual(reloaded, selection)

            # Sửa nội dung payload selection.jsonl phải bị từ chối khi load
            sel_file = manifest_path.parent / "selection.jsonl"
            orig = sel_file.read_bytes()
            sel_file.write_bytes(orig + b"\n")
            with self.assertRaises(DataValidationError):
                load_review_selection(manifest_path, train)
            sel_file.write_bytes(orig)

            # Selection rỗng vẫn hợp lệ có report đúng
            impossible_cfg = ReviewQualityConfig(10_000, None, None, {}, None, "keep")
            empty_sel = select_train_reviews(train, impossible_cfg, evidence=evidence, dataset_manifest=bundle.manifest)
            self.assertEqual(empty_sel.records, ())
            self.assertEqual(empty_sel.report.selected_review_count, 0)
            self.assertEqual(empty_sel.report.items_with_selected_reviews, 0)
            self.assertEqual(empty_sel.report.items_without_selected_reviews, train.num_items)

            empty_manifest = save_review_selection(empty_sel, artifact_store_root=store_root)
            self.assertEqual(load_review_selection(empty_manifest, train), empty_sel)

    def test_missing_playtime_policies_vs_corrupt_evidence(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _write_event_dataset(root)
            bundle = DataPipeline().prepare_bundle(str(games_path), str(inter_path), reviews_path=str(reviews_path))
            train = bundle.splits.train

            # Thiếu evidence -> keep giữ review nhưng tăng missing_playtime_count
            cfg_keep = ReviewQualityConfig(None, None, None, {}, 30.0, "keep")
            sel_keep = select_train_reviews(train, cfg_keep, evidence=(), dataset_manifest=bundle.manifest)
            self.assertEqual(sel_keep.report.missing_playtime_count, train.num_reviews)
            self.assertEqual(sel_keep.report.selected_review_count, train.num_reviews)
            self.assertTrue(all(d.missing_playtime and d.kept for d in sel_keep.decisions))

            # drop -> từ chối với reason playtime_missing
            cfg_drop = ReviewQualityConfig(None, None, None, {}, 30.0, "drop")
            sel_drop = select_train_reviews(train, cfg_drop, evidence=(), dataset_manifest=bundle.manifest)
            self.assertEqual(sel_drop.report.selected_review_count, 0)
            self.assertEqual(sel_drop.report.reason_counts.get("playtime_missing"), train.num_reviews)

            # error -> ném DataValidationError
            cfg_err = ReviewQualityConfig(None, None, None, {}, 30.0, "error")
            with self.assertRaises(DataValidationError):
                select_train_reviews(train, cfg_err, evidence=(), dataset_manifest=bundle.manifest)

            # Evidence hỏng (sai timestamp hoặc sai source_artifact_sha256) phải bị từ chối kể cả khi policy='keep'
            first_review = next(iter(train.iter_reviews()))
            bad_ev = ReviewEvidence(
                user_id=first_review.user_id,
                item_id=first_review.item_id,
                source_event_id="ev_bad",
                source_artifact_sha256=hashlib.sha256(b"wrong").hexdigest(),
                review_timestamp_ms=first_review.timestamp,
                playtime_minutes=120.0,
                playtime_source_field="playtime_minutes",
                playtime_source_unit="minutes",
                playtime_basis="at_review",
                playtime_available_at_ms=first_review.timestamp,
            )
            with self.assertRaises(DataValidationError):
                select_train_reviews(train, cfg_keep, evidence=(bad_ev,), dataset_manifest=bundle.manifest)

            good_sha = bundle.manifest.source_artifacts[0].sha256
            wrong_ts_ev = replace(bad_ev, source_artifact_sha256=good_sha, review_timestamp_ms=first_review.timestamp + 1)
            with self.assertRaises(DataValidationError):
                select_train_reviews(train, cfg_keep, evidence=(wrong_ts_ev,), dataset_manifest=bundle.manifest)


if __name__ == "__main__":
    unittest.main()
