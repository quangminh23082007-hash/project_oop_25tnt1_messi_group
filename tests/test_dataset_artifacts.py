"""Tests cho native DatasetBundle persistence, validation và reload."""

from __future__ import annotations

import csv
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.contracts.dto import DatasetSplits
from src.contracts.exceptions import DataValidationError
from src.contracts.extensions import DatasetBundle
from src.data import DataPipeline, load_dataset_bundle, validate_dataset_bundle
from src.data.artifacts import compute_bundle_fingerprint


def _build_sample_inputs(root: Path) -> tuple[Path, Path, Path]:
    games_path = root / "games.parquet"
    inter_path = root / "interactions.parquet"
    reviews_path = root / "reviews.csv"

    # Game "5" không có trong catalog -> sẽ trở thành synthetic item; game "99" ngoài train mapping
    pd.DataFrame(
        {
            "game_id": ["1", "2", "3", "4", "99"],
            "name": ["G1", "G2", "G3", "G4", "Outside"],
            "price": [9.99, None, 0.0, 19.99, 4.99],
            "genres": ['["Action"]', '["RPG"]', '["Indie"]', '["Strategy"]', '["Casual"]'],
            "positive": [100, 50, 20, 80, 10],
            "negative": [10, 5, 2, 4, 1],
            "tags": ['["Fast"]', '["Story"]', '["2D"]', '["Tactics"]', '[]'],
            "developer": ["DevA", "DevB", "DevC", "DevD", "DevE"],
        }
    ).to_parquet(games_path, index=False)

    # Bao gồm cả nhãn 0.0, interaction không text và synthetic item "5"
    rows = []
    review_rows = []
    ev_idx = 0
    for u in ("u1", "u2", "u3", "u4"):
        for g_idx, g in enumerate(("1", "2", "3", "4", "5"), 1):
            ev_idx += 1
            ev_id = f"ev_{ev_idx}"
            rec = not (u == "u2" and g == "3")
            ts = 1_700_000_000_000 + ev_idx * 1000
            rows.append((u, g, rec, 1.5, 90.0, 1.0, ts, ev_id))
            if not (u == "u1" and g == "5"):
                review_rows.append((u, g, f"Detailed review for {u}-{g} gameplay.", ev_id))

    pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "game_id",
            "recommended",
            "playtime",
            "playtime_minutes",
            "helpfulness",
            "timestamp",
            "event_id",
        ],
    ).to_parquet(inter_path, index=False)

    with open(reviews_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "game_id", "review", "event_id"])
        writer.writerows(review_rows)

    return games_path, inter_path, reviews_path


class TestDatasetArtifacts(unittest.TestCase):
    def test_round_trip_preserves_mapping_catalog_synthetic_stats_and_fingerprints(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _build_sample_inputs(root)
            bundle_dir = root / "native_bundle"

            built = DataPipeline().prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                output_dir=bundle_dir,
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            manifest_path = bundle_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file())

            reloaded = load_dataset_bundle(manifest_path)
            self.assertIsInstance(reloaded, DatasetBundle)
            validate_dataset_bundle(reloaded)

            self.assertEqual(reloaded.manifest, built.manifest)
            self.assertEqual(reloaded.splits.train.mapping_fingerprint, built.splits.train.mapping_fingerprint)
            for name in ("train", "validation", "test"):
                ds_new = getattr(reloaded.splits, name)
                ds_old = getattr(built.splits, name)
                self.assertEqual(ds_new.fingerprint, ds_old.fingerprint)
                self.assertEqual(ds_new.review_fingerprint, ds_old.review_fingerprint)
                self.assertEqual(ds_new.interactions, ds_old.interactions)
                self.assertEqual(list(ds_new.iter_reviews()), list(ds_old.iter_reviews()))

            # Bảo toàn catalog ngoài train mapping, GameStats và synthetic IDs
            self.assertIn("99", reloaded.splits.train.games)
            self.assertEqual(reloaded.splits.train.game_stats["1"].positive, 100)
            self.assertEqual(reloaded.splits.train.num_synthetic_items, 1)
            self.assertIn("5", reloaded.splits.train._catalog.synthetic_ids)
            self.assertEqual(reloaded.splits.report, built.splits.report)

            # Kiểm tra nhãn 0 và interaction không text vẫn được giữ
            total_neg = sum(getattr(reloaded.splits, s).num_negative for s in ("train", "validation", "test"))
            total_inter = sum(getattr(reloaded.splits, s).num_interactions for s in ("train", "validation", "test"))
            total_rev = sum(getattr(reloaded.splits, s).num_reviews for s in ("train", "validation", "test"))
            self.assertGreaterEqual(total_neg, 1)
            self.assertGreater(total_inter, total_rev)

    def test_loader_rejects_tampered_payload_missing_file_traversal_and_nan(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _build_sample_inputs(root)
            bundle_dir = root / "bundle"
            DataPipeline().prepare_bundle(
                str(games_path), str(inter_path), reviews_path=str(reviews_path), output_dir=bundle_dir
            )
            manifest_path = bundle_dir / "manifest.json"

            # 1. Sửa byte payload -> sai checksum
            train_file = bundle_dir / "train.jsonl"
            orig_bytes = train_file.read_bytes()
            train_file.write_bytes(orig_bytes + b" ")
            with self.assertRaises(DataValidationError):
                load_dataset_bundle(manifest_path)
            train_file.write_bytes(orig_bytes)

            # 2. Thiếu file payload
            report_file = bundle_dir / "dataset_report.json"
            report_bytes = report_file.read_bytes()
            report_file.unlink()
            with self.assertRaises(DataValidationError):
                load_dataset_bundle(manifest_path)
            report_file.write_bytes(report_bytes)

            # 3. Path traversal hoặc self-reference trong manifest
            orig_manifest = manifest_path.read_text(encoding="utf-8")
            raw = json.loads(orig_manifest)
            raw["artifact_refs"][0]["relative_path"] = "../escape.json"
            manifest_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_dataset_bundle(manifest_path)

            raw = json.loads(orig_manifest)
            raw["artifact_refs"][0]["relative_path"] = "manifest.json"
            manifest_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_dataset_bundle(manifest_path)

            # 4. JSON chứa NaN
            manifest_path.write_text(orig_manifest.replace('"num_users":', '"extra_nan":NaN,"num_users":'), encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_dataset_bundle(manifest_path)
            manifest_path.write_text(orig_manifest, encoding="utf-8")

            # Xác nhận khôi phục xong nạp lại bình thường
            load_dataset_bundle(manifest_path)

    def test_validate_in_memory_rejects_mutated_report_and_fake_catalog_fingerprint(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _build_sample_inputs(root)
            bundle = DataPipeline().prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            validate_dataset_bundle(bundle)

            # Case 1: Thay bundle.splits.report nhưng giữ nguyên artifact_ref dataset_report cũ
            tampered_report = dict(bundle.splits.report)
            tampered_report["tampered"] = True
            tampered_splits = DatasetSplits(
                train=bundle.splits.train,
                validation=bundle.splits.validation,
                test=bundle.splits.test,
                report=tampered_report,
            )
            bad_report_bundle = DatasetBundle(splits=tampered_splits, manifest=bundle.manifest)
            with self.assertRaises(DataValidationError):
                validate_dataset_bundle(bad_report_bundle)

            # Case 2: Giả manifest.catalog_fingerprint rồi tính lại bundle_fingerprint cho manifest
            fake_catalog_fp = hashlib.sha256(b"fake-catalog").hexdigest()
            manifest_with_fake_cat = replace(bundle.manifest, catalog_fingerprint=fake_catalog_fp)
            rehashed_manifest = replace(
                manifest_with_fake_cat,
                bundle_fingerprint=compute_bundle_fingerprint(manifest_with_fake_cat),
            )
            bad_cat_bundle = DatasetBundle(splits=bundle.splits, manifest=rehashed_manifest)
            with self.assertRaises(DataValidationError):
                validate_dataset_bundle(bad_cat_bundle)


if __name__ == "__main__":
    unittest.main()
