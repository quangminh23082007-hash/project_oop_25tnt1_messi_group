"""Integration tests cho boundary Data <-> Evaluation theo Contracts Extension v2.1."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.contracts.extensions import ArtifactRef, DatasetBundle, ReviewSelection, to_jsonable
from src.data import (
    DataPipeline,
    load_dataset_bundle,
    load_review_selection,
    load_train_review_evidence,
    save_review_selection,
    select_train_reviews,
    standard_review_quality_config,
    validate_dataset_bundle,
    validate_review_quality_config,
)
from src.models.text_features import build_item_features
from tests.test_review_quality import _write_event_dataset


class TestDataEvaluationIntegration(unittest.TestCase):
    def test_full_evaluation_boundary_flow(self) -> None:
        """Giả lập đúng trình tự gọi của benchmarks/providers.py và benchmarks/feature_artifacts.py."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _write_event_dataset(root)
            bundle_dir = root / "native_bundle"
            store_root = root / "artifact_store"

            # 1. Producer tạo native bundle trên đĩa
            DataPipeline(dedup_strategy="best_review").prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                output_dir=bundle_dir,
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            manifest_path = bundle_dir / "manifest.json"

            # 2. Boundary providers.py: load_dataset_bundle + validate_dataset_bundle + replace(bundle)
            bundle = load_dataset_bundle(manifest_path)
            self.assertIsInstance(bundle, DatasetBundle)
            validate_dataset_bundle(bundle)
            replace(bundle)

            # 3. Boundary feature_artifacts.py: load_train_review_evidence + preflight validate + select + save + load
            train = bundle.splits.train
            evidence = load_train_review_evidence(bundle)
            quality = standard_review_quality_config()

            validate_review_quality_config(train, quality, evidence=evidence, dataset_manifest=bundle.manifest)
            selection = select_train_reviews(train, quality, evidence=evidence, dataset_manifest=bundle.manifest)
            self.assertIsInstance(selection, ReviewSelection)

            sel_manifest_path = save_review_selection(selection, artifact_store_root=store_root)
            raw_manifest = json.loads(sel_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_manifest["schema_version"], "review_selection/2.1")
            self.assertEqual(raw_manifest["identity_profile"], "native_dataset_v1")
            expected_manifest_keys = {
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
            self.assertEqual(set(raw_manifest), expected_manifest_keys)
            refs = {item["logical_name"]: ArtifactRef(**item) for item in raw_manifest["payloads"]}
            self.assertEqual(set(refs), {"selection", "evidence", "decisions"})
            self.assertEqual(refs["selection"].relative_path, "selection.jsonl")
            self.assertEqual(refs["evidence"].relative_path, "evidence.jsonl")
            self.assertEqual(refs["decisions"].relative_path, "decisions.jsonl")
            self.assertEqual(raw_manifest["report"], to_jsonable(selection.report))

            reloaded = load_review_selection(sel_manifest_path, train)
            self.assertEqual(reloaded, selection)

            # 4. Nối train dataset gốc sang build_item_features của tầng Model vẫn giữ nguyên hợp đồng Phase 1
            features, feat_report = build_item_features(
                train,
                lambda batch: np.ones((len(batch), 4), dtype=np.float32),
                encoder_name="dummy-encoder",
                encoder_revision="rev1",
            )
            self.assertEqual(features.values.shape, (train.num_items, 4))
            self.assertGreater(feat_report["reviews_used"], 0)


if __name__ == "__main__":
    unittest.main()
