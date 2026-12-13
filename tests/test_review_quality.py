"""Unit tests cho ReviewQualityConfig chung, spam rule, event association và dedup."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.contracts.exceptions import ConfigurationError, DataValidationError
from src.contracts.extensions import ReviewEvidence, ReviewQualityConfig
from src.data import (
    DataPipeline,
    disabled_review_quality_config,
    load_train_review_evidence,
    select_train_reviews,
    standard_review_quality_config,
    strict_review_quality_config,
    validate_review_quality_config,
)
from src.data.ingest import build_parquet_from_raw
from src.data.review_quality import (
    SPAM_RULE_ID,
    SPAM_RULE_REVISION,
    LegacyReviewQualityConfig,
    LegacyReviewQualityFilter,
)


def _write_event_dataset(root: Path) -> tuple[Path, Path, Path]:
    games_path = root / "games.parquet"
    inter_path = root / "interactions.parquet"
    reviews_path = root / "reviews.csv"

    pd.DataFrame(
        {
            "game_id": ["1", "2", "3", "4", "99"],
            "name": ["G1", "G2", "G3", "G4", "OutsideTrain"],
            "price": [10.0, 20.0, 0.0, 15.0, 5.0],
            "genres": ['["Action"]', '["RPG"]', '["Indie"]', '["Strategy"]', '["Puzzle"]'],
            "positive": [10, 10, 10, 10, 2],
            "negative": [1, 1, 1, 1, 0],
            "tags": ["[]", "[]", "[]", "[]", "[]"],
            "developer": ["Dev", "Dev", "Dev", "Dev", "Dev"],
        }
    ).to_parquet(games_path, index=False)

    # u1-1 có 2 sự kiện trùng: ev_short (cũ, playtime=6 phút, text ngắn) và ev_good (playtime=1200 phút, text chi tiết)
    # u1-1 còn có ev_latest (mới hơn nhưng không có review và playtime thấp) để kiểm tra best_review != latest
    pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1", "u1", "u1", "u2", "u2", "u2", "u2", "u3", "u3", "u3", "u3"],
            "game_id": ["1", "1", "1", "2", "3", "4", "1", "2", "3", "4", "1", "2", "3", "4"],
            "recommended": [False, True, False, True, True, True, True, True, False, True, True, True, True, True],
            "playtime": [0.1, 20.0, 0.2, 15.0, 12.0, 11.0, 10.0, 10.0, 0.2, 10.0, 10.0, 10.0, 10.0, 10.0],
            "playtime_minutes": [6.0, 1200.0, 12.0, 900.0, 720.0, 660.0, 600.0, 600.0, 12.0, 600.0, 600.0, 600.0, 600.0, 600.0],
            "helpfulness": [0.0, 5.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "timestamp": [1000, 2000, 9000, 2000, 3000, 4000, 1000, 2000, 3000, 4000, 1000, 2000, 3000, 4000],
            "event_id": [
                "ev_u1_1_short",
                "ev_u1_1_good",
                "ev_u1_1_latest_notext",
                "ev_u1_2",
                "ev_u1_3",
                "ev_u1_4",
                "ev_u2_1",
                "ev_u2_2",
                "ev_u2_3",
                "ev_u2_4",
                "ev_u3_1",
                "ev_u3_2",
                "ev_u3_3",
                "ev_u3_4",
            ],
        }
    ).to_parquet(inter_path, index=False)

    with open(reviews_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "game_id", "review", "event_id"])
        writer.writerow(["u1", "1", "gg", "ev_u1_1_short"])
        writer.writerow(["u1", "1", "Deep tactical combat with great replay value.", "ev_u1_1_good"])
        writer.writerow(["u1", "2", "Rich RPG storyline and memorable characters.", "ev_u1_2"])
        writer.writerow(["u1", "3", "Tight controls and creative boss fights.", "ev_u1_3"])
        writer.writerow(["u1", "4", "Solid multiplayer progression and maps.", "ev_u1_4"])
        writer.writerow(["u2", "1", "Fun action gameplay with friends.", "ev_u2_1"])
        writer.writerow(["u2", "2", "10/10 !!! $$$ ###", "ev_u2_2"])
        writer.writerow(["u2", "3", "Beautiful pixel art and music.", "ev_u2_3"])
        writer.writerow(["u2", "4", "Smart strategy mechanics and balance.", "ev_u2_4"])
        writer.writerow(["u3", "1", "Fast paced combat and responsive controls.", "ev_u3_1"])
        writer.writerow(["u3", "2", "Engaging world building and side quests.", "ev_u3_2"])
        writer.writerow(["u3", "3", "Clever level design with great atmosphere.", "ev_u3_3"])
        writer.writerow(["u3", "4", "Rewarding tactical depth and AI.", "ev_u3_4"])

    return games_path, inter_path, reviews_path


class TestSharedReviewQualityConfig(unittest.TestCase):
    def test_shared_config_validation_and_presets(self) -> None:
        self.assertIsInstance(disabled_review_quality_config(), ReviewQualityConfig)
        self.assertIsInstance(standard_review_quality_config(), ReviewQualityConfig)
        self.assertIsInstance(strict_review_quality_config(), ReviewQualityConfig)
        self.assertEqual(standard_review_quality_config().min_playtime_minutes, 30.0)
        self.assertEqual(strict_review_quality_config().min_playtime_minutes, 60.0)

        with self.assertRaises(ConfigurationError):
            ReviewQualityConfig(True, None, None, {}, None, "keep")  # bool min_text_chars
        with self.assertRaises(ConfigurationError):
            ReviewQualityConfig(0, None, None, {}, None, "keep")
        with self.assertRaises(ConfigurationError):
            ReviewQualityConfig(None, None, None, {}, -1.0, "keep")
        with self.assertRaises(ConfigurationError):
            ReviewQualityConfig(None, None, None, {}, float("nan"), "keep")
        with self.assertRaises(ConfigurationError):
            ReviewQualityConfig(None, SPAM_RULE_ID, "latest", {}, None, "keep")

    def test_preflight_rejects_unknown_spam_rule_and_params(self) -> None:
        with TemporaryDirectory() as tmp:
            games_path, inter_path, reviews_path = _write_event_dataset(Path(tmp))
            bundle = DataPipeline().prepare_bundle(str(games_path), str(inter_path), reviews_path=str(reviews_path))
            train = bundle.splits.train

            bad_rule = ReviewQualityConfig(None, "unknown_rule", "1.0.0", {}, None, "keep")
            with self.assertRaises(ConfigurationError):
                validate_review_quality_config(train, bad_rule, dataset_manifest=bundle.manifest)

            bad_rev = ReviewQualityConfig(None, SPAM_RULE_ID, "9.9.9", {}, None, "keep")
            with self.assertRaises(ConfigurationError):
                validate_review_quality_config(train, bad_rev, dataset_manifest=bundle.manifest)

            bad_param = ReviewQualityConfig(None, SPAM_RULE_ID, SPAM_RULE_REVISION, {"unknown_k": 1}, None, "keep")
            with self.assertRaises(ConfigurationError):
                validate_review_quality_config(train, bad_param, dataset_manifest=bundle.manifest)

    def test_min_text_chars_uses_len_strip_boundary(self) -> None:
        with TemporaryDirectory() as tmp:
            games_path, inter_path, reviews_path = _write_event_dataset(Path(tmp))
            bundle = DataPipeline().prepare_bundle(str(games_path), str(inter_path), reviews_path=str(reviews_path))
            train = bundle.splits.train
            # Chọn review ngắn nhất có trong train và đặt ngưỡng đúng bằng len(text.strip())
            sample_review = next(iter(train.iter_reviews()))
            exact_len = len(sample_review.text.strip())

            cfg_equal = ReviewQualityConfig(exact_len, None, None, {}, None, "keep")
            sel_equal = select_train_reviews(train, cfg_equal, dataset_manifest=bundle.manifest)
            kept_pairs_eq = {(r.user_id, r.item_id) for r in sel_equal.records}
            self.assertIn((sample_review.user_id, sample_review.item_id), kept_pairs_eq)

            cfg_above = ReviewQualityConfig(exact_len + 1, None, None, {}, None, "keep")
            sel_above = select_train_reviews(train, cfg_above, dataset_manifest=bundle.manifest)
            kept_pairs_above = {(r.user_id, r.item_id) for r in sel_above.records}
            self.assertNotIn((sample_review.user_id, sample_review.item_id), kept_pairs_above)

    def test_event_association_best_review_and_pair_level_rejection(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path, inter_path, reviews_path = _write_event_dataset(root)

            # best_review phải chọn ev_u1_1_good (rating=1.0, ts=2000, playtime=1200) thay vì ev_u1_1_latest_notext (ts=9000)
            bundle = DataPipeline(dedup_strategy="best_review").prepare_bundle(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
                playtime_source_unit="hours",
                playtime_basis="at_review",
            )
            u1 = bundle.splits.train.user_mapper.to_idx("u1")
            g1 = bundle.splits.train.item_mapper.to_idx("1")
            u1_g1_rows = [
                (ds.split_name, r.rating, r.timestamp, ds.get_review("u1", "1"))
                for ds in (bundle.splits.train, bundle.splits.validation, bundle.splits.test)
                for r in ds.interactions
                if r.user_id == u1 and r.item_id == g1
            ]
            self.assertEqual(len(u1_g1_rows), 1)
            _, rating_val, ts_val, review_text = u1_g1_rows[0]
            self.assertEqual(rating_val, 1.0)
            self.assertEqual(ts_val, 2_000_000)  # 2000s -> 2_000_000 ms UTC
            self.assertEqual(review_text, "Deep tactical combat with great replay value.")

            # Evidence của train phải gắn đúng từng event, không mượn playtime giữa các duplicate
            evidence = load_train_review_evidence(bundle)
            self.assertGreater(len(evidence), 0)
            for ev in evidence:
                self.assertIsInstance(ev, ReviewEvidence)

            # Khi tệp reviews.csv không có event_id và interactions có duplicate -> best_review phải bị từ chối
            pair_only_reviews = root / "reviews_pair_only.csv"
            with open(reviews_path, encoding="utf-8", newline="") as src, open(
                pair_only_reviews, "w", encoding="utf-8", newline=""
            ) as dst:
                reader = csv.DictReader(src)
                writer = csv.writer(dst)
                writer.writerow(["user_id", "game_id", "review"])
                for row in reader:
                    writer.writerow([row["user_id"], row["game_id"], row["review"]])

            with self.assertRaises(DataValidationError):
                DataPipeline(dedup_strategy="best_review").prepare(
                    str(games_path),
                    str(inter_path),
                    reviews_path=str(pair_only_reviews),
                )

    def test_ingest_preserves_event_id_and_unfiltered_source(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_reviews = root / "Games_Reviews"
            raw_reviews.mkdir()
            games_json = root / "games.json"
            games_json.write_text(json.dumps({"10": {"name": "Game 10"}}), encoding="utf-8")
            with open(raw_reviews / "10_2.csv", "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["user", "recommend", "playtime", "helpfulness", "post_date", "review"])
                writer.writerow(["u1", "Recommended", "0.5", "2", "2022-01-01", "gg"])
                writer.writerow(["u2", "Recommended", "", "0", "2022-01-02", "Great game!"])

            out_dir = root / "processed"
            build_parquet_from_raw(
                out_dir,
                games_json=games_json,
                reviews_dir=raw_reviews,
                min_reviews_per_game=0,
                playtime_source_unit="hours",
                playtime_basis="at_review",
                verbose=False,
            )
            frame = pd.read_parquet(out_dir / "interactions.parquet")
            self.assertIn("event_id", frame.columns)
            self.assertIn("playtime_minutes", frame.columns)
            self.assertEqual(float(frame.loc[0, "playtime_minutes"]), 30.0)  # 0.5h = 30m
            self.assertTrue(pd.isna(frame.loc[1, "playtime_minutes"]))  # thiếu không biến thành 0

            with open(out_dir / "reviews.csv", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["event_id"], frame.loc[0, "event_id"])
            self.assertEqual(rows[0]["review"], "gg")  # source chưa bị lọc phá hủy

    def test_legacy_adapter_to_shared_config(self) -> None:
        legacy = LegacyReviewQualityConfig(min_chars=20, min_words=4, min_playtime=0.5, strip_urls_and_bbcode=True)
        shared = legacy.to_shared_config(playtime_unit="hours")
        self.assertIsInstance(shared, ReviewQualityConfig)
        self.assertEqual(shared.min_text_chars, 20)
        self.assertEqual(shared.min_playtime_minutes, 30.0)
        self.assertEqual(shared.spam_rule_id, SPAM_RULE_ID)
        flt = LegacyReviewQualityFilter(legacy)
        self.assertTrue(flt.evaluate("[b]Nice[/b] strategy game with friends", playtime=2.0).accepted)


if __name__ == "__main__":
    unittest.main()
