"""Unit tests cho bộ lọc chất lượng review text và tích hợp Data layer."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.contracts.exceptions import InvalidParameterError
from src.data import (
    DataPipeline,
    ReviewQualityConfig,
    ReviewQualityFilter,
    ReviewQualityStats,
)
from src.data.ingest import build_parquet_from_raw
from src.data.loader import ParquetDataLoader
from src.models.text_features import build_item_features


class TestReviewQualityFilter(unittest.TestCase):
    def test_config_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(InvalidParameterError):
            ReviewQualityConfig(min_alpha_ratio=1.5)
        with self.assertRaises(InvalidParameterError):
            ReviewQualityConfig(min_playtime=-1.0)
        with self.assertRaises(InvalidParameterError):
            ReviewQualityConfig(min_words=-1)
        with self.assertRaises(InvalidParameterError):
            ReviewQualityConfig(max_chars=0)

    def test_evaluate_rejects_low_quality_reasons(self) -> None:
        flt = ReviewQualityFilter(ReviewQualityConfig.standard())

        self.assertEqual(flt.evaluate("   ").reason, "blank")
        self.assertEqual(
            flt.evaluate("Great combat and exploration!", playtime=0.1).reason,
            "low_playtime",
        )
        self.assertEqual(flt.evaluate("Good", playtime=5.0).reason, "too_short")
        self.assertEqual(
            flt.evaluate("Supercalifragilisticexpialidocious!", playtime=5.0).reason,
            "too_few_words",
        )
        self.assertEqual(
            flt.evaluate("10/10 !!! 100% $$$ ### @@@", playtime=5.0).reason,
            "low_alpha_ratio",
        )
        self.assertEqual(
            flt.evaluate("Nice game aaaaaaaaaa really fun", playtime=5.0).reason,
            "repeated_chars",
        )

    def test_clean_strips_bbcode_urls_and_normalizes_whitespace(self) -> None:
        flt = ReviewQualityFilter(
            ReviewQualityConfig(
                min_chars=10,
                min_words=3,
                min_alpha_ratio=0.5,
                strip_urls_and_bbcode=True,
                normalize_whitespace=True,
            )
        )
        raw = "[h1]Great RPG[/h1]\n\nCheck https://example.com/guide   for   builds!"
        decision = flt.evaluate(raw, playtime=12.0)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.text, "Great RPG Check for builds!")
        self.assertGreater(decision.quality_score, 0.0)

    def test_stats_tracks_accepted_and_rejected(self) -> None:
        flt = ReviewQualityFilter(ReviewQualityConfig.standard())
        stats = ReviewQualityStats()
        stats.record(flt.evaluate("   "))
        stats.record(flt.evaluate("gg", playtime=2.0))
        stats.record(flt.evaluate("Solid tactical RPG with deep progression.", playtime=10.0))

        summary = stats.to_dict()
        self.assertEqual(summary["evaluated"], 3)
        self.assertEqual(summary["accepted"], 1)
        self.assertEqual(summary["rejected_total"], 2)
        self.assertEqual(summary["rejected_by_reason"], {"blank": 1, "too_short": 1})


class TestDataIntegration(unittest.TestCase):
    def _write_raw_dataset(self, root: Path) -> tuple[Path, Path]:
        raw_reviews = root / "Games_Reviews"
        raw_reviews.mkdir()
        games_json = root / "games.json"
        games_json.write_text(
            json.dumps(
                {
                    "10": {"name": "Action Quest", "genres": ["Action"]},
                    "20": {"name": "Strategy World", "genres": ["Strategy"]},
                    "30": {"name": "Indie Gem", "genres": ["Indie"]},
                    "40": {"name": "Coop Arena", "genres": ["Action"]},
                }
            ),
            encoding="utf-8",
        )

        # Tạo dữ liệu đủ lớn để split train/val/test (>= 3 tương tác mỗi user)
        rows_by_game = {
            "10": [
                ("u1", "Recommended", "0.1", "0", "2022-01-01", "Great game with deep mechanics!"),
                ("u2", "Recommended", "15.0", "4", "2022-01-02", "Amazing combat loop and smooth controls."),
                ("u3", "Not Recommended", "12.0", "1", "2022-01-03", "gg"),
            ],
            "20": [
                ("u1", "Recommended", "25.0", "5", "2022-02-01", "[b]Best strategy[/b] campaign in years!"),
                ("u2", "Recommended", "30.0", "2", "2022-02-02", "10/10 !!! $$$ ###"),
                ("u3", "Recommended", "18.0", "3", "2022-02-03", "Challenging AI and rewarding economy system."),
            ],
            "30": [
                ("u1", "Recommended", "10.0", "2", "2022-03-01", "Beautiful soundtrack and tight platforming."),
                ("u2", "Not Recommended", "8.0", "0", "2022-03-02", "Controls feel sluggish on keyboard."),
                ("u3", "Recommended", "14.0", "1", "2022-03-03", "Short but memorable indie adventure."),
            ],
            "40": [
                ("u1", "Recommended", "20.0", "6", "2022-04-01", "Co-op missions are super fun with friends."),
                ("u2", "Recommended", "12.0", "2", "2022-04-02", "Balanced classes and fast matchmaking."),
                ("u3", "Recommended", "16.0", "3", "2022-04-03", "Consistent updates and friendly community."),
            ],
        }
        for game_id, rows in rows_by_game.items():
            with open(raw_reviews / f"{game_id}_3.csv", "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["user", "recommend", "playtime", "helpfulness", "post_date", "review"])
                writer.writerows(rows)
        return games_json, raw_reviews

    def test_ingest_applies_review_filter_and_keeps_interactions(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_json, raw_reviews = self._write_raw_dataset(root)
            out_dir = root / "processed"
            build_parquet_from_raw(
                out_dir,
                games_json=games_json,
                reviews_dir=raw_reviews,
                min_reviews_per_game=0,
                review_filter=ReviewQualityConfig.standard(),
                verbose=False,
            )

            interactions = pd.read_parquet(out_dir / "interactions.parquet")
            self.assertEqual(len(interactions), 12)  # tương tác vẫn được giữ đầy đủ

            with open(out_dir / "reviews.csv", encoding="utf-8", newline="") as handle:
                review_rows = list(csv.DictReader(handle))
            review_map = {(r["user_id"], r["game_id"]): r["review"] for r in review_rows}

            self.assertNotIn(("u1", "10"), review_map)  # bị loại vì playtime=0.1 < 0.5
            self.assertNotIn(("u3", "10"), review_map)  # bị loại vì quá ngắn ("gg")
            self.assertNotIn(("u2", "20"), review_map)  # bị loại vì low_alpha_ratio
            self.assertEqual(review_map[("u1", "20")], "Best strategy campaign in years!")

            report = json.loads((out_dir / "ingest_report.json").read_text(encoding="utf-8"))
            self.assertIn("review_quality", report)
            self.assertEqual(report["review_quality"]["rejected_total"], 3)

    def test_loader_and_pipeline_filter_and_dedup_strategies(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            games_path = root / "games.parquet"
            inter_path = root / "interactions.parquet"
            reviews_path = root / "reviews.csv"

            pd.DataFrame(
                {
                    "game_id": ["1", "2", "3", "4"],
                    "name": ["G1", "G2", "G3", "G4"],
                    "price": [10.0, 20.0, 0.0, 15.0],
                    "genres": ['["Action"]', '["RPG"]', '["Indie"]', '["Strategy"]'],
                    "positive": [10, 10, 10, 10],
                    "negative": [1, 1, 1, 1],
                    "tags": ["[]", "[]", "[]", "[]"],
                    "developer": ["Dev", "Dev", "Dev", "Dev"],
                }
            ).to_parquet(games_path, index=False)

            # u1-1 có 2 bản ghi trùng: bản ghi đầu cũ hơn & playtime thấp; bản ghi sau mới hơn & playtime cao
            pd.DataFrame(
                {
                    "user_id": ["u1", "u1", "u1", "u1", "u1", "u2", "u2", "u2", "u2", "u3", "u3", "u3", "u3"],
                    "game_id": ["1", "1", "2", "3", "4", "1", "2", "3", "4", "1", "2", "3", "4"],
                    "recommended": [False, True, True, True, True, True, True, True, True, True, True, True, True],
                    "playtime": [0.1, 20.0, 15.0, 12.0, 11.0, 10.0, 10.0, 0.2, 10.0, 10.0, 10.0, 10.0, 10.0],
                    "helpfulness": [0.0, 5.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    "timestamp": [1000, 5000, 2000, 3000, 4000, 1000, 2000, 3000, 4000, 1000, 2000, 3000, 4000],
                }
            ).to_parquet(inter_path, index=False)

            with open(reviews_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["user_id", "game_id", "review"])
                # u1-1 có dòng đầu rác, dòng sau chất lượng cao -> loader phải bỏ dòng rác và lấy dòng sau
                writer.writerow(["u1", "1", "gg"])
                writer.writerow(["u1", "1", "Deep tactical combat with great replay value."])
                writer.writerow(["u1", "2", "Rich RPG storyline and memorable characters."])
                writer.writerow(["u1", "3", "Tight controls and creative boss fights."])
                writer.writerow(["u1", "4", "Solid multiplayer progression and maps."])
                writer.writerow(["u2", "1", "Fun action gameplay with friends."])
                writer.writerow(["u2", "2", "Great character progression and lore."])
                writer.writerow(["u2", "3", "Beautiful pixel art and music."])  # bị loại bởi min_playtime=0.5 khi vào pipeline
                writer.writerow(["u2", "4", "Smart strategy mechanics and balance."])
                writer.writerow(["u3", "1", "Fast paced combat and responsive controls."])
                writer.writerow(["u3", "2", "Engaging world building and side quests."])
                writer.writerow(["u3", "3", "Clever level design with great atmosphere."])
                writer.writerow(["u3", "4", "Rewarding tactical depth and AI."])

            loader = ParquetDataLoader()
            loaded_texts, load_stats = loader.load_review_texts(
                str(reviews_path),
                review_filter=ReviewQualityConfig.standard(),
            )
            self.assertEqual(load_stats["rows_filtered_quality"], 1)
            self.assertEqual(
                loaded_texts[("u1", "1")],
                "Deep tactical combat with great replay value.",
            )

            pipeline = DataPipeline(
                review_filter=ReviewQualityConfig.standard(),
                dedup_strategy="best_review",
            )
            splits = pipeline.prepare(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
            )
            self.assertEqual(splits.report["rows"]["dedup_strategy"], "best_review")
            quality_report = splits.report["text"]["quality_filter_stats"]
            self.assertIsNotNone(quality_report)
            self.assertEqual(quality_report["rejected_by_reason"].get("low_playtime"), 1)
            self.assertGreater(splits.train.num_reviews, 0)

            # dedup_strategy="latest" phải chọn bản ghi timestamp=5000 (rating=1.0) thay vì timestamp=1000 (rating=0.0)
            latest_splits = DataPipeline(dedup_strategy="latest").prepare(
                str(games_path),
                str(inter_path),
                reviews_path=str(reviews_path),
            )
            u1_idx = latest_splits.train.user_mapper.to_idx("u1")
            g1_idx = latest_splits.train.item_mapper.to_idx("1")
            u1_g1 = [
                inter.rating
                for ds in (latest_splits.train, latest_splits.validation, latest_splits.test)
                for inter in ds.interactions
                if inter.user_id == u1_idx and inter.item_id == g1_idx
            ]
            self.assertEqual(u1_g1, [1.0])

            # Kiểm tra tích hợp trơn tru với build_item_features của tầng Model
            features, feat_report = build_item_features(
                splits.train,
                lambda batch: np.ones((len(batch), 4), dtype=np.float32),
                encoder_name="dummy-encoder",
                encoder_revision="rev1",
            )
            self.assertEqual(features.values.shape, (splits.train.num_items, 4))
            self.assertGreater(feat_report["reviews_used"], 0)


if __name__ == "__main__":
    unittest.main()
