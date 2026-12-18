"""Review-selection leakage, reproducibility and feature-channel regression tests."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.models.review_selection import ReviewCandidate, clean_review, select_reviews
from src.models._array.data import PreparedData, file_sha256
from src.models._array.text_features import build_text_features, load_text_features
from src.models._array.cli import parser
from src.models.text_features import build_item_features
from src.contracts.dto import Interaction, ReviewRecord
from src.contracts.exceptions import DataValidationError
from types import SimpleNamespace


class FixtureEncoder:
    dimension = 2
    info = {"model": "fixture", "resolved_revision": "fixed"}
    def __init__(self):
        self.calls = []
    def encode(self, texts):
        self.calls.extend(texts)
        return np.asarray([[0., 1.] if "bad" in text else [1., 0.] for text in texts])


class ReviewSelectionTests(unittest.TestCase):
    def test_balanced_hash_selection_is_order_independent_and_deduplicated(self):
        rows = [ReviewCandidate(0, f"review {i}", i % 2, "en" if i < 10 else "vi") for i in range(20)]
        rows += [ReviewCandidate(0, " REVIEW 0 ", 0, "en")]
        forward, stats = select_reviews(rows, max_reviews_per_item=4)
        backward, reversed_stats = select_reviews(reversed(rows), max_reviews_per_item=4)
        self.assertEqual(forward, backward)
        self.assertEqual(stats, reversed_stats)
        self.assertEqual(len(forward), 4)
        self.assertEqual({(r.language, r.label) for r in forward}, {("en", 0), ("en", 1), ("vi", 0), ("vi", 1)})
        self.assertEqual(stats["duplicate_reviews_removed"], 1)

    def test_caps_are_per_game_and_missing_languages_are_explicit(self):
        rows = [ReviewCandidate(i % 2, f"document {i}", i % 2) for i in range(30)]
        selected, report = select_reviews(rows, max_reviews_per_item=3)
        self.assertEqual([sum(r.item == item for r in selected) for item in (0, 1)], [3, 3])
        self.assertEqual(report["selected_languages"], {"unknown": 6})
        self.assertEqual(report["reviews_skipped_by_cap"], 24)

    def test_cleaning_drops_only_empty_url_or_known_placeholder_and_keeps_short_reviews(self):
        self.assertEqual(clean_review(" Good\n co-op "), "Good co-op")
        self.assertEqual(clean_review("bad"), "bad")
        for value in ("", "  ", "https://example.org/x", "[deleted]", "No review text"):
            self.assertEqual(clean_review(value), "")
        self.assertEqual(clean_review("Visit https://example.org for my full review"), "Visit https://example.org for my full review")

    def test_first_uncleaned_preserves_legacy_duplicates_and_input_order(self):
        rows = [ReviewCandidate(0, text, 1) for text in ("first", "first", "third", "fourth", "fifth")]
        selected, report = select_reviews(rows, max_reviews_per_item=4, selection="first", clean_reviews=False)
        self.assertEqual([r.text for r in selected], ["first", "first", "third", "fourth"])
        self.assertEqual(report["duplicate_reviews_removed"], 0)

    def test_invalid_selection_options_fail_before_stream_consumption(self):
        for kwargs in ({"max_reviews_per_item": 0}, {"max_reviews_per_item": True}, {"selection": "random"}, {"selection_seed": True}, {"clean_reviews": "true"}):
            with self.assertRaises(ValueError):
                select_reviews(iter(()), **kwargs)

    def prepared(self, folder, extra_rows=()):
        folder.mkdir()
        rows = [
            {"user_idx": 0, "item_idx": 0, "text": "good", "language": "en", "recommended": True},
            {"user_idx": 1, "item_idx": 0, "text": "GOOD", "language": "en", "recommended": True},
            {"user_idx": 2, "item_idx": 0, "text": "bad", "language": "vi", "recommended": False},
            {"user_idx": 0, "item_idx": 1, "text": "bad controls", "recommended": False},
        ] + list(extra_rows)
        text = folder / "train_reviews.jsonl"
        text.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        train = np.array([[0, 0], [1, 0], [1, 1], [3, 2]], dtype=np.int64)
        seen = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2]], dtype=np.int64)
        data = PreparedData(["u0", "u1", "u2", "u3"], ["g0", "g1", "g2"],
            {"train": train, "train_seen": seen, "validation": np.array([[2, 1]]),
             "validation_seen": np.vstack((seen, [[2, 1]])), "test": np.empty((0, 2), dtype=np.int64)},
            {}, {"text": {"sha256": file_sha256(text)}})
        data.save(folder)
        return data

    def test_separate_label_channels_cache_round_trip_and_real_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepared(root / "prepared")
            encoder = FixtureEncoder()
            report = build_text_features(root / "prepared", root / "features", encoder=encoder,
                max_reviews_per_item=16, selection="balanced", clean_reviews=True, aggregation="sentiment-concat")
            X, loaded = load_text_features(root / "prepared", root / "features")
            self.assertEqual(report, loaded)
            self.assertEqual(report["reviews_encoded"], 3)
            self.assertEqual((report["encoder_dimension"], report["dimension"]), (2, 4))
            np.testing.assert_allclose(X[0], np.array([1, 0, 0, 1]) / 2**.5, atol=1e-6)
            np.testing.assert_allclose(X[1], [0, 0, 0, 1])
            np.testing.assert_allclose(X[2], [0, 0, 0, 0])
            with np.load(root / "features/features.npz") as cache:
                np.testing.assert_allclose(cache["positive_features"][0], [1, 0])
                np.testing.assert_allclose(cache["negative_features"][0], [0, 1])

    def test_default_keeps_old_first_four_encoding_and_mean_dimension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepared(root / "prepared")
            report = build_text_features(root / "prepared", root / "features", encoder=FixtureEncoder())
            X, _ = load_text_features(root / "prepared", root / "features")
            self.assertEqual(report["reviews_encoded"], 4)
            self.assertEqual(X.shape, (3, 2))
            np.testing.assert_allclose(X[0], np.array([2, 1]) / 5**.5, atol=1e-6)

    def test_holdout_row_after_cap_is_rejected_before_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepared(root / "prepared", [{"user_idx": 2, "item_idx": 1, "text": "held out"}])
            encoder = FixtureEncoder()
            with self.assertRaisesRegex(ValueError, "outside training"):
                build_text_features(root / "prepared", root / "features", encoder=encoder, max_reviews_per_item=1)
            self.assertEqual(encoder.calls, [])
            self.assertFalse((root / "features").exists())

    def test_source_explicit_label_must_match_prepared_training_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepared(root / "prepared", [{"user_idx": 2, "item_idx": 0, "text": "label conflict", "recommended": True}])
            with self.assertRaisesRegex(ValueError, "label does not match"):
                build_text_features(root / "prepared", root / "features", encoder=FixtureEncoder())

    def public_dataset(self):
        return SimpleNamespace(split_name="train", num_users=2, num_items=2, num_interactions=3,
            interactions=(Interaction(0, 0, 1), Interaction(1, 0, 0), Interaction(0, 1, 1)),
            user_mapper=SimpleNamespace(size=2), item_mapper=SimpleNamespace(size=2, to_raw=lambda i: f"g{i}"),
            mapping_fingerprint="mapping", fingerprint="train", review_fingerprint="reviews",
            iter_reviews=lambda: iter((ReviewRecord(0, 0, 1, 0, "good"), ReviewRecord(1, 0, 0, 0, "bad"),
                                       ReviewRecord(0, 1, 1, 0, "good sequel"))))

    def test_public_builder_supports_balancing_and_separate_channels(self):
        encoder = FixtureEncoder()
        features, report = build_item_features(self.public_dataset(), encoder.encode,
            encoder_name="fixture", encoder_revision="fixed", max_reviews_per_item=2,
            selection="balanced", clean_reviews=True, aggregation="sentiment-concat",
            language_lookup=lambda r: "vi" if r.rating == 0 else "en")
        self.assertEqual(features.values.shape, (2, 4))
        np.testing.assert_allclose(features.values[0], np.array([1, 0, 0, 1]) / 2**.5)
        self.assertEqual(report["selection_info"]["selected_languages"], {"en": 2, "vi": 1})

    def test_public_builder_checks_rows_skipped_by_cap_before_encoding(self):
        data = self.public_dataset()
        rows = tuple(data.iter_reviews()) + (ReviewRecord(1, 1, 1, 0, "held out"),)
        data.iter_reviews = lambda: iter(rows)
        encoder = FixtureEncoder()
        with self.assertRaises(DataValidationError):
            build_item_features(data, encoder.encode, encoder_name="fixture", encoder_revision="fixed",
                                max_reviews_per_item=1, selection="balanced", clean_reviews=True)
        self.assertEqual(encoder.calls, [])

    def test_cli_passes_new_selection_options(self):
        args = parser().parse_args(["build-text-features", "--data", "prepared", "--out", "features",
            "--max-reviews-per-item", "16", "--selection", "balanced", "--selection-seed", "7",
            "--aggregation", "sentiment-concat", "--clean-reviews"])
        self.assertEqual((args.max_reviews_per_item, args.selection, args.selection_seed, args.aggregation, args.clean_reviews),
                         (16, "balanced", 7, "sentiment-concat", True))


if __name__ == "__main__":
    unittest.main()
