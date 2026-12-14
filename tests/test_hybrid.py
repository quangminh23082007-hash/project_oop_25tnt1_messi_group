"""Hybrid correctness and portable sidecar tests; no GPU/model download."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.contracts.dto import GameItem
from src.contracts.exceptions import (
    ConfigurationError, DataValidationError, InvalidParameterError,
    UnknownItemError, UnknownUserError,
)
from src.models._array.data import file_sha256
from src.models.hybrid import (
    HybridRecommender, load_content_bundle, rank_percentiles, save_content_bundle,
)
from src.models.pretrained import PretrainedRecommender


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hybrid_test_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        self.seen = np.array([[0, 0], [0, 1], [1, 2], [2, 5]], dtype=np.int64)
        np.savez_compressed(
            self.base / "weights.npz",
            P=np.array([[1., 0.], [0., 1.], [1., 1.]]),
            R=np.array([[9., 0.], [8., 1.], [7., 2.], [6., 3.], [5., 4.], [4., 5.]]),
            popularity=np.array([6., 5., 4., 3., 2., 1.]), train_seen=self.seen)
        self.ids = tuple(f"g{i}" for i in range(6))
        self.info = dict(
            format_version=3, representation="compact", model_type="BPRMatrixFactorization",
            config={"factors": 2}, user_ids=["known", "second", "no-positive"],
            item_ids=self.ids, catalog={i: {"title": i} for i in self.ids},
            data_fingerprint="same-data", best_epoch=2, history=[],
            weights_sha256=file_sha256(self.base / "weights.npz"))
        (self.base / "model_info.json").write_text(json.dumps(self.info), encoding="utf-8")
        self.features = np.array([[1., 0.], [0., 1.], [0., 1.],
                                  [1., 0.], [0., 1.], [0., 0.]])
        self.content = self.root / "content"
        self.save()

    def save(self, **overrides):
        folder = overrides.pop("folder", self.content)
        kwargs = dict(features=self.features, item_ids=self.ids,
                      data_fingerprint="same-data", positive_pairs=np.array([[0, 0], [1, 2]]),
                      n_users=3, metadata={"source": "TRAIN-only test fixture"})
        kwargs.update(overrides)
        return save_content_bundle(folder, **kwargs)

    def load(self, **kwargs):
        return HybridRecommender.load(self.base, self.content, **kwargs)

    def test_positive_history_profile_does_not_include_dislikes(self):
        model = self.load(content_weight=1)
        rows = model.recommend_games("known", top_k=10)
        self.assertEqual(rows[0].game_id, "g3")
        self.assertNotIn("g0", [r.game_id for r in rows])
        self.assertNotIn("g1", [r.game_id for r in rows])
        self.assertEqual(rows[0].model_name, "Hybrid")
        self.assertFalse(rows[0].is_fallback)
        self.assertEqual([r.game_id for r in model.recommend_games(
            "known", top_k=10, extra_seen=["g3"])], ["g2", "g4", "g5"])

    def test_weight_zero_returns_exact_bpr_scores_and_ranking(self):
        base = PretrainedRecommender.load(self.base)
        hybrid = self.load(content_weight=0)
        np.testing.assert_array_equal(hybrid.score_all_for_user(0), base._model.score_all(0))
        self.assertEqual(hybrid.recommend_games("known"), base.recommend_games("known"))

    def test_user_without_positive_content_retains_bpr(self):
        base = PretrainedRecommender.load(self.base)
        hybrid = self.load(content_weight=1)
        self.assertEqual(hybrid.recommend_games("no-positive"),
                         base.recommend_games("no-positive"))

    def test_unknown_favourites_and_automatic_popularity(self):
        model = self.load()
        popular = model.recommend_games("app:new", top_k=2)
        self.assertEqual([r.game_id for r in popular], ["g0", "g1"])
        self.assertTrue(all(r.is_fallback and r.model_name == "Popularity" for r in popular))
        content = model.recommend_games("app:new", favorite_game_ids=["g0"], top_k=2)
        self.assertEqual(content[0].game_id, "g3")
        self.assertTrue(content[0].is_fallback)
        self.assertEqual(content[0].model_name, "Content")
        self.assertEqual(model.recommend_games("app:new", top_k=2), popular)
        strict = self.load(allow_cold_start_fallback=False)
        with self.assertRaises(UnknownUserError):
            strict.recommend_games("app:new")
        self.assertEqual(strict.recommend_games(
            "app:new", favorite_game_ids=["g0"])[0].game_id, "g3")
        with self.assertRaises(UnknownUserError):
            strict.recommend_games("app:new", favorite_game_ids=["g5"])

    def test_favourite_validation_and_known_request_isolation(self):
        model = self.load(content_weight=1)
        original = model.recommend_games("known")
        changed = model.recommend_games("known", favorite_game_ids=["g2", "g4"])
        self.assertNotIn("g2", [r.game_id for r in changed])
        self.assertNotIn("g4", [r.game_id for r in changed])
        self.assertEqual(model.recommend_games("known"), original)
        with self.assertRaises(UnknownItemError):
            model.recommend_games("app:new", favorite_game_ids=["missing"])
        for favorites in ("g0", None, [1]):
            with self.subTest(favorites=favorites), self.assertRaises(InvalidParameterError):
                model.recommend_games("app:new", favorite_game_ids=favorites)

    def test_filters_keep_rank_and_score_metadata(self):
        def catalog(gid):
            return GameItem(gid, gid, ("Action",), price=5. if gid == "g3" else 100.)
        model = self.load(content_weight=1, catalog_lookup=catalog)
        rows = model.recommend_games("known", genre_filter="action", max_price=10)
        self.assertEqual([r.game_id for r in rows], ["g3"])
        self.assertEqual(rows[0].rank, 1)

    def test_integrity_and_alignment_fail_at_load(self):
        info_path = self.content / "content_info.json"
        original = json.loads(info_path.read_text())
        for update in ({"data_fingerprint": "different"}, {"n_users": 4},
                       {"item_ids": list(reversed(self.ids))}, {"dimension": 9}):
            info_path.write_text(json.dumps(dict(original, **update)), encoding="utf-8")
            with self.subTest(update=update), self.assertRaises(DataValidationError):
                self.load()
        info_path.write_text(json.dumps(original), encoding="utf-8")
        with (self.content / "content.npz").open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(DataValidationError, "checksum"):
            self.load()

    def test_holdout_profile_pairs_are_rejected(self):
        other = self.root / "heldout"
        save_content_bundle(other, features=self.features, item_ids=self.ids,
                            data_fingerprint="same-data", positive_pairs=np.array([[0, 3]]),
                            n_users=3)
        with self.assertRaisesRegex(DataValidationError, "TRAIN"):
            HybridRecommender.load(self.base, other)

    def test_sidecar_normalization_no_overwrite_and_bad_inputs(self):
        loaded = load_content_bundle(self.content)
        np.testing.assert_array_equal(loaded.features, self.features)
        self.assertFalse(loaded.features.flags.writeable)
        with self.assertRaises(DataValidationError):
            self.save()
        for bad in (np.array([[0., np.nan]]), np.array(["bad"]), np.zeros((6, 0))):
            with self.subTest(shape=bad.shape), self.assertRaises(DataValidationError):
                save_content_bundle(self.root / "bad", features=bad, item_ids=self.ids,
                                    data_fingerprint="same-data", positive_pairs=[],
                                    n_users=3)
        for bad_pairs in (np.array([[0., 0.]]), np.array([[0, 6]]),
                          np.array([[3, 0]]), np.array([[0, 0], [0, 0]])):
            with self.subTest(pairs=bad_pairs), self.assertRaises(DataValidationError):
                save_content_bundle(self.root / "bad", features=self.features, item_ids=self.ids,
                                    data_fingerprint="same-data", positive_pairs=bad_pairs,
                                    n_users=3)

    def test_ties_exclusions_and_weight_grid_use_one_base_score(self):
        values = rank_percentiles(np.array([99., 0., 0., 2.]), np.array([1, 2, 3]))
        np.testing.assert_array_equal(values, [0., .25, .25, 1.])
        np.testing.assert_array_equal(rank_percentiles([2., 2.], [0, 1]), [0., 0.])
        model = self.load()
        with patch.object(model._model, "score_all", wraps=model._model.score_all) as scoring:
            grid = model.score_weight_grid_for_user(0, [0., .25, 1.], excluded={0, 1})
        self.assertEqual(scoring.call_count, 1)
        np.testing.assert_array_equal(grid[0], model._model.score_all(0))
        np.testing.assert_array_equal(grid[1], model.score_all_for_user(0, {0, 1}))
        self.assertEqual(int(np.argmax(grid[2])), 3)
        self.assertEqual(model.content_weight, .25)

    def test_profile_matches_float32_matrix_without_full_matrix_promotion(self):
        model = self.load(content_weight=1)
        profile = model._profile(0)
        self.assertEqual(profile.dtype, np.dtype(np.float32))
        self.assertEqual(model._content.features.dtype, np.dtype(np.float32))
        self.assertEqual((model._content.features @ profile).dtype, np.dtype(np.float32))
        self.assertEqual(model.score_all_for_user(0, excluded={0, 1}).dtype,
                         np.dtype(np.float64))
        self.assertEqual(model.recommend_games("known", top_k=1)[0].game_id, "g3")

    def test_no_content_signal_preserves_base_and_source_weights(self):
        other = self.root / "constant"
        self.save(folder=other, features=np.tile([1., 0.], (6, 1)))
        model = HybridRecommender.load(self.base, other, content_weight=1)
        baseline = PretrainedRecommender.load(self.base)
        weights_before = file_sha256(self.base / "weights.npz")
        metadata_before = (self.base / "model_info.json").read_bytes()
        self.assertEqual(model.recommend_games("known"), baseline.recommend_games("known"))
        model.recommend_games("app:new", favorite_game_ids=["g0"])
        self.assertEqual(file_sha256(self.base / "weights.npz"), weights_before)
        self.assertEqual((self.base / "model_info.json").read_bytes(), metadata_before)

    def test_invalid_weight_and_index(self):
        for weight in (-1, 2, True, float("nan")):
            with self.subTest(weight=weight), self.assertRaises(ConfigurationError):
                self.load(content_weight=weight)
        model = self.load()
        for user in (-1, 3, True):
            with self.subTest(user=user), self.assertRaises(InvalidParameterError):
                model.score_all_for_user(user)
        with self.assertRaises(InvalidParameterError):
            model.score_all_for_user(0, excluded={6})
        with self.assertRaises(ConfigurationError):
            model.score_all_for_user(0, content_weight=-1)


if __name__ == "__main__":
    unittest.main()
