import unittest
from dataclasses import asdict
import json
from unittest.mock import patch

import numpy as np

from src.contracts.exceptions import (
    InvalidParameterError, ModelNotFittedError,
)
from src.models import BPRMatrixFactorization, PopularityRecommender
from src.service.recommendation_service import RecommendationService
from tests.service.helpers import (
    NegativeScoreModel,
    StubDataset,
    StubModel,
    StubPopularityRecommender,
)


class FailingModel(StubModel):
    def score_items(self, user_id, item_ids):
        raise RuntimeError("score backend unavailable")


class IgnoringPolicyModel(StubModel):
    def recommend(self, *args, **kwargs):
        raise AssertionError("Comparison must enforce the shared candidate policy")


class TestModelComparison(unittest.TestCase):
    def setUp(self):
        self.data = StubDataset()
        self.bpr = StubModel("BPR").fit(self.data)
        self.popularity = StubPopularityRecommender().fit(self.data)
        self.lightgcn = NegativeScoreModel("LightGCN").fit(self.data)
        self.service = RecommendationService(
            self.bpr,
            train_dataset=self.data,
            model_registry={"BPR": self.bpr, "Popularity": self.popularity, "LightGCN": self.lightgcn},
        )

    def test_one_and_multiple_models_use_same_seen_policy_and_leave_primary_unchanged(self):
        one = self.service.compare_recommendations("u0", ["BPR"], top_k=2)
        self.assertEqual(list(one.results), ["BPR"])
        self.assertEqual(one.results["BPR"].status, "success")
        self.assertEqual(
            [row.game_id for row in one.results["BPR"].recommendations],
            [row.game_id for row in self.service.recommend_games("u0", top_k=2)],
        )

        result = self.service.compare_recommendations(
            "u0", ["BPR", "Popularity", "LightGCN"], top_k=2
        )
        self.assertEqual(list(result.results), ["BPR", "Popularity", "LightGCN"])
        self.assertTrue(all(entry.status == "success" for entry in result.results.values()))
        for name, entry in result.results.items():
            self.assertEqual(len(entry.recommendations), 2)
            self.assertTrue(all(row.game_id not in {"g0", "g1"} for row in entry.recommendations))
            self.assertTrue(all(row.model_name == name for row in entry.recommendations))
        self.assertEqual(result.results["BPR"].recommendations[0].game_id, "g2")
        self.assertEqual(result.results["LightGCN"].recommendations[0].game_id, "g4")
        self.assertIs(self.service.model, self.bpr)

    def test_filter_with_fewer_candidates_returns_success_and_short_list(self):
        result = self.service.compare_recommendations(
            "u0", ["BPR", "LightGCN"], top_k=5,
            genre_filter="Strategy", max_price=40.0,
        )
        for entry in result.results.values():
            self.assertEqual(entry.status, "success")
            self.assertEqual([row.game_id for row in entry.recommendations], ["g3"])

    def test_comparison_uses_shared_candidate_policy_even_if_model_overrides_recommend(self):
        model = IgnoringPolicyModel("Custom").fit(self.data)
        self.service.register_model("Custom", model)
        result = self.service.compare_recommendations("u0", ["Custom"], top_k=2)
        self.assertEqual(result.results["Custom"].status, "success")
        self.assertTrue(all(row.game_id not in {"g0", "g1"} for row in result.results["Custom"].recommendations))

    def test_failure_and_mismatched_models_do_not_lose_other_results(self):
        self.service.register_model("Broken", FailingModel("Broken").fit(self.data))
        mismatched_data = StubDataset(mapping_fingerprint="another-mapping")
        self.service.register_model("WrongMapping", StubModel("WrongMapping").fit(mismatched_data))
        changed_train = StubDataset(fingerprint="another-train")
        self.service.register_model("WrongTrain", StubModel("WrongTrain").fit(changed_train))
        self.service.register_model("Unfitted", StubModel("Unfitted"))
        with self.assertLogs("src.service.model_comparison", level="ERROR"):
            result = self.service.compare_recommendations(
                "u0", ["Broken", "WrongMapping", "WrongTrain", "Unfitted", "BPR"]
            )
        self.assertEqual(result.results["BPR"].status, "success")
        self.assertEqual(result.results["Broken"].error_code, "ModelExecutionError")
        self.assertEqual(result.results["Unfitted"].error_code, "ModelNotFittedError")
        for name in ("WrongMapping", "WrongTrain"):
            self.assertEqual(result.results[name].error_code, "DataValidationError")

    def test_shared_invalid_inputs_fail_entire_request(self):
        bad_requests = [
            {"raw_user_id": ""},
            {"top_k": 0},
            {"model_names": []},
            {"model_names": ["Absent", "BPR"]},
            {"model_names": ["BPR", "BPR"]},
            {"model_names": "BPR"},
            {"model_names": ["BPR", " "]},
            {"model_names": [1]},
            {"exclude_played": "yes"},
            {"genre_filter": []},
            {"max_price": -1},
        ]
        for bad in bad_requests:
            with self.subTest(bad=bad), self.assertRaises(InvalidParameterError):
                self.service.compare_recommendations(**{
                    "raw_user_id": "u0", "model_names": ["BPR"], **bad,
                })

    def test_cold_start_is_a_slot_error_when_disabled(self):
        for user, code in (("absent-user", "UnknownUserError"), ("u2", "ColdStartError")):
            result = self.service.recommend_models(user, model_keys=["BPR"])
            self.assertEqual(result.outcomes[0].error.code, code)
            self.assertEqual(result.outcomes[0].error.phase, "recommend")

    def test_comparison_preserves_actual_fallback_identity(self):
        fallback = StubPopularityRecommender().fit(self.data)
        service = RecommendationService(
            self.bpr, train_dataset=self.data,
            model_registry={"BPR": self.bpr, "LightGCN": self.lightgcn},
            fallback_model=fallback, allow_cold_start_fallback=True,
        )
        for user in ("u2", "new-user"):
            result = service.recommend_models(user, top_k=2)
            for entry in result.outcomes:
                self.assertEqual(entry.status, "ok")
                self.assertTrue(entry.fallback_used)
                self.assertEqual(len(entry.recommendations), 2)
                self.assertTrue(all(row.is_fallback and row.model_name == "Popularity"
                                    for row in entry.recommendations))
        self.assertTrue(service.recommend_games("u2", top_k=1)[0].is_fallback)

    def test_real_bpr_and_popularity_adapters_share_dataset(self):
        bpr = BPRMatrixFactorization(factors=4, epochs=2, seed=1).fit(self.data)
        popularity = PopularityRecommender().fit(self.data)
        service = RecommendationService(
            bpr, train_dataset=self.data, model_registry={"BPR": bpr, "Popularity": popularity}
        )
        result = service.compare_recommendations("u0", ["BPR", "Popularity"], top_k=2)
        self.assertTrue(all(entry.status == "success" for entry in result.results.values()))
        self.assertTrue(all(len(entry.recommendations) == 2 for entry in result.results.values()))

    def test_swap_does_not_relabel_registered_algorithms(self):
        replacement = StubModel("NewBPR").fit(self.data)
        self.service.swap_model(replacement, retrain_immediately=False)
        result = self.service.compare_recommendations("u0", ["BPR"])
        self.assertEqual(result.results["BPR"].actual_model_name, "BPR")
        self.assertIs(self.service.model, replacement)
        self.assertNotIn("NewBPR", self.service.available_models)

    def test_register_replacement_requires_explicit_flag_and_does_not_train(self):
        replacement = StubModel("Replacement")
        with self.assertRaises(InvalidParameterError):
            self.service.register_model("BPR", replacement)
        self.service.register_model("BPR", replacement, replace=True)
        self.assertFalse(replacement.is_fitted)
        result = self.service.compare_recommendations("u0", ["BPR", "Popularity"])
        self.assertEqual(result.results["BPR"].error_code, "ModelNotFittedError")
        self.assertEqual(result.results["Popularity"].status, "success")
        replacement.fit(self.data)
        result = self.service.compare_recommendations("u0", ["BPR"])
        self.assertEqual(result.results["BPR"].actual_model_name, "Replacement")
        self.assertEqual(result.results["BPR"].recommendations[0].model_name, "BPR")
        self.assertIs(self.service.model, self.bpr)

    def test_failed_primary_does_not_block_other_registered_models(self):
        self.bpr._is_fitted = False
        result = self.service.compare_recommendations("u0", ["BPR", "Popularity"])
        self.assertEqual(result.results["BPR"].error_code, "ModelNotFittedError")
        self.assertEqual(result.results["Popularity"].status, "success")

    def test_comparison_reuses_dataset_and_normalizes_iterable_filter_once(self):
        with patch("src.service.recommendation_service.validate_dataset") as validate:
            result = self.service.compare_recommendations(
                "u0", ["BPR", "LightGCN"], genre_filter=iter(["Strategy"])
            )
        validate.assert_not_called()
        for entry in result.results.values():
            self.assertEqual([row.game_id for row in entry.recommendations], ["g3"])

    def test_same_candidate_order_for_all_models_including_negative_history(self):
        candidates = []
        def tied_scores(user_id, item_ids):
            candidates.append((user_id, tuple(item_ids)))
            return np.zeros(len(item_ids))
        with patch.object(self.bpr, "score_items", side_effect=tied_scores), \
                patch.object(self.popularity, "score_items", side_effect=tied_scores):
            result = self.service.compare_recommendations("u0", ["BPR", "Popularity"], top_k=2)
        self.assertEqual(candidates, [(0, (2, 3, 4)), (0, (2, 3, 4))])
        for entry in result.results.values():
            self.assertEqual([row.game_id for row in entry.recommendations], ["g2", "g3"])

    def test_empty_results_serialize_without_fallback(self):
        result = self.service.compare_recommendations("u0", ["BPR", "Popularity"], max_price=0)
        for entry in result.results.values():
            self.assertEqual(entry.status, "success")
            self.assertEqual(entry.recommendations, ())
            self.assertFalse(entry.is_fallback)
            self.assertEqual(entry.actual_model_name, entry.model_name)
        self.assertEqual(json.loads(json.dumps(asdict(result)))["user_id"], "u0")

    def test_no_dataset_raises_without_implicitly_training(self):
        service = RecommendationService(StubModel("BPR"))
        self.assertEqual(service.available_models, ())
        with self.assertRaises(ModelNotFittedError):
            service.compare_recommendations("u0", ["BPR"])

    def test_allow_seen_and_empty_filter_match_single_model_api(self):
        for kwargs in ({"exclude_played": False}, {"genre_filter": "No such genre"}):
            result = self.service.compare_recommendations("u0", ["BPR"], top_k=4, **kwargs)
            self.assertEqual(result.results["BPR"].status, "success")
            self.assertEqual(list(result.results["BPR"].recommendations),
                             self.service.recommend_games("u0", top_k=4, **kwargs))

    def test_registry_alias_is_display_name_with_actual_algorithm_reported(self):
        self.service.register_model("My ranking model", self.lightgcn)
        entry = self.service.compare_recommendations("u0", ["My ranking model"]).results["My ranking model"]
        self.assertEqual(entry.model_name, "My ranking model")
        self.assertEqual(entry.actual_model_name, "LightGCN")
        self.assertEqual(entry.recommendations[0].model_name, "My ranking model")


if __name__ == "__main__":
    unittest.main()
