import copy
import csv
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from math import log2
from pathlib import Path
from unittest.mock import patch

import numpy as np

import benchmarks.run_benchmark as runner
from tests.evaluation.helpers import FixedScoreModel, make_splits
from src.contracts.dto import EvaluationResult, Interaction, ScoredItem
from src.contracts.exceptions import (
    ColdStartError,
    ConfigurationError,
    DataValidationError,
    EmptyDatasetError,
    ModelNotFittedError,
)
from src.contracts.extensions import (
    CohortSpec,
    EvaluationReport,
    ScoreMetricObservation,
    canonical_sha256,
)
from src.contracts.interfaces import BaseEvaluator, BaseScoreMetric
from src.evaluation import EvaluationProtocol, Evaluator
from src.evaluation.result import summarize_result
from src.evaluation.metrics import NDCGAtK, PrecisionAtK, RecallAtK
from src.evaluation.score_metrics import AUC
from src.evaluation.protocol import RankingEvaluationData


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()
        self.model = FixedScoreModel(self.splits.train)
        self.evaluator = Evaluator(
            EvaluationProtocol(ks=(1, 2))
        )

    def evaluate(self, **overrides):
        arguments = {
            "model": self.model,
            "train_dataset": self.splits.train,
            "evaluation_dataset": self.splits.test,
        }
        arguments.update(overrides)
        return self.evaluator.evaluate(**arguments)

    def test_known_scores_cohort_and_shared_base(self):
        result = self.evaluate()

        self.assertIsInstance(self.evaluator, BaseEvaluator)
        self.assertEqual(
            [u.user_id for u in result.per_user],
            [0, 1, 4],
        )
        self.assertEqual(
            {u.user_id: u.reason for u in result.skipped_users},
            {
                2: "no_positive_train",
                3: "empty_ground_truth",
            },
        )
        self.assertAlmostEqual(
            result.metrics["Recall@1"],
            1 / 6,
        )
        self.assertAlmostEqual(
            result.metrics["Recall@2"],
            1 / 3,
        )
        self.assertAlmostEqual(
            result.metrics["NDCG@2"],
            1 / 3,
        )
        self.assertEqual(
            summarize_result(result)["num_evaluated_users"],
            3,
        )

    def test_seen_filter_keeps_test_answers_and_includes_negative_train(self):
        self.evaluate()
        candidates = dict(self.model.calls)

        self.assertEqual(candidates[0], (2, 3, 4, 5))
        self.assertNotIn(1, candidates[0])
        self.assertNotIn(2, candidates)
        self.assertNotIn(3, candidates)

    def test_additional_history_filters_but_does_not_create_train_profile(self):
        result = self.evaluate(
            additional_seen_dataset=self.splits.validation,
        )

        self.assertEqual(
            dict(self.model.calls)[1],
            (1, 5),
        )
        self.assertEqual(
            result.per_user[1].recommended_items,
            (1, 5),
        )
        self.assertNotIn(2, dict(self.model.calls))

    def test_split_roles_and_overlap_are_checked(self):
        bad = replace(
            self.splits.test,
            interactions=(Interaction(0, 0, 1),),
        )
        with self.assertRaises(DataValidationError):
            self.evaluate(evaluation_dataset=bad)

        with self.assertRaises(DataValidationError):
            self.evaluate(
                evaluation_dataset=self.splits.train,
            )

        with self.assertRaises(DataValidationError):
            self.evaluate(
                evaluation_dataset=self.splits.validation,
                additional_seen_dataset=self.splits.validation,
            )

    def test_fitted_state_fingerprints_and_dimensions(self):
        self.model.is_fitted = False

        with self.assertRaises(ModelNotFittedError):
            self.evaluate()

        self.model.is_fitted = True

        for attribute, value in (
            ("mapping_fingerprint", "wrong"),
            ("train_fingerprint", "wrong"),
            ("num_items", 99),
        ):
            model = FixedScoreModel(self.splits.train)
            setattr(model, attribute, value)

            with self.subTest(attribute=attribute):
                with self.assertRaises(DataValidationError):
                    self.evaluate(model=model)

        self.evaluate(
            train_dataset=replace(self.splits.train),
        )

    def test_ties_negative_scores_and_repeatability(self):
        self.model.scores.clear()
        first = self.evaluate()

        self.assertEqual(
            first.per_user[0].recommended_items,
            (2, 3),
        )
        self.assertEqual(
            first.per_user,
            self.evaluate().per_user,
        )

        self.model.output = (
            lambda user, ids: [-float(item) for item in ids]
        )
        self.assertEqual(
            self.evaluate().per_user[0].recommended_items,
            (2, 3),
        )

    def test_invalid_scores_are_rejected(self):
        factories = (
            lambda ids: [],
            lambda ids: {item: 1.0 for item in ids},
            lambda ids: np.ones((len(ids), 1)),
            lambda ids: [True] + [1.0] * (len(ids) - 1),
            lambda ids: [np.nan] * len(ids),
            lambda ids: [np.inf] * len(ids),
            lambda ids: ["1"] * len(ids),
            lambda ids: set(ids),
        )

        for factory in factories:
            self.model.output = (
                lambda user, ids, factory=factory: factory(ids)
            )
            with self.subTest(factory=factory):
                with self.assertRaises(DataValidationError):
                    self.evaluate()

    def test_empty_and_all_skipped_results(self):
        target = replace(
            self.splits.test,
            interactions=(Interaction(2, 0, 1),),
        )
        result = self.evaluate(
            evaluation_dataset=target,
        )

        self.assertEqual(
            (result.metrics, result.per_user),
            ({}, ()),
        )
        self.assertEqual(len(result.skipped_users), 1)

        result = self.evaluate(
            evaluation_dataset=replace(
                self.splits.test,
                interactions=(),
            ),
        )
        self.assertEqual(
            (
                result.metrics,
                result.per_user,
                result.skipped_users,
            ),
            ({}, (), ()),
        )

        with self.assertRaises(EmptyDatasetError):
            self.evaluate(
                train_dataset=replace(
                    self.splits.train,
                    interactions=(),
                ),
            )

    def test_alternative_policies_and_invalid_metrics(self):
        self.evaluator = Evaluator(
            EvaluationProtocol(
                ks=(1,),
                cold_start_policy="error",
            )
        )
        with self.assertRaises(ColdStartError):
            self.evaluate()

        self.evaluator = Evaluator(
            EvaluationProtocol(
                ks=(1,),
                empty_ground_truth_policy="zero",
            )
        )
        result = self.evaluate()

        user = next(
            u for u in result.per_user
            if u.user_id == 3
        )
        self.assertEqual(user.metrics["Recall@1"], 0.0)

        with self.assertRaises(ConfigurationError):
            Evaluator(
                EvaluationProtocol(),
                metrics=[object()],
            )


class CallbackModel(FixedScoreModel):
    model_kind = "bpr"
    supports_callback = True

    def __init__(self, train):
        super().__init__(train)
        self.name = "BPR"
        self.best_epoch = None
        self.fit_calls = 0

    def config(self):
        return {
            "n_epochs": 2,
            "random_seed": 42,
        }

    def fit(
        self,
        train,
        *,
        validation_score=None,
        item_features=None,
        verbose=False,
    ):
        self.fit_calls += 1

        if validation_score is not None:
            validation_score(self)
            self.best_epoch = 1

        return self


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "run_name": "unit_test",
            "seed": 42,
            "protocol": {
                "ks": [3, 5],
            },
            "data": {
                "source": "demo",
            },
            "models": [
                {
                    "kind": "demo_popularity",
                    "name": "DemoPopularity",
                },
            ],
            "benchmark": {
                "early_stopping": False,
                "selection_metric": "NDCG@5",
            },
            "output_dir": "results",
        }
        self.config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "evaluation.json"
        )

    def run_config(self, **kwargs):
        with patch.object(
            runner,
            "_read_config",
            return_value=copy.deepcopy(self.config),
        ):
            return runner.run_benchmark(
                self.config_path,
                **kwargs,
            )

    def test_demo_exports_four_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.run_config(output_dir=directory)

            self.assertEqual(
                set(paths),
                {"summary", "per_user", "skipped_users", "run_config"},
            )

            with paths["summary"].open(
                encoding="utf-8",
                newline="",
            ) as stream:
                row = next(csv.DictReader(stream))

            self.assertEqual(row["num_evaluated_users"], "4")
            self.assertEqual(row["num_skipped_users"], "1")
            self.assertEqual(float(row["Recall@3"]), 0.75)

            metadata = json.loads(
                paths["run_config"].read_text(encoding="utf-8")
            )
            self.assertEqual(
                metadata["data"]["splits"]["train"]["num_interactions"],
                13,
            )

    def test_validation_run_does_not_score_test(self):
        roles = []
        original = runner.Evaluator.evaluate

        def evaluate(evaluator, model, train, target, **kwargs):
            roles.append(target.split_name)
            return original(
                evaluator,
                model,
                train,
                target,
                **kwargs,
            )

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                runner.Evaluator,
                "evaluate",
                evaluate,
            ):
                self.run_config(
                    output_dir=directory,
                    split="validation",
                )

        self.assertEqual(roles, ["validation"])

    def test_injected_model_callback_labels_and_data_exclusions(self):
        splits = replace(
            make_splits(),
            report={"removed_rows": 999},
        )
        model = CallbackModel(splits.train)

        self.config["data"] = {"source": "provided"}
        self.config["models"] = [
            {
                "kind": "bpr",
                "name": "BPR_fixture",
                "params": {
                    "n_epochs": 2,
                },
            },
        ]
        self.config["benchmark"]["early_stopping"] = True

        with tempfile.TemporaryDirectory() as directory:
            paths = self.run_config(
                output_dir=directory,
                dataset_splits=splits,
                models={"BPR_fixture": model},
            )

            metadata = json.loads(
                paths["run_config"].read_text(encoding="utf-8")
            )
            report = metadata["models"][0]

            self.assertEqual(report["public_model_name"], "BPR")
            self.assertEqual(report["validation_callback_count"], 1)
            self.assertEqual(model.name, "BPR")

            with paths["summary"].open(
                encoding="utf-8",
                newline="",
            ) as stream:
                row = next(csv.DictReader(stream))

            self.assertEqual(row["model_name"], "BPR_fixture")
            self.assertEqual(row["num_skipped_users"], "2")
            self.assertEqual(
                metadata["data"]["report"]["removed_rows"],
                999,
            )

    def test_invalid_config_fails_before_export(self):
        self.config["protocol"]["exclude_seen"] = False

        with patch.object(runner, "save_results") as save:
            with self.assertRaises(ConfigurationError):
                self.run_config()

        save.assert_not_called()


class FixedRankingProvider:
    def __init__(self, data):
        self.name = "RankingFixture"
        self.num_users = data.num_users
        self.num_items = data.num_items
        self.data_fingerprint = data.data_fingerprint
        self.calls = []
        self.output = None
        self.scores = {
            0: {2: 3.0, 3: 2.0, 4: 1.0, 5: 0.0},
            1: {1: 3.0, 2: 2.0, 3: 1.0, 4: 0.0, 5: -1.0},
        }

    def fit(self, *args, **kwargs):
        raise AssertionError("Ranking evaluation must never fit a provider.")

    def rank_items(self, user_id, *, top_k, seen_items):
        self.calls.append((user_id, top_k, seen_items))
        if self.output is not None:
            return self.output(user_id, top_k, seen_items)
        scores = self.scores.get(user_id, {})
        candidates = [
            ScoredItem(item_id, scores.get(item_id, -10.0))
            for item_id in range(self.num_items)
            if item_id not in seen_items
        ]
        return tuple(
            sorted(candidates, key=lambda item: (-item.score, item.item_idx))[:top_k]
        )


class RankingEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.relevant = {
            0: frozenset({2, 4}),
            1: frozenset({3}),
            2: frozenset({5}),
            3: frozenset(),
        }
        self.seen = {
            0: frozenset({0, 1}),
            1: frozenset({0}),
            2: frozenset({2}),
            3: frozenset({3}),
        }
        self.data = RankingEvaluationData(
            split_name="test",
            num_users=4,
            num_items=6,
            user_ids=(0, 1, 2, 3),
            get_relevant_items=lambda user_id: self.relevant[user_id],
            get_seen_items=lambda user_id: self.seen[user_id],
            has_positive_train=lambda user_id: user_id != 2,
            data_fingerprint=sha256(b"ranking-evaluation-fixture-v1").hexdigest(),
        )
        self.provider = FixedRankingProvider(self.data)
        self.evaluator = Evaluator(EvaluationProtocol(ks=(1, 2)))

    def evaluate(self, **overrides):
        return self.evaluator.evaluate_rankings(
            overrides.get("model", self.provider),
            overrides.get("data", self.data),
        )

    def test_known_metrics_shared_result_and_macro(self):
        result = self.evaluate()

        self.assertIsInstance(result, EvaluationResult)
        self.assertEqual(tuple(user.user_id for user in result.per_user), (0, 1))
        self.assertEqual(
            {user.user_id: user.reason for user in result.skipped_users},
            {2: "no_positive_train", 3: "empty_ground_truth"},
        )
        self.assertAlmostEqual(result.metrics["Recall@1"], 0.25)
        self.assertAlmostEqual(result.metrics["Recall@2"], 0.25)
        self.assertAlmostEqual(result.metrics["NDCG@1"], 0.5)
        self.assertAlmostEqual(
            result.metrics["NDCG@2"],
            0.5 / (1.0 + 1.0 / log2(3)),
        )
        self.assertEqual(tuple(user.candidate_count for user in result.per_user), (4, 5))
        self.assertEqual(result.fit_seconds, 0.0)
        self.assertGreaterEqual(result.evaluate_seconds, 0.0)

    def test_full_history_passed_and_cold_empty_users_not_scored(self):
        self.evaluate()

        self.assertEqual(
            self.provider.calls,
            [(0, 2, frozenset({0, 1})), (1, 2, frozenset({0}))],
        )

    def test_signed_scores_ties_and_repeatability(self):
        self.provider.scores = {}
        first = self.evaluate()

        self.assertEqual(first.per_user[0].recommended_items, (2, 3))
        self.assertEqual(first.per_user, self.evaluate().per_user)

    def test_invalid_ranking_entries_and_order_are_rejected(self):
        invalid = (
            (ScoredItem(2, 1.0), ScoredItem(2, 0.0)),
            (ScoredItem(0, 1.0), ScoredItem(2, 0.0)),
            (ScoredItem(2, 1.0), ScoredItem(6, 0.0)),
            (ScoredItem(True, 1.0), ScoredItem(2, 0.0)),
            (ScoredItem(2, True), ScoredItem(3, 0.0)),
            (ScoredItem(2, float("nan")), ScoredItem(3, 0.0)),
            (ScoredItem(2, float("inf")), ScoredItem(3, 0.0)),
            (ScoredItem(2, "1"), ScoredItem(3, 0.0)),
            (ScoredItem(3, 1.0), ScoredItem(2, 1.0)),
            (ScoredItem(2, 0.0), ScoredItem(3, 1.0)),
            ((2, 1.0), (3, 0.0)),
        )
        for ranking in invalid:
            with self.subTest(ranking=ranking):
                self.provider.output = lambda *args, ranking=ranking: ranking
                with self.assertRaises(DataValidationError):
                    self.evaluate()

    def _evaluate_rank_only(self, api, ranking):
        data = replace(self.data, user_ids=(0,))
        provider = FixedRankingProvider(data)
        provider.output = lambda *args: ranking
        if api == "evaluate_rankings":
            return self.evaluator.evaluate_rankings(provider, data)
        report = self.evaluator.evaluate_rankings_report(provider, data, score_metrics=())
        self.assertEqual((report.score_values, report.score_summaries), ((), ()))
        return report.ranking_result

    def test_rank_only_preserves_exact_descending_scores_in_both_public_apis(self):
        # Higher item IDs deliberately have higher scores, so rounding them to
        # a false tie would reject this valid descending ranking.
        cases = (
            (np.int64(2**53 + 1), np.int64(2**53)),
            (np.int64(-2**63 + 1), np.int64(-2**63)),
            (np.uint64(2**64 - 1), np.uint64(2**64 - 2)),
            (2**53 + 1, float(2**53)),
            (np.int64(2**53 + 1), np.float64(2**53)),
            (np.uint64(2**63 + 1), np.int64(2**63 - 1)),
            (Fraction(1, 3) + Fraction(1, 10**18), Fraction(1, 3)),
        )
        for api in ("evaluate_rankings", "evaluate_rankings_report"):
            for higher, lower in cases:
                with self.subTest(api=api, higher=higher, lower=lower):
                    ranking = (ScoredItem(3, higher), ScoredItem(2, lower))
                    result = self._evaluate_rank_only(api, ranking)
                    self.assertEqual(result.per_user[0].recommended_items, (3, 2))

                    # Increasing scores cannot become an accepted item-ID tie
                    # after the same lossy conversion.
                    with self.assertRaises(DataValidationError):
                        self._evaluate_rank_only(
                            api, (ScoredItem(2, lower), ScoredItem(3, higher)))

    def test_rank_only_true_ties_require_ascending_ids_in_both_public_apis(self):
        for api in ("evaluate_rankings", "evaluate_rankings_report"):
            for left, right in (
                (np.int64(2**53 + 1), 2**53 + 1),
                (np.uint64(2**64 - 1), 2**64 - 1),
                (Fraction(1, 2), np.float64(0.5)),
                (0.0, -0.0),
            ):
                with self.subTest(api=api, scores=(left, right)):
                    result = self._evaluate_rank_only(
                        api, (ScoredItem(2, left), ScoredItem(3, right)))
                    self.assertEqual(result.per_user[0].recommended_items, (2, 3))
                    with self.assertRaises(DataValidationError):
                        self._evaluate_rank_only(
                            api, (ScoredItem(3, left), ScoredItem(2, right)))

    def test_rank_only_rejects_invalid_scores_in_both_public_apis(self):
        for api in ("evaluate_rankings", "evaluate_rankings_report"):
            for score in (
                True, np.bool_(True), float("nan"), float("inf"),
                -float("inf"), np.float64("nan"), "1", complex(1, 0),
                None, np.ma.masked, np.array(1.0),
            ):
                with self.subTest(api=api, score=score):
                    with self.assertRaises(DataValidationError):
                        self._evaluate_rank_only(
                            api, (ScoredItem(2, score), ScoredItem(3, 0.0)))

    def test_top_k_must_be_filled_and_ordered(self):
        invalid = (
            (),
            (ScoredItem(2, 1.0),),
            (ScoredItem(2, 1.0), ScoredItem(3, 0.0), ScoredItem(4, -1.0)),
            {2: 1.0, 3: 0.0},
            iter((ScoredItem(2, 1.0), ScoredItem(3, 0.0))),
        )
        for ranking in invalid:
            with self.subTest(ranking=ranking):
                self.provider.output = lambda *args, ranking=ranking: ranking
                with self.assertRaises(DataValidationError):
                    self.evaluate()

    def test_provider_identity_and_dimensions_are_required(self):
        for attribute, value in (
            ("data_fingerprint", sha256(b"other-source").hexdigest()),
            ("num_users", 5),
            ("num_items", True),
            ("name", ""),
            ("rank_items", None),
        ):
            provider = FixedRankingProvider(self.data)
            setattr(provider, attribute, value)
            with self.subTest(attribute=attribute):
                with self.assertRaises(DataValidationError):
                    self.evaluate(model=provider)
            self.assertEqual(provider.calls, [])

    def test_context_cohort_identity_and_callbacks_are_validated(self):
        for changes in (
            {"user_ids": (1, 0)},
            {"user_ids": (0, 0)},
            {"user_ids": (4,)},
            {"user_ids": (True,)},
            {"user_ids": [0, 1]},
            {"split_name": "train"},
            {"num_items": 0},
            {"data_fingerprint": "fp-pretrained"},
            {"data_fingerprint": "A" * 64},
            {"get_seen_items": None},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(DataValidationError):
                    self.evaluate(data=replace(self.data, **changes))
        self.assertEqual(self.provider.calls, [])

    def test_ground_truth_history_types_ranges_and_overlap_are_checked(self):
        for changes in (
            {"get_relevant_items": lambda user: {2}},
            {"get_relevant_items": lambda user: frozenset({6})},
            {"get_relevant_items": lambda user: frozenset({True})},
            {"get_seen_items": lambda user: frozenset({-1})},
            {"get_seen_items": lambda user: frozenset({2})},
            {"has_positive_train": lambda user: 1},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(DataValidationError):
                    self.evaluate(data=replace(self.data, **changes))

    def test_cold_start_error_and_empty_ground_truth_zero(self):
        self.evaluator = Evaluator(
            EvaluationProtocol(ks=(1,), cold_start_policy="error")
        )
        with self.assertRaises(ColdStartError):
            self.evaluate(data=replace(self.data, user_ids=(2,)))
        self.assertEqual(self.provider.calls, [])

        self.evaluator = Evaluator(
            EvaluationProtocol(ks=(1,), empty_ground_truth_policy="zero")
        )
        result = self.evaluate(data=replace(self.data, user_ids=(3,)))
        self.assertEqual(result.per_user[0].metrics, {"Recall@1": 0.0, "NDCG@1": 0.0})

    def test_no_candidates_and_empty_cohort_are_reported_without_scoring(self):
        self.evaluator = Evaluator(
            EvaluationProtocol(ks=(1,), empty_ground_truth_policy="zero")
        )
        data = replace(
            self.data,
            user_ids=(3,),
            get_seen_items=lambda user: frozenset(range(6)),
        )
        result = self.evaluate(data=data)
        self.assertEqual(result.metrics, {})
        self.assertEqual(result.skipped_users[0].reason, "no_candidates")
        self.assertEqual(self.provider.calls, [])

        result = self.evaluate(data=replace(self.data, user_ids=()))
        self.assertEqual((result.metrics, result.per_user, result.skipped_users), ({}, (), ()))

    def test_smaller_catalog_returns_available_items_only(self):
        data = replace(
            self.data,
            user_ids=(0,),
            get_relevant_items=lambda user: frozenset({5}),
            get_seen_items=lambda user: frozenset(range(5)),
        )
        result = self.evaluate(data=data)
        self.assertEqual(result.per_user[0].recommended_items, (5,))
        self.assertEqual(result.per_user[0].candidate_count, 1)
        self.assertEqual(result.metrics["Recall@2"], 1.0)

    def test_new_path_requires_history_filtering(self):
        self.evaluator = Evaluator(
            EvaluationProtocol(ks=(1,), exclude_seen=False)
        )
        with self.assertRaises(ConfigurationError):
            self.evaluate()
        self.assertEqual(self.provider.calls, [])


def make_report_context(*, seen=None, truth=None, counts=None, users=None, num_items=6):
    seen = seen if seen is not None else {0: frozenset({0}), 1: frozenset({0, 4, 5})}
    truth = truth if truth is not None else {0: frozenset({1}), 1: frozenset({1, 2})}
    counts = counts if counts is not None else {u: 1 for u in seen}
    ids = tuple(sorted(seen)) if users is None else users
    return RankingEvaluationData(
        split_name='test', num_users=max(ids, default=0) + 1, num_items=num_items,
        user_ids=ids, get_relevant_items=lambda u: truth[u],
        get_seen_items=lambda u: seen[u], has_positive_train=lambda u: counts[u] > 0,
        data_fingerprint='a' * 64, get_positive_train_count=lambda u: counts[u])


class ReportScoreProvider:
    def __init__(self, data, output=None):
        self.name = 'ReportScoreProvider'
        self.num_users = data.num_users
        self.num_items = data.num_items
        self.data_fingerprint = data.data_fingerprint
        self.calls, self.rank_calls = [], []
        self.output = (lambda u, ids: np.array([float(i % 3) for i in ids])) if output is None else output

    def fit(self, *args, **kwargs):
        raise AssertionError("Evaluation must not fit the provider.")

    def score_items(self, user, item_ids):
        self.calls.append((user, tuple(int(i) for i in item_ids)))
        return self.output(user, item_ids)

    def rank_items(self, user, *, top_k, seen_items):
        self.rank_calls.append((user, top_k, seen_items))
        ids = [i for i in range(self.num_items) if i not in seen_items]
        values = self.output(user, ids)
        return tuple(ScoredItem(i, float(s)) for i, s in
                     sorted(zip(ids, values), key=lambda p: (-p[1], p[0]))[:top_k])


class ExtendedEvaluatorTests(unittest.TestCase):
    def evaluator(self, **kwargs):
        return Evaluator(EvaluationProtocol(ks=(1, 2), **kwargs))

    def test_native_matches_legacy_and_does_not_fit(self):
        splits = make_splits()
        old_model, new_model = FixedScoreModel(splits.train), FixedScoreModel(splits.train)
        new_model.fit = lambda *a, **k: self.fail('report called fit')
        evaluator = self.evaluator()
        old = evaluator.evaluate(old_model, splits.train, splits.test,
                                 additional_seen_dataset=splits.validation)
        report = evaluator.evaluate_report(new_model, splits.train, splits.test,
                                           additional_seen_dataset=splits.validation)
        self.assertEqual(old.metrics, report.ranking_result.metrics)
        self.assertEqual(old.per_user, report.ranking_result.per_user)
        self.assertEqual(old.skipped_users, report.ranking_result.skipped_users)
        self.assertEqual(len(new_model.calls), len(report.ranking_result.per_user))
        self.assertEqual(report.score_summaries, ())
        self.assertEqual(report.metadata['protocol_profile'], 'topk_binary/2.0')
        self.assertFalse(report.metadata['fit_performed'])
        self.assertIsNone(report.metadata['fit_seconds'])

    def test_native_shared_scores_and_train_only_cohort_counts(self):
        splits = make_splits()
        model = FixedScoreModel(splits.train)
        report = self.evaluator().evaluate_report(
            model, splits.train, splits.test, additional_seen_dataset=splits.validation,
            score_metrics=(AUC(),), cohort_spec=CohortSpec(boundaries=(2,)))
        self.assertEqual([u for u, _ in model.calls], [0, 1, 4])
        self.assertEqual(model.calls[0][1], (2, 3))
        self.assertEqual([m.positive_train_count for m in report.cohort_members], [1, 1, 1])
        self.assertEqual([g.num_users for g in report.cohort_summaries], [3, 0])
        self.assertEqual(report.score_values[0].undefined_reason, 'no_negative')
        self.assertEqual(report.score_summaries[0].num_defined_users, 2)
        self.assertNotIn('AUC', report.ranking_result.metrics)

    def test_provider_full_scoring_once_never_calls_rank_items_for_auc(self):
        data = make_report_context()
        provider = ReportScoreProvider(data)
        provider.rank_items = lambda *a, **k: self.fail('second ranking path used')
        report = self.evaluator().evaluate_rankings_report(provider, data, score_metrics=(AUC(),))
        self.assertEqual(provider.calls, [(0, (1, 2, 3, 4, 5)), (1, (1, 2, 3))])
        for row, scored in zip(report.score_values, provider.calls):
            user, ids = scored
            scores = provider.output(user, ids)
            pairs = [(scores[ids.index(p)], scores[ids.index(n)])
                     for p in data.get_relevant_items(user) for n in ids
                     if n not in data.get_relevant_items(user)]
            brute = sum(1 if p > n else .5 if p == n else 0 for p, n in pairs) / len(pairs)
            self.assertEqual(row.value, brute)

    def test_auc_is_macro_mean_not_pair_weighted_mean(self):
        data = make_report_context()
        values = {0: {1: 3., 2: 0., 3: 1., 4: 2., 5: 4.},
                  1: {1: 0., 2: 0., 3: 1.}}
        provider = ReportScoreProvider(data, lambda u, ids: np.array([values[u][i] for i in ids]))
        report = self.evaluator().evaluate_rankings_report(provider, data, score_metrics=(AUC(),))
        self.assertEqual([v.value for v in report.score_values], [.75, 0.])
        self.assertEqual(report.score_summaries[0].value, .375)

    def test_undefined_auc_has_own_denominator_and_zero_policy(self):
        data = make_report_context(seen={u: frozenset({0}) for u in range(3)},
                       truth={0: frozenset(), 1: frozenset(range(1, 6)), 2: frozenset({2})})
        report = self.evaluator(empty_ground_truth_policy='zero').evaluate_rankings_report(
            ReportScoreProvider(data, lambda u, ids: np.zeros(len(ids))), data,
            score_metrics=(AUC(),), cohort_spec=CohortSpec())
        self.assertEqual([r.undefined_reason for r in report.score_values], ['no_positive', 'no_negative', None])
        summary = report.score_summaries[0]
        self.assertEqual((summary.value, summary.num_defined_users, summary.num_undefined_users), (.5, 1, 2))
        self.assertEqual(dict(summary.undefined_reasons), {'no_positive': 1, 'no_negative': 1})
        self.assertTrue(all(v == 0 for v in report.ranking_result.per_user[0].metrics.values()))
        self.assertEqual(report.cohort_summaries[0].metrics[-1], summary)

    def test_all_skipped_keeps_empty_summaries_and_cohorts(self):
        data = make_report_context(counts={0: 0, 1: 0})
        provider = ReportScoreProvider(data)
        report = self.evaluator().evaluate_rankings_report(
            provider, data, score_metrics=(AUC(),), cohort_spec=CohortSpec())
        self.assertEqual(provider.calls, [])
        self.assertEqual(report.ranking_result.metrics, {})
        self.assertEqual(report.score_summaries[0].value, None)
        self.assertEqual([g.num_users for g in report.cohort_summaries], [0, 0, 0])
        self.assertTrue(all(g.metrics[-1].metric_name == 'AUC' for g in report.cohort_summaries))

    def test_empty_selected_users(self):
        data = make_report_context(users=())
        progress = []
        report = self.evaluator().evaluate_rankings_report(
            ReportScoreProvider(data), data, score_metrics=(AUC(),), cohort_spec=CohortSpec(),
            progress=lambda done, total: progress.append((done, total)))
        self.assertEqual(progress, [])
        self.assertEqual(report.score_summaries[0].num_defined_users, 0)
        self.assertEqual(report.cohort_members, ())

    def test_no_candidates_is_whole_user_skip(self):
        data = make_report_context(seen={0: frozenset(range(6))}, truth={0: frozenset()})
        provider = ReportScoreProvider(data)
        report = self.evaluator(empty_ground_truth_policy='zero').evaluate_rankings_report(
            provider, data, score_metrics=(AUC(),))
        self.assertEqual(report.ranking_result.skipped_users[0].reason, 'no_candidates')
        self.assertEqual(report.score_values, ())
        self.assertEqual(provider.calls, [])

    def test_rank_only_provider_supported_without_auc(self):
        data = make_report_context()
        provider = ReportScoreProvider(data)
        provider.score_items = None
        report = self.evaluator().evaluate_rankings_report(provider, data)
        self.assertEqual(len(provider.rank_calls), 2)
        self.assertEqual(report.score_values, ())
        with self.assertRaises(ConfigurationError):
            self.evaluator().evaluate_rankings_report(provider, data, score_metrics=(AUC(),))
        self.assertEqual(len(provider.rank_calls), 2)

    def test_missing_count_is_preflight_error(self):
        data = replace(make_report_context(), get_positive_train_count=None,
                       get_relevant_items=lambda u: self.fail('make_report_context read before preflight'))
        with self.assertRaises(ConfigurationError):
            self.evaluator().evaluate_rankings_report(ReportScoreProvider(data), data, cohort_spec=CohortSpec())

    def test_invalid_metric_configuration_fails_before_scoring(self):
        data = make_report_context()
        class DuplicateAUC(AUC):
            @property
            def name(self):
                return 'Recall@1'
        for metrics in ((AUC(), AUC()), (object(),), {AUC()}, 'auc', (DuplicateAUC(),)):
            with self.subTest(metrics=metrics):
                provider = ReportScoreProvider(data)
                with self.assertRaises(ConfigurationError):
                    self.evaluator().evaluate_rankings_report(provider, data, score_metrics=metrics)
                self.assertEqual(provider.calls, [])

    def test_bad_positive_train_counts(self):
        for value in (True, np.bool_(True), -1, 1.2, 7, 2, 0):
            with self.subTest(value=value):
                data = replace(make_report_context(), get_positive_train_count=lambda u, v=value: v)
                with self.assertRaises(DataValidationError):
                    self.evaluator().evaluate_rankings_report(ReportScoreProvider(data), data, cohort_spec=CohortSpec())

    def test_context_callbacks_called_once_per_selected_user(self):
        data = make_report_context()
        calls = Counter()
        def wrap(name, fn):
            def run(user):
                calls[name, user] += 1
                if calls[name, user] != 1:
                    raise AssertionError('callback called twice')
                return fn(user)
            return run
        data = replace(data, **{name: wrap(name, getattr(data, name)) for name in
                               ('get_relevant_items', 'get_seen_items', 'has_positive_train', 'get_positive_train_count')})
        self.evaluator().evaluate_rankings_report(ReportScoreProvider(data), data, score_metrics=(AUC(),), cohort_spec=CohortSpec())
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(v == 1 for v in calls.values()))

    def test_cohort_boundaries_and_weighted_means(self):
        counts = {0: 1, 1: 4, 2: 5, 3: 19, 4: 20}
        data = make_report_context(seen={u: frozenset(range(n)) for u, n in counts.items()},
                       truth={u: frozenset({25}) for u in counts}, counts=counts, num_items=30)
        report = self.evaluator().evaluate_rankings_report(
            ReportScoreProvider(data), data, score_metrics=(AUC(),), cohort_spec=CohortSpec())
        self.assertEqual([g.num_users for g in report.cohort_summaries], [2, 2, 1])
        groups = [g.metrics[-1] for g in report.cohort_summaries]
        reconstructed = sum(g.value * g.num_defined_users for g in groups) / 5
        self.assertAlmostEqual(reconstructed, report.score_summaries[0].value)

    def test_subset_k_retained_ranking_satisfies_report_dto(self):
        data = make_report_context()
        evaluator = Evaluator(EvaluationProtocol(ks=(1, 2)), metrics=(RecallAtK(1),))
        provider = ReportScoreProvider(data)
        legacy = evaluator.evaluate_rankings(provider, data)
        report = evaluator.evaluate_rankings_report(provider, data)
        scored_report = evaluator.evaluate_rankings_report(provider, data, score_metrics=(AUC(),))
        self.assertEqual(len(legacy.per_user[0].recommended_items), 2)
        self.assertEqual(len(report.ranking_result.per_user[0].recommended_items), 1)
        self.assertEqual(len(scored_report.ranking_result.per_user[0].recommended_items), 1)
        self.assertEqual(report.ranking_result.metrics, legacy.metrics)

    def test_ties_use_item_id_for_topk_but_half_credit_for_auc(self):
        data = make_report_context()
        report = self.evaluator().evaluate_rankings_report(
            ReportScoreProvider(data, lambda u, ids: np.full(len(ids), 100.)), data, score_metrics=(AUC(),))
        self.assertEqual(report.ranking_result.per_user[0].recommended_items, (1, 2))
        self.assertEqual([s.value for s in report.score_values], [.5, .5])

    def test_exact_order_does_not_overflow_unsigned_or_signed_scores(self):
        data = make_report_context(seen={0: frozenset({0})}, truth={0: frozenset({2})})
        for scores, top in (
            (np.array([2**63 + 1, 2**63 + 2, 0, 1, 2], dtype=np.uint64), (2, 1)),
            (np.array([-2**63, -2**63 + 1, -3, -2, -1], dtype=np.int64), (5, 4)),
            ([float(2**53), 2**53 + 1, -1., -2., -3.], (2, 1)),
            ([Fraction(1, 3), Fraction(2, 3), -1, -2, -3], (2, 1)),
        ):
            with self.subTest(dtype=type(scores)):
                report = self.evaluator().evaluate_rankings_report(
                    ReportScoreProvider(data, lambda u, ids, s=scores: s), data, score_metrics=(AUC(),))
                self.assertEqual(report.ranking_result.per_user[0].recommended_items, top)

    def test_invalid_scores_are_errors_and_not_user_skips(self):
        data = make_report_context()
        for output in (
            lambda u, ids: np.ones(len(ids) - 1),
            lambda u, ids: np.ones((len(ids), 1)),
            lambda u, ids: [True] * len(ids),
            lambda u, ids: [float('nan')] * len(ids),
            lambda u, ids: [complex(1, 0)] * len(ids),
            lambda u, ids: np.ma.array(np.ones(len(ids)), mask=[True] * len(ids)),
            lambda u, ids: {1., 2.},
        ):
            with self.subTest(output=output), self.assertRaises(DataValidationError):
                self.evaluator().evaluate_rankings_report(ReportScoreProvider(data, output), data, score_metrics=(AUC(),))

    def test_generator_scores_are_materialized_once(self):
        data = make_report_context()
        report = self.evaluator().evaluate_rankings_report(
            ReportScoreProvider(data, lambda u, ids: (float(i) for i in ids)), data, score_metrics=(AUC(),))
        self.assertEqual(len(report.score_values), 2)

    def test_bad_score_metric_result_fails(self):
        class Bad(BaseScoreMetric):
            @property
            def name(self):
                return 'Bad'
            def compute(self, ground_truth, candidate_ids, scores):
                return .5
        data = make_report_context()
        with self.assertRaises(DataValidationError):
            self.evaluator().evaluate_rankings_report(ReportScoreProvider(data), data, score_metrics=(Bad(),))

    def test_progress_includes_skips_and_final_completion(self):
        data = make_report_context(counts={0: 0, 1: 1})
        progress = []
        self.evaluator().evaluate_rankings_report(ReportScoreProvider(data), data, score_metrics=(AUC(),),
                                                 progress=lambda done, total: progress.append((done, total)))
        self.assertEqual(progress, [(0, 2), (1, 2), (2, 2)])

    def test_no_false_final_progress_on_failure(self):
        data = make_report_context()
        progress = []
        with self.assertRaises(DataValidationError):
            self.evaluator().evaluate_rankings_report(
                ReportScoreProvider(data, lambda u, ids: []), data, score_metrics=(AUC(),),
                progress=lambda done, total: progress.append((done, total)))
        self.assertEqual(progress, [(0, 2)])

    def test_metadata_is_honest_for_history_and_comparison_identity(self):
        splits = make_splits()
        evaluator = self.evaluator()
        a = evaluator.evaluate_report(FixedScoreModel(splits.train), splits.train, splits.test)
        b_model = FixedScoreModel(splits.train)
        b_model.name = 'Different model'
        b = evaluator.evaluate_report(b_model, splits.train, splits.test)
        c = evaluator.evaluate_report(FixedScoreModel(splits.train), splits.train, splits.test,
                                      additional_seen_dataset=splits.validation)
        self.assertEqual(a.metadata['history_policy'], 'train_only')
        self.assertEqual(a.metadata['protocol_profile'], 'custom')
        self.assertEqual(a.metadata['comparison_key'], b.metadata['comparison_key'])
        self.assertNotEqual(a.metadata['comparison_key'], c.metadata['comparison_key'])
        data = make_report_context()
        d = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data)
        self.assertEqual(d.metadata['history_policy'], 'provided_context')
        self.assertEqual(d.metadata['protocol_profile'], 'custom')

    def test_callback_context_change_changes_hash_even_same_claimed_identity(self):
        a = make_report_context()
        b = replace(a, get_seen_items=lambda u: frozenset({0, 3}) if u == 0 else a.get_seen_items(u))
        evaluator = self.evaluator()
        ra = evaluator.evaluate_rankings_report(ReportScoreProvider(a), a)
        rb = evaluator.evaluate_rankings_report(ReportScoreProvider(b), b)
        self.assertNotEqual(ra.metadata['comparison_key'], rb.metadata['comparison_key'])

    def test_cohort_comparison_binds_boundaries_and_counts(self):
        data = make_report_context(seen={0: frozenset({0, 1})}, truth={0: frozenset({2})}, counts={0: 1})
        changed_counts = replace(data, get_positive_train_count=lambda u: 2)
        evaluator = self.evaluator()
        a = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data, cohort_spec=CohortSpec())
        b = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data, cohort_spec=CohortSpec(boundaries=(2,)))
        c = evaluator.evaluate_rankings_report(ReportScoreProvider(changed_counts), changed_counts, cohort_spec=CohortSpec())
        self.assertEqual(a.metadata['comparison_key'], b.metadata['comparison_key'])
        self.assertEqual(a.metadata['comparison_key'], c.metadata['comparison_key'])
        self.assertNotEqual(a.metadata['cohort_comparison_key'], b.metadata['cohort_comparison_key'])
        self.assertNotEqual(a.metadata['cohort_comparison_key'], c.metadata['cohort_comparison_key'])

    def test_custom_report_can_publish_exclude_seen_false(self):
        data = make_report_context()
        provider = ReportScoreProvider(data)
        evaluator = self.evaluator(exclude_seen=False)
        a = evaluator.evaluate_rankings_report(provider, data)
        b = evaluator.evaluate_rankings_report(provider, data, score_metrics=(AUC(),))
        self.assertEqual(a.ranking_result.per_user[0].candidate_count, 6)
        self.assertEqual(b.ranking_result.per_user[0].candidate_count, 6)
        self.assertTrue(all(not call[2] for call in provider.rank_calls))
        self.assertEqual(a.metadata['candidate_policy'], 'full_train_catalog')
        with self.assertRaises(ConfigurationError):
            evaluator.evaluate_rankings(provider, data)

    def test_relevant_history_overlap_and_bad_context_fail(self):
        data = make_report_context()
        for changed in (
            replace(data, get_relevant_items=lambda u: frozenset({0})),
            replace(data, get_relevant_items=lambda u: frozenset({6})),
            replace(data, has_positive_train=lambda u: np.bool_(True)),
        ):
            with self.subTest(changed=changed), self.assertRaises(DataValidationError):
                self.evaluator().evaluate_rankings_report(ReportScoreProvider(changed), changed, score_metrics=(AUC(),))
        with self.assertRaises(ColdStartError):
            self.evaluator(cold_start_policy='error').evaluate_rankings_report(
                ReportScoreProvider(data), replace(data, has_positive_train=lambda u: False), score_metrics=(AUC(),))

    def test_builtin_subclass_does_not_claim_builtin_formula(self):
        class CustomRecall(RecallAtK):
            def compute(self, ground_truth, recommended, *, num_total_items):
                return 0.
        data = make_report_context()
        evaluator = Evaluator(EvaluationProtocol(ks=(1,)), metrics=(CustomRecall(1),))
        report = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data)
        self.assertNotEqual(report.metric_definitions[0].definition_version, 'recall_binary/1')
        self.assertEqual(report.metric_definitions[0].normalization, 'implementation_defined')

    def test_precision_fixed_requested_denominator_short_catalog(self):
        data = make_report_context(num_items=2, seen={0: frozenset({0})}, truth={0: frozenset({1})})
        evaluator = Evaluator(EvaluationProtocol(ks=(5,)),
                              metrics=(RecallAtK(5), NDCGAtK(5), PrecisionAtK(5)))
        report = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data, score_metrics=(AUC(),))
        self.assertEqual(report.ranking_result.metrics, {'Recall@5': 1., 'NDCG@5': 1., 'Precision@5': .2})
        self.assertIsNone(report.score_values[0].value)

    def test_native_and_provider_reports_match_on_identical_data(self):
        splits = make_splits()
        users = tuple(sorted({row.user_id for row in splits.test.interactions}))
        data = make_report_context(
            users=users,
            num_items=splits.train.num_items,
            seen={
                user: (
                    splits.train.get_user_seen_items(user)
                    | splits.validation.get_user_seen_items(user)
                )
                for user in users
            },
            truth={user: splits.test.get_user_positive_items(user) for user in users},
            counts={user: len(splits.train.get_user_positive_items(user)) for user in users},
        )
        native_model = FixedScoreModel(splits.train)
        provider_model = FixedScoreModel(splits.train)
        provider = ReportScoreProvider(data, provider_model.score_items)
        evaluator = Evaluator(
            EvaluationProtocol(ks=(1, 2)),
            metrics=tuple(
                metric(k)
                for k in (1, 2)
                for metric in (RecallAtK, NDCGAtK, PrecisionAtK)
            ),
        )
        native = evaluator.evaluate_report(
            native_model,
            splits.train,
            splits.test,
            additional_seen_dataset=splits.validation,
            score_metrics=(AUC(),),
            cohort_spec=CohortSpec(),
        )
        provided = evaluator.evaluate_rankings_report(
            provider, data, score_metrics=(AUC(),), cohort_spec=CohortSpec()
        )

        self.assertIsInstance(native, EvaluationReport)
        self.assertIsInstance(provided, EvaluationReport)
        self.assertEqual(native.metric_definitions, provided.metric_definitions)
        for attribute in ("metrics", "per_user", "skipped_users"):
            self.assertEqual(
                getattr(native.ranking_result, attribute),
                getattr(provided.ranking_result, attribute),
            )
        for attribute in ("score_values", "score_summaries", "cohort_members", "cohort_summaries"):
            self.assertEqual(getattr(native, attribute), getattr(provided, attribute))
        self.assertEqual(native_model.calls, provider_model.calls)
        self.assertEqual(provider.rank_calls, [])

    def test_native_report_rejects_invalid_model_before_scoring(self):
        splits = make_splits()
        for attribute, value, error in (
            ("is_fitted", False, ModelNotFittedError),
            ("mapping_fingerprint", "wrong", DataValidationError),
            ("train_fingerprint", "wrong", DataValidationError),
            ("num_users", 99, DataValidationError),
            ("num_items", 99, DataValidationError),
        ):
            with self.subTest(attribute=attribute):
                model = FixedScoreModel(splits.train)
                setattr(model, attribute, value)
                with self.assertRaises(error):
                    self.evaluator().evaluate_report(
                        model, splits.train, splits.test, score_metrics=(AUC(),)
                    )
                self.assertEqual(model.calls, [])

    def test_native_report_rejects_invalid_splits_before_scoring(self):
        splits = make_splits()
        cases = (
            {"train_dataset": splits.validation},
            {"evaluation_dataset": splits.train},
            {"evaluation_dataset": replace(
                splits.test, interactions=(Interaction(0, 0, 1),)
            )},
            {
                "evaluation_dataset": splits.validation,
                "additional_seen_dataset": splits.validation,
            },
            {"additional_seen_dataset": splits.test},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                model = FixedScoreModel(splits.train)
                arguments = {
                    "model": model,
                    "train_dataset": splits.train,
                    "evaluation_dataset": splits.test,
                    "score_metrics": (AUC(),),
                }
                arguments.update(changes)
                with self.assertRaises(DataValidationError):
                    self.evaluator().evaluate_report(**arguments)
                self.assertEqual(model.calls, [])

        model = FixedScoreModel(splits.train)
        with self.assertRaises(EmptyDatasetError):
            self.evaluator().evaluate_report(
                model, replace(splits.train, interactions=()), splits.test
            )
        self.assertEqual(model.calls, [])

    def test_native_report_records_selected_eligible_and_auc_defined_users(self):
        splits = make_splits()
        report = self.evaluator().evaluate_report(
            FixedScoreModel(splits.train),
            splits.train,
            splits.test,
            additional_seen_dataset=splits.validation,
            score_metrics=(AUC(),),
            cohort_spec=CohortSpec(),
        )
        metadata = report.metadata
        self.assertEqual(metadata["selected_user_count"], 5)
        self.assertEqual(metadata["num_evaluated_users"], 3)
        self.assertEqual(metadata["num_skipped_users"], 2)
        self.assertEqual(
            metadata["selected_user_fingerprint"], canonical_sha256((0, 1, 2, 3, 4))
        )
        self.assertEqual(metadata["cohort_fingerprint"], canonical_sha256((0, 1, 4)))
        self.assertEqual(
            metadata["defined_user_fingerprints"]["AUC"], canonical_sha256((1, 4))
        )
        self.assertEqual(metadata["history_policy"], "train_validation")
        self.assertEqual(metadata["candidate_policy"], "full_train_catalog_minus_history")
        self.assertEqual(metadata["positive_train_count_source"], "verified_train_pairs")
        self.assertEqual(metadata["auc_negative_policy"], "catalog_complement")
        self.assertTrue(metadata["recomputed"])
        self.assertFalse(metadata["fit_performed_by_evaluator"])
        self.assertFalse(metadata["fit_performed"])
        self.assertIsNone(metadata["fit_seconds"])
        self.assertEqual(report.score_summaries[0].num_defined_users, 2)
        self.assertEqual(report.score_summaries[0].num_undefined_users, 1)

    def test_progress_callback_failure_stops_without_false_completion(self):
        data = make_report_context()
        provider = ReportScoreProvider(data)
        updates = []

        def progress(done, total):
            updates.append((done, total))
            if done == 1:
                raise RuntimeError("progress consumer failed")

        with self.assertRaisesRegex(RuntimeError, "progress consumer failed"):
            self.evaluator().evaluate_rankings_report(
                provider, data, score_metrics=(AUC(),), progress=progress
            )
        self.assertEqual(updates, [(0, 2), (1, 2)])
        self.assertEqual([user for user, _ in provider.calls], [0])

    def test_reusing_evaluator_does_not_leak_previous_report_state(self):
        evaluator = self.evaluator()
        data = make_report_context()
        first = evaluator.evaluate_rankings_report(
            ReportScoreProvider(data), data,
            score_metrics=(AUC(),), cohort_spec=CohortSpec(),
        )
        plain = evaluator.evaluate_rankings_report(ReportScoreProvider(data), data)
        self.assertEqual(first.ranking_result.per_user, plain.ranking_result.per_user)
        self.assertEqual(plain.score_values, ())
        self.assertEqual(plain.score_summaries, ())
        self.assertEqual(plain.cohort_members, ())
        self.assertEqual(plain.cohort_summaries, ())
        self.assertNotIn("AUC", {definition.name for definition in plain.metric_definitions})
        self.assertEqual(dict(plain.metadata["defined_user_fingerprints"]), {})

        skipped_data = make_report_context(counts={0: 0, 1: 0})
        skipped = evaluator.evaluate_rankings_report(
            ReportScoreProvider(skipped_data), skipped_data,
            score_metrics=(AUC(),), cohort_spec=CohortSpec(),
        )
        self.assertEqual(skipped.ranking_result.per_user, ())
        self.assertEqual(skipped.score_values, ())
        self.assertIsNone(skipped.score_summaries[0].value)
        self.assertEqual(skipped.score_summaries[0].num_defined_users, 0)
        self.assertEqual([group.num_users for group in skipped.cohort_summaries], [0, 0, 0])
        # Previously returned reports remain valid snapshots of their own run.
        self.assertEqual(len(first.ranking_result.per_user), 2)
        self.assertEqual(first.score_summaries[0].num_defined_users, 2)
        self.assertEqual(sum(group.num_users for group in first.cohort_summaries), 2)

    def test_score_metrics_keep_independent_coverage_denominators(self):
        class ConstantScore(BaseScoreMetric):
            definition_version = "constant_score_test/1"

            @property
            def name(self):
                return "ConstantScore"

            def compute(self, ground_truth, candidate_ids, scores):
                return ScoreMetricObservation(0.25)

        data = make_report_context(
            seen={user: frozenset({0}) for user in range(3)},
            truth={0: frozenset(), 1: frozenset(range(1, 6)), 2: frozenset({2})},
        )
        report = self.evaluator(empty_ground_truth_policy="zero").evaluate_rankings_report(
            ReportScoreProvider(data, lambda user, ids: np.zeros(len(ids))),
            data,
            score_metrics=(AUC(), ConstantScore()),
            cohort_spec=CohortSpec(),
        )
        summaries = {summary.metric_name: summary for summary in report.score_summaries}
        auc = summaries["AUC"]
        constant = summaries["ConstantScore"]
        self.assertEqual((auc.value, auc.num_defined_users, auc.num_undefined_users), (0.5, 1, 2))
        self.assertEqual(
            (constant.value, constant.num_defined_users, constant.num_undefined_users),
            (0.25, 3, 0),
        )
        self.assertEqual(dict(constant.undefined_reasons), {})
        self.assertEqual(
            report.metadata["defined_user_fingerprints"]["AUC"], canonical_sha256((2,))
        )
        self.assertEqual(
            report.metadata["defined_user_fingerprints"]["ConstantScore"],
            canonical_sha256((0, 1, 2)),
        )
        group = report.cohort_summaries[0]
        self.assertEqual(group.num_users, 3)
        self.assertEqual(
            {metric.metric_name: metric for metric in group.metrics if metric.metric_name in summaries},
            summaries,
        )


if __name__ == "__main__":
    unittest.main()
