"""Unit tests for exact catalog-complement AUC.

These small fixtures verify metric behavior. Their scores are not experimental
results for the project's trained recommendation models.
"""

import unittest
from fractions import Fraction

import numpy as np

from src.contracts.exceptions import DataValidationError
from src.contracts.extensions import ScoreMetricObservation
from src.contracts.interfaces import BaseMetric, BaseScoreMetric
from src.evaluation import AUC as ExportedAUC
from src.evaluation.score_metrics import AUC, _twice_wins


class AUCTests(unittest.TestCase):
    def setUp(self):
        self.metric = AUC()

    def assert_auc(self, positives, candidates, scores, expected):
        observation = self.metric.compute(positives, candidates, scores)
        self.assertIsInstance(observation, ScoreMetricObservation)
        self.assertIsNone(observation.undefined_reason)
        self.assertAlmostEqual(observation.value, expected, places=15)
        self.assertGreaterEqual(observation.value, 0.0)
        self.assertLessEqual(observation.value, 1.0)
        return observation

    def test_public_identity_and_no_top_k_parameter(self):
        self.assertIs(ExportedAUC, AUC)
        self.assertIsInstance(self.metric, BaseScoreMetric)
        self.assertNotIsInstance(self.metric, BaseMetric)
        self.assertEqual(self.metric.name, "AUC")
        self.assertEqual(self.metric.definition_version, "auc_catalog_complement/1")
        self.assertFalse(hasattr(self.metric, "k"))
        with self.assertRaises(TypeError):
            AUC(k=10)
        with self.assertRaises(TypeError):
            AUC(10)

    def test_perfect_and_reversed_orderings(self):
        positives = frozenset({1, 3})
        candidates = [1, 2, 3, 4]
        self.assert_auc(positives, candidates, [4.0, 2.0, 3.0, 1.0], 1.0)
        self.assert_auc(positives, candidates, [1.0, 3.0, 2.0, 4.0], 0.0)

    def test_partial_wins_use_all_positive_negative_pairs(self):
        # Positives score 0 and 2; negatives score 3 and 1: one win in four pairs.
        self.assert_auc(
            frozenset({100, 42}), [100, 3, 42, 7], [0.0, 3.0, 2.0, 1.0], 0.25
        )

    def test_exact_ties_receive_half_credit(self):
        self.assert_auc(frozenset({2}), [1, 2, 3], [0.5, 0.5, 0.1], 0.75)
        self.assert_auc(frozenset({2}), [1, 2, 3], [0.5, 0.5, 0.5], 0.5)
        self.assert_auc(frozenset({1}), [1, 2], [-0.0, 0.0], 0.5)

    def test_tied_block_with_multiple_positive_and_negative_items(self):
        # Scores 1 and 2 versus 0 and 1 yield 3 wins and one tie, or 3.5/4.
        self.assert_auc(
            frozenset({10, 30}), [40, 10, 20, 30], [0, 1, 1, 2], 0.875
        )

    def test_negative_scores_and_positive_affine_transform(self):
        positives = frozenset({1, 3})
        candidates = [1, 2, 3, 4]
        scores = [-3, -2, -1, -4]
        self.assert_auc(positives, candidates, scores, 0.75)
        self.assert_auc(positives, candidates, [3 * value + 7 for value in scores], 0.75)

    def test_every_supplied_candidate_contributes_to_the_complement(self):
        self.assert_auc(frozenset({2}), [2, 5], [0.5, 0.1], 1.0)
        self.assert_auc(frozenset({2}), [2, 5, 9], [0.5, 0.1, 0.9], 0.5)

    def test_candidate_ids_and_scores_stay_aligned_under_permutation(self):
        positives = frozenset({100, 42})
        ids = [100, 3, 42, 7]
        scores = [0.0, 3.0, 2.0, 1.0]
        for order in ((0, 1, 2, 3), (3, 1, 0, 2), (2, 0, 3, 1)):
            with self.subTest(order=order):
                self.assert_auc(
                    positives,
                    [ids[index] for index in order],
                    [scores[index] for index in order],
                    0.25,
                )

    def test_swapping_positive_and_negative_labels_complements_auc(self):
        candidates = [10, 20, 30, 40, 50]
        positives = frozenset({10, 40})
        negatives = frozenset(set(candidates) - positives)
        scores = [-2, -2, 1, 3, 0]
        forward = self.metric.compute(positives, candidates, scores)
        reverse = self.metric.compute(negatives, candidates, scores)
        self.assertAlmostEqual(forward.value + reverse.value, 1.0)

    def test_undefined_auc_reports_reason_without_fabricating_zero(self):
        cases = (
            (frozenset(), [1, 2], [0.0, 1.0], "no_positive"),
            (frozenset({1, 2}), [1, 2], [0.0, 1.0], "no_negative"),
            (frozenset(), [], [], "no_positive"),
        )
        for positives, candidates, scores, reason in cases:
            with self.subTest(reason=reason, candidates=candidates):
                observation = self.metric.compute(positives, candidates, scores)
                self.assertIsInstance(observation, ScoreMetricObservation)
                self.assertIsNone(observation.value)
                self.assertEqual(observation.undefined_reason, reason)

    def test_reusing_metric_does_not_keep_previous_observation(self):
        perfect = self.assert_auc(frozenset({1}), [1, 2], [2, 1], 1.0)
        undefined = self.metric.compute(frozenset(), [1, 2], [2, 1])
        self.assertIsNone(undefined.value)
        self.assertEqual(undefined.undefined_reason, "no_positive")
        self.assert_auc(frozenset({1}), [1, 2], [1, 2], 0.0)
        self.assertEqual(perfect.value, 1.0)
        self.assertIsNone(perfect.undefined_reason)

    def test_matches_independent_pairwise_reference_on_seeded_cases(self):
        # The reference enumerates pairs, independently of the metric's sorted
        # score-group implementation. Keep the fixture small and deterministic.
        rng = np.random.default_rng(42)
        for trial in range(150):
            count = int(rng.integers(0, 24))
            ids = list(range(100, 100 + count))
            values = [int(value) for value in rng.integers(-3, 4, size=count)]
            positives = frozenset(item for item in ids if rng.integers(0, 2))
            scores = np.asarray(values, dtype=np.int64) if trial % 2 else values
            observation = self.metric.compute(positives, ids, scores)
            with self.subTest(trial=trial):
                if not positives:
                    self.assertEqual(observation, ScoreMetricObservation(None, "no_positive"))
                elif len(positives) == count:
                    self.assertEqual(observation, ScoreMetricObservation(None, "no_negative"))
                else:
                    by_id = dict(zip(ids, values))
                    negatives = set(ids) - positives
                    wins = sum(
                        1.0 if by_id[positive] > by_id[negative]
                        else 0.5 if by_id[positive] == by_id[negative]
                        else 0.0
                        for positive in positives
                        for negative in negatives
                    )
                    expected = wins / (len(positives) * len(negatives))
                    self.assertAlmostEqual(observation.value, expected, places=15)
                    self.assertIsNone(observation.undefined_reason)

                order = rng.permutation(count)
                shuffled = self.metric.compute(
                    positives,
                    [ids[index] for index in order],
                    [values[index] for index in order],
                )
                self.assertEqual(observation, shuffled)


class AUCValidationTests(unittest.TestCase):
    def setUp(self):
        self.metric = AUC()

    def test_ground_truth_must_be_frozenset_with_valid_ids(self):
        invalid = (
            {1}, [1], (1,), iter([1]), "1", None,
            frozenset({True}), frozenset({np.bool_(True)}),
            frozenset({-1}), frozenset({1.0}), frozenset({"1"}),
        )
        for positives in invalid:
            with self.subTest(positives=positives):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(positives, [1, 2], [1.0, 0.0])

    def test_all_positives_must_belong_to_candidates(self):
        with self.assertRaises(DataValidationError):
            self.metric.compute(frozenset({1, 9}), [1, 2], [1.0, 0.0])
        with self.assertRaises(DataValidationError):
            self.metric.compute(frozenset({1}), [], [])

    def test_candidate_ids_must_be_unique_nonnegative_integers(self):
        invalid = (
            [1, 1], [True, 2], [np.bool_(True), 2],
            [-1, 2], [1.0, 2.0], ["1", "2"], [None, 2],
        )
        for candidates in invalid:
            with self.subTest(candidates=candidates):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset(), candidates, [1.0, 0.0])

    def test_candidate_container_must_be_ordered_and_one_dimensional(self):
        invalid = (
            {1, 2}, frozenset({1, 2}), {1: "a", 2: "b"},
            "12", b"12", bytearray(b"12"), iter([1, 2]), None,
            np.array(1), np.array([[1, 2]]),
        )
        for candidates in invalid:
            with self.subTest(container=type(candidates).__name__):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset(), candidates, [1.0, 0.0])

    def test_score_count_must_match_candidate_count(self):
        for scores in ([], [1.0], [1.0, 0.0, -1.0], np.array([1.0])):
            with self.subTest(scores=scores):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset({1}), [1, 2], scores)

    def test_scores_must_be_ordered_and_one_dimensional(self):
        invalid = (
            {1.0, 0.0}, {1: 1.0, 2: 0.0},
            "10", b"10", bytearray(b"10"),
            (value for value in [1.0, 0.0]), None,
            np.array(1.0), np.array([[1.0, 0.0]]),
        )
        for scores in invalid:
            with self.subTest(container=type(scores).__name__):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset({1}), [1, 2], scores)

    def test_non_real_boolean_and_nonfinite_scores_are_rejected(self):
        invalid = (
            True, np.bool_(False), "1", None, complex(1, 0),
            float("nan"), float("inf"), -float("inf"),
        )
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset({1}), [1, 2], [value, 0.0])

    def test_non_real_numpy_dtypes_are_rejected(self):
        invalid = (
            np.array([True, False]),
            np.array([1, 0], dtype=np.complex128),
            np.array(["1", "0"]),
            np.array([1, 0], dtype="timedelta64[D]"),
            np.array([True, 0.0], dtype=object),
        )
        for scores in invalid:
            with self.subTest(dtype=scores.dtype):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset({1}), [1, 2], scores)

    def test_masks_do_not_hide_missing_or_nonfinite_values(self):
        invalid_scores = (
            np.ma.array([2.0, 1.0], mask=[True, False]),
            np.ma.array([np.nan, 1.0], mask=[True, False]),
            np.ma.array([np.nan, 1.0], mask=False),
        )
        for scores in invalid_scores:
            with self.subTest(scores=scores):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset({0}), [0, 1], scores)
        with self.assertRaises(DataValidationError):
            self.metric.compute(
                frozenset(), np.ma.array([0, 1], mask=[True, False]), [2.0, 1.0]
            )

    def test_unmasked_arrays_are_accepted(self):
        observation = self.metric.compute(
            frozenset({0}),
            np.ma.array([0, 1], mask=False),
            np.ma.array([2.0, 1.0], mask=False),
        )
        self.assertEqual(observation, ScoreMetricObservation(1.0))

    def test_all_inputs_are_validated_before_declaring_auc_undefined(self):
        # Both no-positive and no-negative cases still require valid scores.
        for positives in (frozenset(), frozenset({1})):
            for scores in ([], [float("nan")], [True], [complex(1, 0)], "1"):
                with self.subTest(positives=positives, scores=scores):
                    with self.assertRaises(DataValidationError):
                        self.metric.compute(positives, [1], scores)
        with self.assertRaises(DataValidationError):
            self.metric.compute(frozenset(), [1, 1], [1.0, 0.0])
        for dtype in (complex, bool, "U1"):
            with self.subTest(empty_dtype=dtype):
                with self.assertRaises(DataValidationError):
                    self.metric.compute(frozenset(), [], np.array([], dtype=dtype))


class AUCPrecisionTests(unittest.TestCase):
    def assert_perfect(self, scores, candidates=(1, 2), positive=1):
        observation = AUC().compute(frozenset({positive}), candidates, scores)
        self.assertEqual(observation, ScoreMetricObservation(1.0))

    def test_adjacent_int64_values_above_float64_exact_range(self):
        self.assert_perfect(np.array([2**53 + 1, 2**53], dtype=np.int64))

    def test_uint64_maximum_values_preserve_their_order(self):
        self.assert_perfect(np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64))

    def test_adjacent_signed_minimum_values_preserve_their_order(self):
        self.assert_perfect(np.array([-2**63 + 1, -2**63], dtype=np.int64))

    def test_mixed_numpy_integer_and_float_do_not_create_false_ties(self):
        self.assert_perfect([np.int64(2**53 + 1), np.float64(2**53)])
        self.assert_perfect(np.array([np.int64(2**53 + 1), np.float64(2**53)], dtype=object))
        self.assert_perfect([np.uint64(2**63 + 1), np.int64(2**63 - 1)])

    def test_large_python_integers_and_ids_are_not_cast_to_float(self):
        large = 10**400
        self.assert_perfect([large + 1, large], candidates=(large, large + 1), positive=large)

    def test_fraction_scores_preserve_exact_comparisons_and_ties(self):
        scores = [Fraction(1, 3), Fraction(1, 3), Fraction(1, 4)]
        self.assertEqual(
            AUC().compute(frozenset({2}), [1, 2, 3], scores), ScoreMetricObservation(0.75)
        )
        self.assert_perfect([Fraction(2**53 + 1), 2**53])

    def test_adjacent_floating_values_are_not_merged_into_approximate_ties(self):
        for kind in (np.float32, np.float64, np.longdouble):
            low = kind(1.0)
            high = np.nextafter(low, kind(2.0))
            for scores in (np.array([high, low], dtype=kind), [high, low], [high, 1.0]):
                with self.subTest(kind=kind.__name__, container=type(scores).__name__):
                    self.assert_perfect(scores)

    def test_numpy_ids_and_readonly_noncontiguous_inputs_are_preserved(self):
        candidate_base = np.array([40, -1, 10, -1, 20, -1, 30, -1], dtype=np.int64)
        score_base = np.array([0.0, np.nan, 1.0, np.nan, 1.0, np.nan, 2.0, np.nan])
        original_candidates = candidate_base.copy()
        original_scores = score_base.copy()
        candidates = candidate_base[::2]
        scores = score_base[::2]
        candidates.flags.writeable = False
        scores.flags.writeable = False
        observation = AUC().compute(
            frozenset({np.int64(10), np.int64(30)}), candidates, scores
        )
        self.assertEqual(observation, ScoreMetricObservation(0.875))
        np.testing.assert_array_equal(candidate_base, original_candidates)
        np.testing.assert_array_equal(score_base, original_scores)
        self.assertFalse(candidates.flags.writeable)
        self.assertFalse(scores.flags.writeable)
        self.assertEqual(candidates.dtype, np.dtype(np.int64))

    def test_pair_count_arithmetic_does_not_overflow_int64(self):
        # Exercise the accumulator directly: allocating billions of candidates
        # would make this numerical-overflow regression unsuitable for a unit test.
        count = 2**32
        result = _twice_wins(
            np.array([0, count], dtype=np.int64),
            np.array([count, 0], dtype=np.int64),
        )
        self.assertIs(type(result), int)
        self.assertEqual(result, 2 * count * count)
        tied = _twice_wins(
            np.array([count], dtype=np.int64), np.array([count], dtype=np.int64)
        )
        self.assertIs(type(tied), int)
        self.assertEqual(tied, count * count)


if __name__ == "__main__":
    unittest.main()
