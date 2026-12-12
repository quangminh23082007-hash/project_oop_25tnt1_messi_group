"""Score-based metrics for Contracts Extension v2.1.

AUC uses every candidate score supplied by the evaluator. Candidate negatives
are the complement of held-out positives, including unobserved items. This is
ranking AUC, not a claim that every such item is a verified negative preference.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from fractions import Fraction
from numbers import Integral, Rational, Real

import numpy as np

from src.contracts.exceptions import DataValidationError
from src.contracts.extensions import ScoreMetricObservation
from src.contracts.interfaces import BaseScoreMetric


__all__ = ["AUC"]


def _reject_missing_mask(values: object, label: str) -> None:
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise DataValidationError(f"{label} must not contain masked/missing values.")


def _item_id(value: object, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise DataValidationError(f"{label} must contain integer item IDs, excluding bool.")
    if value < 0:
        raise DataValidationError(f"{label} must contain nonnegative item IDs.")
    return int(value)


def _ordered_values(values: object, label: str) -> tuple:
    _reject_missing_mask(values, label)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise DataValidationError(f"{label} must be one-dimensional.")
        return tuple(values)
    if (isinstance(values, (str, bytes, bytearray, Mapping, Set))
            or not isinstance(values, Sequence)):
        raise DataValidationError(f"{label} must be an ordered sequence.")
    return tuple(values)


def _exact_score_key(value: object) -> int | Fraction:
    """Avoid false ties from casting large integers/mixed scalars to float64."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError("Scores must be finite real numbers, excluding bool.")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Rational):
        return Fraction(value.numerator, value.denominator)
    as_ratio = getattr(value, 'as_integer_ratio', None)
    if not callable(as_ratio):
        raise DataValidationError("Score scalars must support exact real-number ordering.")
    try:
        numerator, denominator = as_ratio()
        if (isinstance(numerator, (bool, np.bool_))
                or isinstance(denominator, (bool, np.bool_))
                or not isinstance(numerator, Integral)
                or not isinstance(denominator, Integral)):
            raise ValueError('invalid exact score ratio')
        return Fraction(int(numerator), int(denominator))
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise DataValidationError("Scores must be finite real numbers.") from error


def _score_keys(scores: object, count: int) -> np.ndarray:
    # Standard model output takes the fast numeric-array path. Preserve its
    # dtype: float64 conversion would merge distinct int64/longdouble scores.
    _reject_missing_mask(scores, 'scores')
    if isinstance(scores, np.ndarray) and scores.dtype.kind in 'fiu':
        if scores.ndim != 1 or scores.shape != (count,):
            raise DataValidationError("Scores must have one value per candidate, in candidate order.")
        plain = np.array(scores, copy=True, subok=False)
        if not np.isfinite(plain).all():
            raise DataValidationError("Scores must be finite.")
        return plain

    values = _ordered_values(scores, 'scores')
    if len(values) != count:
        raise DataValidationError("Scores must have one value per candidate, in candidate order.")

    if isinstance(scores, np.ndarray) and scores.dtype.kind not in 'Ofiu':
        raise DataValidationError("Scores must be a real numeric vector.")

    # Floating-only sequences promote to the widest floating dtype without
    # mixing integer coercion into comparisons. Object/mixed inputs use exact
    # rational keys so NumPy scalar comparison cannot create artificial ties.
    if values and all(isinstance(v, (float, np.floating)) for v in values):
        array = np.asarray(values)
        if array.dtype.kind == 'f':
            if not np.isfinite(array).all():
                raise DataValidationError("Scores must be finite.")
            return array
    keys = [_exact_score_key(value) for value in values]
    return np.asarray(keys, dtype=object)


def _twice_wins(positive_counts: np.ndarray, negative_counts: np.ndarray) -> int:
    # Each prefix count is bounded by the number of candidates, not the number
    # of pairs. Convert to Python int BEFORE multiplying, preventing int64
    # overflow in pair counts. Iterate only groups containing a positive.
    negatives_before = np.cumsum(negative_counts, dtype=np.int64) - negative_counts
    result = 0
    for index in np.flatnonzero(positive_counts):
        positive = int(positive_counts[index])
        negative = int(negative_counts[index])
        before = int(negatives_before[index])
        result += positive * (2 * before + negative)
    return result


class AUC(BaseScoreMetric):
    """Exact catalog-complement AUC; equal scores receive one-half credit.

    Inputs must cover the same complete candidate set used for top-K ranking.
    This class validates their local structure, but the evaluator owns history
    exclusion, mapping checks and proof that no candidates were omitted.
    """

    @property
    def name(self) -> str:
        return 'AUC'

    @property
    def definition_version(self) -> str:
        return 'auc_catalog_complement/1'

    def compute(
        self,
        ground_truth: frozenset[int],
        candidate_ids: Sequence[int],
        scores: Sequence[float],
    ) -> ScoreMetricObservation:
        if not isinstance(ground_truth, frozenset):
            raise DataValidationError("ground_truth must be a frozenset of item IDs.")
        relevant = frozenset(_item_id(value, 'ground_truth') for value in ground_truth)
        candidates = tuple(_item_id(value, 'candidate_ids')
                           for value in _ordered_values(candidate_ids, 'candidate_ids'))
        candidate_set = set(candidates)
        if len(candidate_set) != len(candidates):
            raise DataValidationError("candidate_ids must not contain duplicate IDs.")
        keys = _score_keys(scores, len(candidates))
        if not relevant.issubset(candidate_set):
            raise DataValidationError("Every ground-truth positive must belong to candidate_ids.")

        # Validate all inputs before declaring a mathematically undefined AUC.
        positive_count = len(relevant)
        negative_count = len(candidates) - positive_count
        if positive_count == 0:
            return ScoreMetricObservation(None, 'no_positive')
        if negative_count == 0:
            return ScoreMetricObservation(None, 'no_negative')

        labels = np.fromiter((item in relevant for item in candidates),
                             dtype=np.int64, count=len(candidates))
        order = np.argsort(keys, kind='mergesort')
        ordered_scores = keys[order]
        ordered_labels = labels[order]
        starts = np.concatenate((
            np.array([0], dtype=np.intp),
            np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1,
        ))
        sizes = np.diff(np.concatenate((starts, np.array([len(candidates)], dtype=np.intp))))
        positives = np.add.reduceat(ordered_labels, starts)
        negatives = sizes - positives
        numerator = _twice_wins(positives, negatives)
        denominator = 2 * positive_count * negative_count
        return ScoreMetricObservation(numerator / denominator)
