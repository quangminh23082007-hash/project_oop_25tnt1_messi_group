"""Cornac MostPop benchmark adapter for native and original legacy datasets.

Fit Cornac on distinct positive TRAIN pairs, validate its returned mapping and
scores, then cache the complete original-item score vector. Inference only
gathers from this cache: it does not fit, filter history or query Cornac again.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from fractions import Fraction
from importlib import import_module
from numbers import Integral, Real
from time import perf_counter

import numpy as np

from src.contracts.dto import Interaction, ScoredItem
from src.contracts.exceptions import (
    ConfigurationError,
    DataValidationError,
    EmptyDatasetError,
    InvalidParameterError,
    ModelNotFittedError,
    TrainingError,
)
from src.contracts.interfaces import BaseRecommender, InteractionDataset, checked_indices
from src.contracts.extensions import ModelCapabilities, to_jsonable
from src.evaluation.protocol import validate_interactions


__all__ = ["CornacMostPopAdapter"]


def _load_cornac():
    try:
        return import_module("cornac")
    except ImportError as error:
        raise ImportError(
            "Cornac is required for this benchmark. Install it in the project "
            "environment with: python -m pip install cornac"
        ) from error


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise DataValidationError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"{name} must be a nonempty string.")
    return value


def _cornac_mapping(
    values: object,
    expected_ids: set[str],
    name: str,
) -> dict[str, int]:
    if not isinstance(values, Mapping) or set(values) != expected_ids:
        raise DataValidationError(f"Cornac {name} does not match the positive train IDs.")

    normalized = {
        raw_id: _integer(index, f"Cornac {name} index")
        for raw_id, index in values.items()
    }

    if set(normalized.values()) != set(range(len(normalized))):
        raise DataValidationError(f"Cornac {name} must contain unique contiguous indices.")
    return normalized


def _cornac_scores(raw_scores: object, count: int) -> np.ndarray:
    if np.ma.isMaskedArray(raw_scores) and np.any(np.ma.getmaskarray(raw_scores)):
        raise DataValidationError("Cornac scores must not contain masked/missing values.")
    if isinstance(raw_scores, (str, bytes, bytearray, Mapping, Set)):
        raise DataValidationError("Cornac must return scores in item-mapping order.")
    if isinstance(raw_scores, np.ndarray):
        if raw_scores.ndim != 1 or raw_scores.shape != (count,):
            raise DataValidationError("Cornac score count/shape does not match its item mapping.")
        if raw_scores.dtype.kind in "fiu":
            scores = np.array(raw_scores, copy=True, subok=False)
            if not np.isfinite(scores).all() or (scores < 0).any():
                raise DataValidationError("MostPop scores must be finite and nonnegative.")
            return scores
        if raw_scores.dtype.kind != "O":
            raise DataValidationError("Cornac scores must be real numbers without bool.")

    try:
        values = tuple(raw_scores)
    except TypeError as error:
        raise DataValidationError("Cornac scores must be an ordered iterable.") from error

    if len(values) != count:
        raise DataValidationError("Cornac score count does not match its item mapping.")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in values):
        raise DataValidationError("Cornac scores must be real numbers without bool.")

    # Homogeneous arrays preserve int64/uint64 and floating precision. For a
    # mixed scalar sequence, use exact rational comparisons instead of merging
    # distinct large integers into a float64 tie.
    try:
        if all(isinstance(value, Integral) for value in values):
            integers = tuple(int(value) for value in values)
            scores = np.asarray(integers)
            if scores.dtype.kind not in "iuO":
                # NumPy may infer float64 for a signed/unsigned boundary mix.
                # Rebuild from the original integers, never the rounded array.
                scores = np.asarray(integers, dtype=object)
        elif all(isinstance(value, (float, np.floating)) for value in values):
            scores = np.asarray(values)
        else:
            keys = []
            for value in values:
                if isinstance(value, Integral):
                    keys.append(int(value))
                else:
                    numerator, denominator = value.as_integer_ratio()
                    keys.append(Fraction(int(numerator), int(denominator)))
            scores = np.asarray(keys, dtype=object)
    except (AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise DataValidationError("Cornac scores must be finite real numbers.") from error

    if ((scores.dtype.kind != "O" and not np.isfinite(scores).all())
            or (scores < 0).any()):
        raise DataValidationError("MostPop scores must be finite and nonnegative.")
    return scores.copy()


def _score_indices(item_ids, num_items):
    if isinstance(item_ids, (str, bytes, bytearray, Mapping, Set)):
        raise InvalidParameterError("item_ids must be an ordered sequence of internal indices.")
    if np.ma.isMaskedArray(item_ids) and np.any(np.ma.getmaskarray(item_ids)):
        raise InvalidParameterError("item_ids must not contain masked/missing indices.")
    return checked_indices(item_ids, num_items)


def _top_positions(scores, top_k):
    # Input candidates are in ascending original item-index order. Preserve
    # that tie order without negating unsigned or minimum signed integers.
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.concatenate((np.array([0], dtype=np.intp),
                             np.flatnonzero(ordered[1:] != ordered[:-1]) + 1))
    ends = np.concatenate((starts[1:], np.array([len(scores)], dtype=np.intp)))
    wanted = min(top_k, len(scores))
    positions = []
    for lo, hi in zip(starts[::-1], ends[::-1]):
        positions.extend(order[lo:hi][:wanted - len(positions)].tolist())
        if len(positions) == wanted:
            break
    return positions


def _legacy_mapping(dataset, prepared, users, items):
    if (_integer(getattr(dataset, "num_users", None), "Cornac num_users", 1) != prepared.num_users
            or _integer(getattr(dataset, "num_items", None), "Cornac num_items", 1) != prepared.num_items):
        raise DataValidationError("Cornac dataset dimensions changed the original mapping.")
    actual_users = _cornac_mapping(getattr(dataset, "uid_map", None), set(users), "uid_map")
    actual_items = _cornac_mapping(getattr(dataset, "iid_map", None), set(items), "iid_map")
    if actual_users != users or actual_items != items:
        raise DataValidationError("Cornac changed the original legacy ID order.")


class CornacMostPopAdapter(BaseRecommender):
    model_kind = "cornac_most_pop"
    supports_callback = False

    def __init__(
        self,
        name: str = "CornacMostPop",
        positive_threshold: float = 1.0,
        seed: int = 42,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("name must be a nonempty string.")
        if (
            isinstance(positive_threshold, bool)
            or not isinstance(positive_threshold, Real)
            or positive_threshold != 1.0
        ):
            raise ConfigurationError("positive_threshold must be 1.0 for binary feedback.")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, Integral)
            or not 0 <= seed <= 2**32 - 1
        ):
            raise ConfigurationError("seed must be an integer between 0 and 2**32 - 1.")

        super().__init__(name.strip())
        self._seed = int(seed)
        self._invalidate()

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def positive_threshold(self) -> float:
        return 1.0

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            can_fit=True, can_score_items=True, can_rank_items=True,
            can_score_global=True, requires_item_features=False,
        )

    def _invalidate(self) -> None:
        self._is_fitted = False
        self._num_users = 0
        self._num_items = 0
        self._mapping_fingerprint = None
        self._train_fingerprint = None
        self._model = None
        self._user_map: dict[str, int] = {}
        self._item_map: dict[str, int] = {}
        self._global_scores: np.ndarray | None = None
        self.data_fingerprint = None
        self.fit_seconds = 0.0
        self.load_seconds = 0.0
        self._cornac_version = None
        self.fit_performed = False
        self._fit_boundary = None

    def fit_legacy(self, prepared) -> CornacMostPopAdapter:
        from .legacy_adapter import LegacyPrepared

        self._invalidate()
        started = perf_counter()
        try:
            if not isinstance(prepared, LegacyPrepared):
                raise DataValidationError("fit_legacy requires verified original prepared data.")
            positives = prepared.train
            if not len(positives):
                raise EmptyDatasetError("Cornac MostPop requires positive train interactions.")
            cornac = _load_cornac()
            user_map = {raw_id: index for index, raw_id in enumerate(prepared.user_ids)}
            item_map = {raw_id: index for index, raw_id in enumerate(prepared.item_ids)}
            dataset = cornac.data.Dataset(
                num_users=prepared.num_users,
                num_items=prepared.num_items,
                uid_map=user_map.copy(),
                iid_map=item_map.copy(),
                uir_tuple=(positives[:, 0], positives[:, 1], np.ones(len(positives), dtype=float)),
                seed=self.seed,
            )
            _legacy_mapping(dataset, prepared, user_map, item_map)
            model = cornac.models.MostPop(name=self.name)
            model.fit(dataset)
            _legacy_mapping(dataset, prepared, user_map, item_map)
            scores = _cornac_scores(model.score(int(positives[0, 0])), prepared.num_items)
            scores.flags.writeable = False
            self._model = model
            self._user_map = user_map
            self._item_map = item_map
            self._global_scores = scores
            self._num_users = prepared.num_users
            self._num_items = prepared.num_items
            self.data_fingerprint = prepared.data_fingerprint
            self.fit_seconds = perf_counter() - started
            self._cornac_version = getattr(cornac, "__version__", None)
            self.fit_performed = True
            self._fit_boundary = "legacy_benchmark"
            self._is_fitted = True
            return self
        except BaseException as error:
            self._invalidate()
            if isinstance(error, (ConfigurationError, DataValidationError, ImportError)):
                raise
            if isinstance(error, Exception):
                raise TrainingError(f"Cornac MostPop training failed: {error}") from error
            raise

    def rank_items(self, user_id, *, top_k, seen_items):
        from .legacy_adapter import _seen_indices

        if not self.is_fitted or self._global_scores is None:
            raise ModelNotFittedError("Call fit or fit_legacy before rank_items.")
        self._check_user(user_id)
        top_k = _integer(top_k, "top_k", 1)
        seen = _seen_indices(seen_items, self.num_items)
        mask = np.ones(self.num_items, dtype=bool)
        if seen:
            mask[np.fromiter(seen, dtype=np.int64, count=len(seen))] = False
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return ()
        scores = self.score_global(candidates)
        order = _top_positions(scores, top_k)
        return tuple(ScoredItem(
            int(candidates[index]),
            scores[index].item() if isinstance(scores[index], np.generic) else scores[index],
        ) for index in order)

    def metadata(self):
        return {"name": self.name, "class": "cornac.models.MostPop", "config": self.config(),
                "cornac_version": self._cornac_version, "data_fingerprint": self.data_fingerprint,
                "identity_profile": ("legacy_prepared" if self._fit_boundary == "legacy_benchmark" else
                                     "native_dataset_v1" if self._fit_boundary == "native_benchmark" else None),
                "mapping_fingerprint": self.mapping_fingerprint, "train_fingerprint": self.train_fingerprint,
                "num_users": self.num_users, "num_items": self.num_items,
                "fit_seconds": self.fit_seconds if self.fit_performed else None,
                "load_seconds": self.load_seconds, "fit_performed": self.fit_performed,
                "fit_boundary": self._fit_boundary, "capabilities": to_jsonable(self.capabilities),
                "score_source": "cornac.models.MostPop.score" if self.is_fitted else None,
                "score_dtype": str(self._global_scores.dtype) if self._global_scores is not None else None,
                "score_policy": "distinct_positive_train_users_per_item",
                "zero_train_item_policy": "zero_popularity",
                "training_feedback": "distinct positive original TRAIN pairs"}

    def fit(
        self,
        train_dataset: InteractionDataset,
        *,
        validation_score=None,
        item_features=None,
        verbose: bool = False,
    ) -> CornacMostPopAdapter:
        self._invalidate()
        started = perf_counter()

        try:
            if validation_score is not None:
                raise ConfigurationError("Cornac MostPop does not support early stopping.")
            if item_features is not None:
                raise ConfigurationError("Cornac MostPop does not use item_features.")
            if not isinstance(verbose, bool):
                raise ConfigurationError("verbose must be a boolean.")

            interactions = self._training_rows(train_dataset)
            positives = sorted(
                (
                    (int(record.user_id), int(record.item_id))
                    for record in interactions
                    if record.rating == 1.0
                )
            )
            if not positives:
                raise EmptyDatasetError("Cornac MostPop requires positive train interactions.")

            rows = [(str(user_id), str(item_id), 1.0) for user_id, item_id in positives]

            cornac = _load_cornac()
            cornac_dataset = cornac.data.Dataset.from_uir(rows, seed=self.seed)
            model = cornac.models.MostPop(name=self.name)
            model.fit(cornac_dataset)

            user_map = _cornac_mapping(
                cornac_dataset.uid_map,
                {user_id for user_id, _, _ in rows},
                "uid_map",
            )
            item_map = _cornac_mapping(
                cornac_dataset.iid_map,
                {item_id for _, item_id, _ in rows},
                "iid_map",
            )
            if (_integer(getattr(cornac_dataset, "num_users", None), "Cornac num_users", 1) != len(user_map)
                    or _integer(getattr(cornac_dataset, "num_items", None), "Cornac num_items", 1) != len(item_map)):
                raise DataValidationError("Cornac dataset dimensions do not match its validated positive-train mapping.")

            reference_user = min(user_map.values())
            known_scores = _cornac_scores(model.score(reference_user), len(item_map))
            global_scores = np.zeros(int(train_dataset.num_items), dtype=known_scores.dtype)

            for item_id, cornac_index in item_map.items():
                global_scores[int(item_id)] = known_scores[cornac_index]

            global_scores.flags.writeable = False

            self._model = model
            self._user_map = user_map
            self._item_map = item_map
            self._global_scores = global_scores
            self._num_users = int(train_dataset.num_users)
            self._num_items = int(train_dataset.num_items)
            self._mapping_fingerprint = train_dataset.mapping_fingerprint
            self._train_fingerprint = train_dataset.fingerprint
            self.fit_seconds = perf_counter() - started
            self._cornac_version = getattr(cornac, "__version__", None)
            self.fit_performed = True
            self._fit_boundary = "native_benchmark"
            self._is_fitted = True
            return self

        except BaseException as error:
            self._invalidate()
            if isinstance(error, (ConfigurationError, DataValidationError, ImportError)):
                raise
            if isinstance(error, Exception):
                raise TrainingError(f"Cornac MostPop training failed: {error}") from error
            raise

    def score_items(
        self,
        user_id: int,
        item_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        self._check_fitted()
        self._check_user(user_id)
        return self.score_global(item_ids)

    def score_global(self, item_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return cached global scores in exact candidate order, without filtering."""
        if not self.is_fitted or self._global_scores is None:
            raise ModelNotFittedError("Call fit or fit_legacy before scoring.")
        indices = _score_indices(item_ids, self.num_items)
        return self._global_scores[indices].copy()

    def config(self) -> dict[str, object]:
        return {
            "algorithm": "cornac.models.MostPop",
            "random_seed": self.seed,
            "positive_threshold": self.positive_threshold,
        }

    @staticmethod
    def _training_rows(
        dataset: InteractionDataset,
    ) -> tuple[Interaction, ...]:
        split_name = _text(getattr(dataset, "split_name", None), "train.split_name")
        if split_name != "train":
            raise DataValidationError("fit requires split_name='train'.")

        num_users = _integer(getattr(dataset, "num_users", None), "train.num_users")
        num_items = _integer(getattr(dataset, "num_items", None), "train.num_items")
        count = _integer(
            getattr(dataset, "num_interactions", None),
            "train.num_interactions",
        )
        if not num_users or not num_items or not count:
            raise EmptyDatasetError("Train must contain users, items and interactions.")

        for name in ("mapping_fingerprint", "fingerprint", "review_fingerprint"):
            _text(getattr(dataset, name, None), f"train.{name}")

        for name, expected in (("user_mapper", num_users), ("item_mapper", num_items)):
            mapper = getattr(dataset, name, None)
            size = _integer(getattr(mapper, "size", None), f"train.{name}.size")
            if size != expected:
                raise DataValidationError(f"train.{name}.size does not match dimensions.")

        records = getattr(dataset, "interactions", None)
        if (
            isinstance(records, (str, bytes, bytearray))
            or not isinstance(records, Sequence)
        ):
            raise DataValidationError("train.interactions must be an ordered sequence.")

        rows = validate_interactions(records, num_users, num_items, "train")
        if len(rows) != count:
            raise DataValidationError("train.num_interactions does not match its records.")
        return rows
