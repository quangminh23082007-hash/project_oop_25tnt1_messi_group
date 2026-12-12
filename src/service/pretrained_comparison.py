"""Compare legacy pretrained bundles without pretending they are v1 models."""
from __future__ import annotations

import logging
import hashlib
import math
from itertools import islice
from numbers import Integral, Real
from time import perf_counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Optional, Protocol

import numpy as np

from src.contracts.dto import ComparisonResult, ModelComparisonResult, RecommendationResult
from src.contracts.exceptions import (
    ConfigurationError,
    DataValidationError,
    InvalidParameterError,
    RecSysError,
    UnknownUserError,
)
from src.service.filters import parse_filter_criteria
from src.service.validators import validate_id, validate_top_k, normalize_extra_seen

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PretrainedComparisonMetadata:
    """Read-only comparison view; adapters retain the existing bundle arrays."""

    provenance: Any
    users: Any
    items: Any
    seen: Any


class _OwnedBundleMetadata(PretrainedComparisonMetadata):
    """Borrow the immutable storage owned by the repository bundle loader."""


@dataclass(frozen=True)
class _CheckedMetadata:
    users: Mapping[str, int]
    items: tuple[str, ...]
    item_ids: frozenset[str]
    seen: np.ndarray
    model_name: str
    fingerprint: str
    borrowed: bool


class PretrainedComparisonModel(Protocol):
    """A fitted model whose source and execution identity stay fixed while registered."""

    @property
    def comparison_metadata(self) -> PretrainedComparisonMetadata: ...

    @property
    def model_name(self) -> str: ...

    def recommend_games(self, raw_user_id: str, *, top_k: int, exclude_played: bool, extra_seen: Sequence[str] = ()) -> Sequence[RecommendationResult]: ...


@dataclass(frozen=True)
class _BundleDescriptor:
    fingerprint: str
    user_count: int
    item_count: int
    user_digest: bytes
    item_digest: bytes
    seen_count: int
    seen_digest: bytes


class PretrainedComparisonService:
    """Compare legacy bundles only after their shared source data is verified."""

    def __init__(
        self,
        models: Mapping[str, PretrainedComparisonModel],
        model_errors: Optional[Mapping[str, tuple[str, str]]] = None,
        *,
        model_timeout_seconds: Optional[float] = None,
        expected_data_fingerprint: Optional[str] = None,
        game_prices: Optional[Mapping[str, float]] = None,
    ) -> None:
        if model_timeout_seconds is not None and (
            isinstance(model_timeout_seconds, bool) or not isinstance(model_timeout_seconds, (int, float))
            or not math.isfinite(model_timeout_seconds) or model_timeout_seconds <= 0
        ):
            raise InvalidParameterError("model_timeout_seconds must be positive and finite.")
        self.model_timeout_seconds = model_timeout_seconds
        self._game_prices = (
            game_prices if isinstance(game_prices, MappingProxyType)
            else MappingProxyType(dict(game_prices or {}))
        )
        expected_fingerprint = (
            validate_id(expected_data_fingerprint, "expected_data_fingerprint")
            if expected_data_fingerprint is not None else None
        )
        startup_started = perf_counter()
        if not isinstance(models, Mapping):
            raise ConfigurationError("models must map display names to loaded pretrained models.")
        if model_errors is not None and not isinstance(model_errors, Mapping):
            raise ConfigurationError("model_errors must map display names to (code, message) pairs.")

        self._models = dict(models)
        self._model_errors = dict(model_errors or {})
        all_names = (*self._models, *self._model_errors)
        if any(not isinstance(name, str) or not name.strip() for name in all_names):
            raise ConfigurationError("Pretrained comparison names must be nonempty strings.")
        if set(self._models).intersection(self._model_errors):
            raise ConfigurationError("A model cannot be both loaded and marked as a load error.")
        for name, error in self._model_errors.items():
            if (
                not isinstance(error, tuple)
                or len(error) != 2
                or any(not isinstance(value, str) or not value.strip() for value in error)
            ):
                raise ConfigurationError(f"Load error for '{name}' must contain a nonempty code and message.")
        if not self._models and not self._model_errors:
            raise ConfigurationError("At least one pretrained model or model load error is required.")

        self._descriptors: dict[str, _BundleDescriptor] = {}
        self._checked_metadata: dict[str, _CheckedMetadata] = {}
        self._compatibility_errors: dict[str, tuple[str, str]] = {}
        self.validation_seconds: dict[str, float] = {}
        for name, model in self._models.items():
            validation_started = perf_counter()
            try:
                descriptor, metadata = self._inspect_bundle(model)
                if expected_fingerprint is not None and descriptor.fingerprint != expected_fingerprint:
                    raise DataValidationError("Bundle does not match the configured source data fingerprint.")
            except DataValidationError as exc:
                self._compatibility_errors[name] = ("DataValidationError", str(exc))
            except Exception as exc:
                self._compatibility_errors[name] = (
                    "DataValidationError", f"Could not inspect bundle metadata: {type(exc).__name__}: {exc}"
                )
            else:
                self._descriptors[name] = descriptor
                self._checked_metadata[name] = metadata
            self.validation_seconds[name] = perf_counter() - validation_started
            logger.info("Validated pretrained bundle %s in %.3f seconds", name, self.validation_seconds[name])
        self.startup_seconds = perf_counter() - startup_started

    def _source_conflicts(self, names: Sequence[str]) -> bool:
        return len({self._descriptors[name] for name in names if name in self._descriptors}) > 1

    @property
    def configuration_errors(self) -> dict[str, tuple[str, str]]:
        errors = {**self._model_errors, **self._compatibility_errors}
        if self._source_conflicts(self.available_models):
            errors.update({name: self._source_conflict_error() for name in self._descriptors})
        return errors

    @staticmethod
    def _source_conflict_error() -> tuple[str, str]:
        return ("DataValidationError",
                "Selected bundles have incompatible source data, mappings, or train history. "
                "Use matching bundles or configure the expected data fingerprint.")

    def _genre_candidates(
        self, names: Sequence[str], genres: frozenset[str],
    ) -> tuple[dict[str, frozenset[str]], dict[str, tuple[str, str]]]:
        candidates = {}
        errors = {}
        for name in names:
            try:
                catalog = getattr(self._models[name], "game_genres", None)
                if not catalog:
                    errors[name] = (
                        "ConfigurationError", f"Genre filtering is unavailable for pretrained model '{name}'.",
                    )
                    continue
                item_ids = self._checked_metadata[name].item_ids
                candidates[name] = frozenset(
                    game_id for game_id, values in catalog.items()
                    if game_id in item_ids and genres.intersection(genre.casefold() for genre in values)
                )
            except Exception:
                logger.exception("Could not read genre catalog for model %r", name)
                errors[name] = ("DataValidationError", f"Invalid genre catalog for pretrained model '{name}'.")
        return candidates, errors

    @staticmethod
    def _digest_ids(values: Sequence[str]) -> bytes:
        digest = hashlib.sha256()
        for value in values:
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        return digest.digest()

    @staticmethod
    def _inspect_bundle(model: PretrainedComparisonModel) -> tuple[_BundleDescriptor, _CheckedMetadata]:
        """Read and validate the metadata this legacy comparison needs."""
        metadata = getattr(model, "comparison_metadata", None)
        if not isinstance(metadata, PretrainedComparisonMetadata):
            raise DataValidationError("Bundle comparison metadata is missing or malformed.")
        model_name = getattr(model, "model_name", None)
        if not isinstance(model_name, str) or not model_name.strip():
            raise DataValidationError("Bundle must declare its execution model name.")
        borrowed = isinstance(metadata, _OwnedBundleMetadata)
        provenance = metadata.provenance
        if not isinstance(provenance, Mapping):
            raise DataValidationError("Bundle provenance is missing or malformed.")
        fingerprint = provenance.get("data_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise DataValidationError("Bundle source data fingerprint is missing or malformed.")

        users_map = metadata.users
        if not isinstance(users_map, Mapping):
            raise DataValidationError("Bundle user mapping is missing or malformed.")
        if not borrowed:
            users_map = MappingProxyType(dict(users_map))
        user_digest = hashlib.sha256()
        for index, (user, mapped_index) in enumerate(users_map.items()):
            if not isinstance(user, str) or not user.strip() or type(mapped_index) is not int or mapped_index != index:
                raise DataValidationError("Bundle user mapping is not a valid ordered raw-ID mapping.")
            encoded = user.encode("utf-8")
            user_digest.update(len(encoded).to_bytes(8, "little"))
            user_digest.update(encoded)

        raw_items = metadata.items
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise DataValidationError("Bundle item mapping is missing or malformed.")
        raw_items = tuple(raw_items)
        item_ids: set[str] = set()
        for item in raw_items:
            if not isinstance(item, str) or not item.strip() or item in item_ids:
                raise DataValidationError("Bundle item mapping contains invalid or duplicate raw IDs.")
            item_ids.add(item)
        item_digest = PretrainedComparisonService._digest_ids(raw_items)

        raw_seen = metadata.seen
        try:
            if isinstance(raw_seen, (list, tuple)) and not raw_seen:
                seen = np.empty((0, 2), dtype=np.int64)
            elif borrowed:
                seen = np.asarray(raw_seen)
            else:
                seen = np.array(raw_seen, copy=True)
        except (TypeError, ValueError):
            raise DataValidationError("Bundle interaction history is missing or malformed.") from None
        if seen.ndim != 2 or seen.shape[1] != 2 or seen.dtype.kind not in "iu":
            raise DataValidationError("Bundle interaction history has invalid shape or indices.")
        seen_digest = hashlib.sha256()
        previous: Optional[tuple[int, int]] = None
        for start in range(0, len(seen), 65536):
            chunk = seen[start:start + 65536]
            if (chunk[:, 0] >= len(users_map)).any() or (chunk[:, 1] >= len(raw_items)).any() or (chunk < 0).any():
                raise DataValidationError("Bundle interaction history has invalid shape or indices.")
            ordered = (chunk[1:, 0] > chunk[:-1, 0]) | (
                (chunk[1:, 0] == chunk[:-1, 0]) & (chunk[1:, 1] > chunk[:-1, 1])
            )
            first = (int(chunk[0, 0]), int(chunk[0, 1]))
            if (previous is not None and first <= previous) or not ordered.all():
                raise DataValidationError("Bundle interaction history must be sorted and contain unique pairs.")
            previous = (int(chunk[-1, 0]), int(chunk[-1, 1]))
            canonical = np.ascontiguousarray(chunk, dtype="<i8")
            seen_digest.update(memoryview(canonical).cast("B"))

        seen.flags.writeable = False
        descriptor = _BundleDescriptor(
            fingerprint.strip(), len(users_map), len(raw_items), user_digest.digest(),
            item_digest, len(seen), seen_digest.digest(),
        )
        return descriptor, _CheckedMetadata(
            users_map, raw_items, frozenset(item_ids), seen, model_name, fingerprint.strip(), borrowed,
        )

    @staticmethod
    def _require_unchanged(model: PretrainedComparisonModel, checked: _CheckedMetadata) -> None:
        if checked.borrowed:
            # The bundle adapter owns the fitted view and guards its file signatures.
            return
        current = model.comparison_metadata
        if not isinstance(current, PretrainedComparisonMetadata):
            raise DataValidationError("Model comparison metadata changed after registration.")
        fingerprint = current.provenance.get("data_fingerprint") if isinstance(current.provenance, Mapping) else None
        if (
            model.model_name != checked.model_name
            or not isinstance(fingerprint, str)
            or fingerprint.strip() != checked.fingerprint
            or current.users != checked.users
            or not isinstance(current.items, Sequence)
            or isinstance(current.items, (str, bytes))
            or tuple(current.items) != checked.items
            or not PretrainedComparisonService._same_history(current.seen, checked.seen)
        ):
            raise DataValidationError("Model comparison metadata changed after registration.")

    @staticmethod
    def _same_history(current: Any, verified: np.ndarray) -> bool:
        if isinstance(current, (tuple, list)):
            if len(current) != len(verified):
                return False
            for start in range(0, len(verified), 65536):
                chunk = np.asarray(current[start:start + 65536])
                if chunk.dtype.kind not in "iu" or not np.array_equal(chunk, verified[start:start + 65536]):
                    return False
            return True
        if not isinstance(current, np.ndarray):
            current = np.asarray(current)
        if current.shape != verified.shape or current.dtype.kind not in "iu":
            return False
        return all(
            np.array_equal(current[start:start + 65536], verified[start:start + 65536])
            for start in range(0, len(verified), 65536)
        )

    @property
    def available_models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self._models, *self._model_errors)))

    def compare_recommendations(
        self,
        raw_user_id: str,
        model_names: Sequence[str],
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: Optional[float] = None,
        *, extra_seen: Sequence[str] = (),
    ) -> ComparisonResult:
        snapshot = normalize_extra_seen(extra_seen)
        user_id = validate_id(raw_user_id, "raw_user_id")
        top_k = validate_top_k(top_k)
        if not isinstance(exclude_played, bool):
            raise InvalidParameterError("exclude_played must be a boolean.")
        if max_price is not None and not self._game_prices:
            raise ConfigurationError("Price filtering is unavailable without a shared price catalog.")
        criteria = parse_filter_criteria(genre_filter, max_price)
        price_limit = criteria.max_price
        if isinstance(model_names, (str, bytes)) or not isinstance(model_names, Sequence) or not model_names:
            raise InvalidParameterError("model_names must be a non-empty sequence of names.")
        names = tuple(validate_id(name, "model name") for name in model_names)
        if len(set(names)) != len(names):
            raise InvalidParameterError("model_names must not contain duplicates.")

        request_errors = {**self._model_errors, **self._compatibility_errors}
        eligible_names = tuple(name for name in names if name in self._checked_metadata)
        candidates_by_model = {}
        if criteria.genres is not None:
            candidates_by_model, genre_errors = self._genre_candidates(eligible_names, criteria.genres)
            request_errors.update(genre_errors)
            eligible_names = tuple(candidates_by_model)

        conflicts = self._source_conflicts(eligible_names)
        shared_metadata = self._checked_metadata[eligible_names[0]] if eligible_names and not conflicts else None
        if shared_metadata is not None and user_id not in shared_metadata.users:
            raise UnknownUserError(f"User '{user_id}' is not present in the selected model mapping.")

        genre_candidates = None
        shared_error = self._source_conflict_error() if conflicts else None
        if candidates_by_model and shared_error is None:
            candidate_sets = set(candidates_by_model.values())
            if len(candidate_sets) == 1:
                genre_candidates = next(iter(candidate_sets))
            else:
                shared_error = ("ConfigurationError", "Selected bundles disagree on the games matching these genres.")
        if shared_error is not None:
            request_errors.update(dict.fromkeys(eligible_names, shared_error))

        excluded = set()
        if exclude_played and shared_metadata is not None and shared_error is None:
            user_index = shared_metadata.users[user_id]
            lo, hi = np.searchsorted(shared_metadata.seen[:, 0], [user_index, user_index + 1])
            excluded.update(snapshot)
            excluded.update(shared_metadata.items[int(i)] for i in shared_metadata.seen[lo:hi, 1])

        results: dict[str, ModelComparisonResult] = {}
        for name in names:
            error = request_errors.get(name)
            if error is None and name not in self._models:
                error = ("ConfigurationError", f"Model '{name}' is not registered for pretrained comparison.")
            if error is not None:
                error_code, error_message = error
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code=error_code, error_message=error_message,
                )
                continue

            model = self._models[name]
            try:
                metadata = self._checked_metadata[name]
                self._require_unchanged(model, metadata)
                arguments = dict(top_k=top_k, exclude_played=exclude_played)
                if snapshot:
                    arguments["extra_seen"] = snapshot
                if criteria.genres is not None:
                    arguments["genre_filter"] = tuple(sorted(criteria.genres))
                if price_limit is not None:
                    arguments["max_price"] = price_limit
                if self.model_timeout_seconds is None:
                    recommendations = model.recommend_games(user_id, **arguments)
                else:
                    bounded = getattr(model, "recommend_with_timeout", None)
                    if not callable(bounded):
                        raise ConfigurationError("This model does not support isolated timeout execution.")
                    recommendations = bounded(user_id, timeout=self.model_timeout_seconds, **arguments)
                # A bundle cannot return more distinct candidates than its catalog.
                limit = min(top_k, len(metadata.items))
                recommendations = tuple(islice(recommendations, limit + 1))
                self._require_unchanged(model, metadata)
                if len(recommendations) > limit:
                    raise DataValidationError("Model returned more than top_k recommendations.")
                returned = set()
                for rank, row in enumerate(recommendations, 1):
                    if not isinstance(row, RecommendationResult) or row.is_fallback is not False:
                        raise DataValidationError("Comparison requires model recommendations without fallback.")
                    if row.model_name != metadata.model_name:
                        raise DataValidationError("Result model name does not match the executing model.")
                    if (isinstance(row.rank, bool) or not isinstance(row.rank, Integral) or row.rank != rank
                            or not isinstance(row.game_id, str) or row.game_id not in metadata.item_ids or row.game_id in returned
                            or row.game_id in excluded or isinstance(row.predicted_score, bool)
                            or not isinstance(row.predicted_score, Real)
                            or not math.isfinite(row.predicted_score)):
                        raise DataValidationError("Model returned invalid ranks, IDs, scores or excluded history.")
                    if genre_candidates is not None and row.game_id not in genre_candidates:
                        raise DataValidationError("Model returned a game outside the shared genre filter.")
                    if price_limit is not None:
                        catalog_price = self._game_prices.get(row.game_id)
                        if catalog_price is None or catalog_price > price_limit or row.price != catalog_price:
                            raise DataValidationError("Model returned a game outside the shared price filter.")
                    returned.add(row.game_id)
                normalized = tuple(
                    RecommendationResult(
                        rank=row.rank, game_id=row.game_id, title=row.title,
                        genres=row.genres, predicted_score=row.predicted_score,
                        price=row.price, developer=row.developer,
                        model_name=name, is_fallback=False,
                    )
                    for row in recommendations
                )
                results[name] = ModelComparisonResult(
                    model_name=name, status="success", recommendations=normalized,
                    actual_model_name=metadata.model_name,
                )
            except TimeoutError as exc:
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code="ModelTimeoutError", error_message=str(exc),
                )
            except RecSysError as exc:
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code=type(exc).__name__,
                    error_message=str(exc),
                )
            except Exception:
                logger.exception("Pretrained comparison failed for model %r", name)
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code="ModelExecutionError",
                    error_message=f"Model '{name}' failed during recommendation.",
                )
        return ComparisonResult(user_id=user_id, results=results, history_policy="train_plus_snapshot", extra_seen=snapshot)


__all__ = ["PretrainedComparisonMetadata", "PretrainedComparisonModel", "PretrainedComparisonService"]
