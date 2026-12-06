"""Compare legacy pretrained bundles without pretending they are v1 models."""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from src.contracts.dto import ComparisonResult, ModelComparisonResult, RecommendationResult
from src.contracts.exceptions import (
    ConfigurationError,
    InvalidParameterError,
    RecSysError,
    UnknownUserError,
)
from src.service.validators import validate_id, validate_top_k

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _BundleDescriptor:
    fingerprint: str
    users: tuple[str, ...]
    items: tuple[str, ...]
    seen: np.ndarray


class PretrainedComparisonService:
    """Compare legacy bundles only after their shared source data is verified."""

    def __init__(
        self,
        models: Mapping[str, Any],
        model_errors: Optional[Mapping[str, tuple[str, str]]] = None,
    ) -> None:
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
        self._compatibility_errors: dict[str, tuple[str, str]] = {}
        for name, model in self._models.items():
            try:
                descriptor, error = self._describe_bundle(model)
            except Exception as exc:
                descriptor = None
                error = f"Could not inspect bundle metadata: {type(exc).__name__}: {exc}"
            if error is not None:
                self._compatibility_errors[name] = ("DataValidationError", error)
            else:
                assert descriptor is not None
                self._descriptors[name] = descriptor

        # Pick the first *verified* loaded bundle, not simply the first loaded
        # one. A malformed first bundle must not disable checks for later ones.
        self._reference_name = next(iter(self._descriptors), None)
        if self._reference_name is None:
            reason = (
                "No loaded pretrained bundle has verifiable source fingerprint, "
                "user/item mappings, and interaction history."
            )
            for name in self._models:
                self._compatibility_errors.setdefault(name, ("DataValidationError", reason))
            self._reference_users: frozenset[str] = frozenset()
            return

        reference = self._descriptors[self._reference_name]
        self._reference_users = frozenset(reference.users)
        for name, descriptor in self._descriptors.items():
            if (
                descriptor.fingerprint != reference.fingerprint
                or descriptor.users != reference.users
                or descriptor.items != reference.items
                or not np.array_equal(descriptor.seen, reference.seen)
            ):
                self._compatibility_errors[name] = (
                    "DataValidationError",
                    f"Pretrained model '{name}' does not share the reference data, mappings, and history.",
                )

    @staticmethod
    def _describe_bundle(model: Any) -> tuple[Optional[_BundleDescriptor], Optional[str]]:
        """Read and validate the metadata this legacy comparison needs."""
        provenance = getattr(model, "provenance", None)
        if not isinstance(provenance, Mapping):
            return None, "Bundle provenance is missing or malformed."
        fingerprint = provenance.get("data_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            return None, "Bundle source data fingerprint is missing or malformed."

        users_map = getattr(model, "_users", None)
        if not isinstance(users_map, Mapping):
            return None, "Bundle user mapping is missing or malformed."
        users = tuple(users_map.keys())
        if (
            any(not isinstance(user, str) or not user.strip() for user in users)
            or len(set(users)) != len(users)
            or tuple(users_map.values()) != tuple(range(len(users)))
        ):
            return None, "Bundle user mapping is not a valid ordered raw-ID mapping."

        raw_items = getattr(model, "_items", None)
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            return None, "Bundle item mapping is missing or malformed."
        items = tuple(raw_items)
        if (
            any(not isinstance(item, str) or not item.strip() for item in items)
            or len(set(items)) != len(items)
        ):
            return None, "Bundle item mapping contains invalid or duplicate raw IDs."

        raw_seen = getattr(model, "_seen", None)
        try:
            seen = np.asarray(raw_seen)
        except (TypeError, ValueError):
            return None, "Bundle interaction history is missing or malformed."
        if (
            seen.ndim != 2
            or seen.shape[1] != 2
            or seen.dtype.kind not in "iu"
            or (seen.size and (
                (seen < 0).any()
                or (seen[:, 0] >= len(users)).any()
                or (seen[:, 1] >= len(items)).any()
            ))
        ):
            return None, "Bundle interaction history has invalid shape or indices."
        if len(seen) > 1:
            ordered = (seen[1:, 0] > seen[:-1, 0]) | (
                (seen[1:, 0] == seen[:-1, 0]) & (seen[1:, 1] > seen[:-1, 1])
            )
            if not ordered.all():
                return None, "Bundle interaction history must be sorted and contain unique pairs."

        # Own a compact snapshot so later mutation cannot silently change the
        # compatibility decision made during service construction.
        seen = np.array(seen, dtype=np.int64, copy=True)
        seen.flags.writeable = False
        return _BundleDescriptor(fingerprint.strip(), users, items, seen), None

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
    ) -> ComparisonResult:
        user_id = validate_id(raw_user_id, "raw_user_id")
        top_k = validate_top_k(top_k)
        if not isinstance(exclude_played, bool):
            raise InvalidParameterError("exclude_played must be a boolean.")
        if genre_filter is not None or max_price is not None:
            raise ConfigurationError("Genre and price filters are unavailable for legacy pretrained bundles.")
        if isinstance(model_names, (str, bytes)) or not isinstance(model_names, Sequence) or not model_names:
            raise InvalidParameterError("model_names must be a non-empty sequence of names.")
        names = tuple(validate_id(name, "model name") for name in model_names)
        if len(set(names)) != len(names):
            raise InvalidParameterError("model_names must not contain duplicates.")
        for name in names:
            if name not in self._models and name not in self._model_errors:
                raise ConfigurationError(f"Model '{name}' is not registered for pretrained comparison.")

        if self._reference_name is not None and user_id not in self._reference_users:
            raise UnknownUserError(f"User '{user_id}' is not present in the verified model mapping.")

        results: dict[str, ModelComparisonResult] = {}
        for name in names:
            if name in self._model_errors:
                error_code, error_message = self._model_errors[name]
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code=error_code,
                    error_message=error_message,
                )
                continue
            if name in self._compatibility_errors:
                error_code, error_message = self._compatibility_errors[name]
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code=error_code,
                    error_message=error_message,
                )
                continue

            model = self._models[name]
            try:
                recommendations = model.recommend_games(
                    user_id, top_k=top_k, exclude_played=exclude_played
                )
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
                    actual_model_name=model.model_name,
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
        return ComparisonResult(user_id=user_id, results=results)


__all__ = ["PretrainedComparisonService"]
