"""Compare legacy pretrained bundles without pretending they are v1 models."""
from __future__ import annotations

import logging
import hashlib
import math
from time import perf_counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import numpy as np

from src.contracts.dto import ComparisonResult, ModelComparisonResult, RecommendationResult
from src.contracts.exceptions import (
    ConfigurationError,
    InvalidParameterError,
    RecSysError,
    UnknownUserError,
)
from src.service.validators import validate_id, validate_top_k, normalize_extra_seen

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PretrainedComparisonMetadata:
    """Read-only comparison view; adapters retain the existing bundle arrays."""

    provenance: Any
    users: Any
    items: Any
    seen: Any


class PretrainedComparisonModel(Protocol):
    """Public serving contract needed by the legacy comparison service."""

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
        *, model_timeout_seconds: Optional[float] = None,
    ) -> None:
        if model_timeout_seconds is not None and (
            isinstance(model_timeout_seconds, bool) or not isinstance(model_timeout_seconds, (int, float))
            or not math.isfinite(model_timeout_seconds) or model_timeout_seconds <= 0
        ):
            raise InvalidParameterError("model_timeout_seconds must be positive and finite.")
        self.model_timeout_seconds = model_timeout_seconds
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
        self._compatibility_errors: dict[str, tuple[str, str]] = {}
        self.validation_seconds: dict[str, float] = {}
        for name, model in self._models.items():
            validation_started = perf_counter()
            try:
                descriptor, error = self._describe_bundle(model)
            except Exception as exc:
                descriptor = None
                error = f"Could not inspect bundle metadata: {type(exc).__name__}: {exc}"
            self.validation_seconds[name] = perf_counter() - validation_started
            logger.info("Validated pretrained bundle %s in %.3f seconds", name, self.validation_seconds[name])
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
            self._reference_users: Mapping[str, int] = {}
            self.startup_seconds = perf_counter() - startup_started
            return

        reference = self._descriptors[self._reference_name]
        # Reuse the loaded model's mapping; building a second million-user set
        # would need substantial extra memory for no benefit here.
        self._reference_users = self._models[self._reference_name].comparison_metadata.users
        for name, descriptor in self._descriptors.items():
            if descriptor != reference:
                self._compatibility_errors[name] = (
                    "DataValidationError",
                    f"Pretrained model '{name}' does not share the reference data, mappings, and history.",
                )
        self.startup_seconds = perf_counter() - startup_started

    @staticmethod
    def _digest_ids(values: Sequence[str]) -> bytes:
        digest = hashlib.sha256()
        for value in values:
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        return digest.digest()

    @staticmethod
    def _describe_bundle(model: PretrainedComparisonModel) -> tuple[Optional[_BundleDescriptor], Optional[str]]:
        """Read and validate the metadata this legacy comparison needs."""
        metadata = getattr(model, "comparison_metadata", None)
        if not isinstance(metadata, PretrainedComparisonMetadata):
            return None, "Bundle comparison metadata is missing or malformed."
        provenance = metadata.provenance
        if not isinstance(provenance, Mapping):
            return None, "Bundle provenance is missing or malformed."
        fingerprint = provenance.get("data_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            return None, "Bundle source data fingerprint is missing or malformed."

        users_map = metadata.users
        if not isinstance(users_map, Mapping):
            return None, "Bundle user mapping is missing or malformed."
        user_digest = hashlib.sha256()
        for index, (user, mapped_index) in enumerate(users_map.items()):
            if not isinstance(user, str) or not user.strip() or type(mapped_index) is not int or mapped_index != index:
                return None, "Bundle user mapping is not a valid ordered raw-ID mapping."
            encoded = user.encode("utf-8")
            user_digest.update(len(encoded).to_bytes(8, "little"))
            user_digest.update(encoded)

        raw_items = metadata.items
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            return None, "Bundle item mapping is missing or malformed."
        item_ids: set[str] = set()
        for item in raw_items:
            if not isinstance(item, str) or not item.strip() or item in item_ids:
                return None, "Bundle item mapping contains invalid or duplicate raw IDs."
            item_ids.add(item)
        item_digest = PretrainedComparisonService._digest_ids(raw_items)

        raw_seen = metadata.seen
        try:
            seen = np.asarray(raw_seen)
        except (TypeError, ValueError):
            return None, "Bundle interaction history is missing or malformed."
        if seen.ndim != 2 or seen.shape[1] != 2 or seen.dtype.kind not in "iu":
            return None, "Bundle interaction history has invalid shape or indices."
        seen_digest = hashlib.sha256()
        previous: Optional[tuple[int, int]] = None
        for start in range(0, len(seen), 65536):
            chunk = seen[start:start + 65536]
            if (chunk[:, 0] >= len(users_map)).any() or (chunk[:, 1] >= len(raw_items)).any() or (chunk < 0).any():
                return None, "Bundle interaction history has invalid shape or indices."
            ordered = (chunk[1:, 0] > chunk[:-1, 0]) | (
                (chunk[1:, 0] == chunk[:-1, 0]) & (chunk[1:, 1] > chunk[:-1, 1])
            )
            first = (int(chunk[0, 0]), int(chunk[0, 1]))
            if (previous is not None and first <= previous) or not ordered.all():
                return None, "Bundle interaction history must be sorted and contain unique pairs."
            previous = (int(chunk[-1, 0]), int(chunk[-1, 1]))
            canonical = np.ascontiguousarray(chunk, dtype="<i8")
            seen_digest.update(memoryview(canonical).cast("B"))

        return _BundleDescriptor(
            fingerprint.strip(), len(users_map), len(raw_items), user_digest.digest(),
            item_digest, len(seen), seen_digest.digest(),
        ), None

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
        if genre_filter is not None or max_price is not None:
            raise ConfigurationError("Genre and price filters are unavailable for legacy pretrained bundles.")
        if isinstance(model_names, (str, bytes)) or not isinstance(model_names, Sequence) or not model_names:
            raise InvalidParameterError("model_names must be a non-empty sequence of names.")
        names = tuple(validate_id(name, "model name") for name in model_names)
        if len(set(names)) != len(names):
            raise InvalidParameterError("model_names must not contain duplicates.")

        if self._reference_name is not None and user_id not in self._reference_users:
            raise UnknownUserError(f"User '{user_id}' is not present in the verified model mapping.")

        results: dict[str, ModelComparisonResult] = {}
        for name in names:
            if name not in self._models and name not in self._model_errors:
                results[name] = ModelComparisonResult(
                    model_name=name, status="error", error_code="ConfigurationError",
                    error_message=f"Model '{name}' is not registered for pretrained comparison.",
                )
                continue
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
                arguments = dict(top_k=top_k, exclude_played=exclude_played)
                if snapshot:
                    arguments["extra_seen"] = snapshot
                if self.model_timeout_seconds is None:
                    recommendations = model.recommend_games(user_id, **arguments)
                else:
                    bounded = getattr(model, "recommend_with_timeout", None)
                    if not callable(bounded):
                        raise ConfigurationError("This model does not support isolated timeout execution.")
                    recommendations = bounded(user_id, timeout=self.model_timeout_seconds, **arguments)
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
