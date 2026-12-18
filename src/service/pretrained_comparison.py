"""Compare legacy pretrained bundles without pretending they are v1 models."""
from __future__ import annotations

import hashlib
import math
from itertools import islice
from time import perf_counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Optional, Protocol

import numpy as np

from src.contracts.dto import RecommendationResult
from src.contracts.extensions import ServiceFailure, canonical_sha256
from src.contracts.exceptions import (
    ConfigurationError,
    DataValidationError,
    InvalidParameterError,
    UnknownUserError,
)
from src.service.model_comparison import ComparisonService, failed_slot, load_slot
from src.service.filters import parse_filter_criteria
from src.service.validators import normalize_extra_seen, validate_id, validate_top_k


@dataclass(frozen=True)
class PretrainedComparisonMetadata:
    """Read-only comparison view; adapters retain the existing bundle arrays."""

    provenance: Any
    users: Any
    items: Any
    seen: Any
    personalized_users: Any = None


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
    personalized_users: Optional[np.ndarray]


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


class VerifiedBundle:
    """One serving provider. Validate history and filters against its own raw-ID mapping."""

    def __init__(self, model, *, allow_fallback=False, timeout=None, expected_fingerprint=None,
                 game_prices=None):
        self.descriptor, self.metadata = self._inspect_bundle(model)
        if expected_fingerprint and self.descriptor.fingerprint != expected_fingerprint:
            raise DataValidationError("Bundle does not match the configured source data fingerprint.")
        if getattr(model, "is_ready", True) is not True or not callable(getattr(model, "recommend_games", None)):
            raise ConfigurationError("Missing serving API.")
        self.model = model
        self.model_name = self.metadata.model_name
        self.timeout = timeout
        self.allow_fallback = allow_fallback
        self.genres = getattr(model, "game_genres", {})
        self.prices = game_prices if game_prices is not None else getattr(model, "game_prices", {})
        self.supports_catalog_filters = bool(self.genres or self.prices)
        descriptor = self.descriptor
        source = model.comparison_metadata.provenance
        # Derived digests are local to the format-3 adapter, never native dataset fingerprints.
        self.provenance = {
            "data_fingerprint": descriptor.fingerprint,
            "source_namespace": source.get("source_namespace") or source.get("protocol"),
            "derived_mapping_sha256": hashlib.sha256(descriptor.user_digest + descriptor.item_digest).hexdigest(),
            "derived_train_view_sha256": descriptor.seen_digest.hex(),
            "candidate_policy": "mapped_catalog_minus_requested_history",
            "derived_filter_catalog_sha256": canonical_sha256({"genres": self.genres, "prices": self.prices}),
        }
        self.is_ready = True

    def recommend_games(self, raw_user_id, top_k=10, exclude_played=True,
                        genre_filter=None, max_price=None, *, extra_seen=()):
        # This provider can also be called directly through load_serving_model.
        raw_user_id = validate_id(raw_user_id, "raw_user_id")
        top_k = validate_top_k(top_k)
        if type(exclude_played) is not bool:
            raise InvalidParameterError("exclude_played must be a boolean.")
        extra_seen = normalize_extra_seen(extra_seen)
        criteria = parse_filter_criteria(genre_filter, max_price)
        genre_filter = tuple(sorted(criteria.genres)) if criteria.genres else None
        max_price = criteria.max_price
        metadata = self.metadata
        self._require_unchanged(self.model, metadata)
        index = metadata.users.get(raw_user_id)
        has_profile = index is not None and (
            metadata.personalized_users is None or bool(metadata.personalized_users[index])
        )
        if not has_profile and not self.allow_fallback:
            raise UnknownUserError("No trained profile for this user.")
        excluded = set(extra_seen) if exclude_played else set()
        if exclude_played and index is not None:
            lo, hi = np.searchsorted(metadata.seen[:, 0], [index, index + 1])
            excluded.update(metadata.items[int(i)] for i in metadata.seen[lo:hi, 1])

        arguments = dict(top_k=top_k, exclude_played=exclude_played)
        if extra_seen:
            arguments["extra_seen"] = extra_seen
        if genre_filter is not None:
            if not self.genres:
                raise ConfigurationError("Genre filtering is unavailable for this model.")
            arguments["genre_filter"] = genre_filter
        if max_price is not None:
            if not self.prices:
                raise ConfigurationError("Price filtering is unavailable for this model.")
            arguments["max_price"] = max_price
        if self.timeout is None:
            rows = self.model.recommend_games(raw_user_id, **arguments)
        else:
            bounded = getattr(self.model, "recommend_with_timeout", None)
            if not callable(bounded):
                raise ConfigurationError("This model does not support isolated timeout execution.")
            rows = bounded(raw_user_id, timeout=self.timeout, **arguments)
        limit = min(top_k, len(metadata.items))
        rows = tuple(islice(rows, limit + 1))
        self._require_unchanged(self.model, metadata)
        if len(rows) > limit:
            raise DataValidationError("Model returned more than top_k recommendations.")
        for row in rows:
            if not isinstance(row, RecommendationResult) or row.game_id not in metadata.item_ids or row.game_id in excluded:
                raise DataValidationError("Model returned an invalid or excluded game.")
            if row.is_fallback:
                if not self.allow_fallback or row.model_name != "Popularity" or has_profile:
                    raise DataValidationError("Invalid format-3 popularity fallback.")
            elif not has_profile or row.model_name != self.model_name:
                raise DataValidationError("Result model name does not match the executing model.")
            if genre_filter and not set(genre_filter).intersection(
                    genre.casefold() for genre in self.genres.get(row.game_id, ())):
                raise DataValidationError("Game outside the genre filter.")
            if max_price is not None and (row.price is None or row.price != self.prices.get(row.game_id)
                                          or row.price > max_price):
                raise DataValidationError("Game outside the price filter.")
        return rows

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

        profiles = metadata.personalized_users
        if profiles is not None:
            if (not isinstance(profiles, np.ndarray) or profiles.dtype != np.bool_
                    or profiles.shape != (len(users_map),)):
                raise DataValidationError("Bundle personalized-user mask must be one boolean per mapped user.")
            if borrowed and profiles.flags.writeable:
                raise DataValidationError("Owned bundle personalized-user mask must be immutable.")
            profiles = profiles.view() if borrowed else profiles.copy()
            profiles.flags.writeable = False

        raw_items = metadata.items
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise DataValidationError("Bundle item mapping is missing or malformed.")
        raw_items = tuple(raw_items)
        item_ids: set[str] = set()
        for item in raw_items:
            if not isinstance(item, str) or not item.strip() or item in item_ids:
                raise DataValidationError("Bundle item mapping contains invalid or duplicate raw IDs.")
            item_ids.add(item)
        item_digest = VerifiedBundle._digest_ids(raw_items)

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
            profiles,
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
            or not VerifiedBundle._same_history(current.seen, checked.seen)
            or not VerifiedBundle._same_profiles(current.personalized_users, checked.personalized_users)
        ):
            raise DataValidationError("Model comparison metadata changed after registration.")

    @staticmethod
    def _same_profiles(current: Any, verified: Optional[np.ndarray]) -> bool:
        if verified is None:
            return current is None
        return (isinstance(current, np.ndarray) and current.dtype == np.bool_
                and current.shape == verified.shape and np.array_equal(current, verified))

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


class PretrainedComparisonService(ComparisonService):
    """Compatibility constructor for applications with already-loaded legacy models."""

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

        slots = []
        self._descriptors = {}
        self.validation_seconds = {}
        for name, model in self._models.items():
            slot = load_slot(name, name, name, False, lambda: VerifiedBundle(
                model, timeout=model_timeout_seconds, expected_fingerprint=expected_fingerprint,
                game_prices=self._game_prices,
            ))
            slots.append(slot)
            if slot.provider is not None:
                self._descriptors[name] = slot.provider.descriptor
            self.validation_seconds[name] = slot.info.load_seconds
        for name, (code, message) in self._model_errors.items():
            slots.append(failed_slot(name, name, name, ServiceFailure("load", code, message)))
        super().__init__(slots)
        self.startup_seconds = perf_counter() - startup_started

    @property
    def configuration_errors(self) -> dict[str, tuple[str, str]]:
        return {i.key: (i.error.code, i.error.message) for i in self.list_models() if i.error}


__all__ = ["PretrainedComparisonMetadata", "PretrainedComparisonModel", "PretrainedComparisonService"]
