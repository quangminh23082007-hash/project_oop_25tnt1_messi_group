"""Phase 2 raw-ID comparison. All provider work, including DTO validation, is slot-local."""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, replace
from itertools import islice
from numbers import Real
from sys import maxsize
from time import perf_counter
from uuid import uuid4

from src.contracts.dto import ComparisonResult, ModelComparisonResult, RecommendationResult
from src.contracts.exceptions import (
    ConfigurationError, DataValidationError, InvalidParameterError, RecSysError,
)
from src.contracts.extensions import (
    ComparisonServiceConfig, ModelRecommendationOutcome, ModelSpec,
    RecommendationComparison, ServiceFailure, ServingModelInfo,
)
from src.contracts.interfaces import ServingRecommendationProvider
from src.service.filters import game_passes_filters, parse_filter_criteria
from src.service.validators import normalize_extra_seen, validate_id, validate_top_k

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Slot:
    info: ServingModelInfo
    provider: ServingRecommendationProvider | None
    allow_fallback: bool = False


def _failure(phase, exc):
    if isinstance(exc, (TimeoutError, FutureTimeoutError)):
        return ServiceFailure(phase, "ModelTimeoutError", "Model did not respond before the deadline.")
    message = getattr(exc, "message", None)
    if (isinstance(exc, RecSysError) and isinstance(message, str) and message.strip()
            and not any(token in message for token in ("\\", "/", "\n", "\r"))):
        return ServiceFailure(phase, type(exc).__name__, message.strip())
    logger.exception("Model failed during %s", phase)
    if isinstance(exc, RecSysError) or phase == "load":
        return ServiceFailure(phase, type(exc).__name__, "Could not load the configured model."
                              if phase == "load" else "Model could not produce recommendations.")
    return ServiceFailure(phase, "ModelExecutionError", "Model failed during recommendation.")


def failed_slot(key, model_id, label, error, seconds=None):
    info = ServingModelInfo(key, model_id, label, "error", False, {}, seconds, error)
    return Slot(info, None)


def load_slot(key: str, model_id: str, label: str, allow_fallback: bool,
              loader: Callable[[], ServingRecommendationProvider]) -> Slot:
    start = perf_counter()
    try:
        provider = loader()
        if provider.is_ready is not True or not callable(getattr(provider, "recommend_games", None)):
            raise ConfigurationError("Serving provider is not ready.")
        name = provider.model_name
        if not isinstance(name, str) or not name.strip():
            raise DataValidationError("Serving provider has no execution identity.")
        provenance = {**provider.provenance, "execution_model_name": name,
                      "allow_cold_start_fallback": allow_fallback}
        info = ServingModelInfo(key, model_id, label, "ready", provider.supports_catalog_filters,
                                provenance, perf_counter() - start)
        return Slot(info, provider, allow_fallback)
    except (CancelledError, MemoryError):
        raise
    except Exception as exc:
        return failed_slot(key, model_id, label, _failure("load", exc), perf_counter() - start)


# These fields describe which raw IDs and candidates a result represents.
# Weights, hyperparameters and model names are intentionally absent.
_CONTEXT = ("source_namespace", "mapping_fingerprint", "train_fingerprint",
            "history_fingerprint", "candidate_policy", "catalog_fingerprint")
_FORMAT3_CONTEXT = ("source_namespace", "derived_mapping_sha256", "data_fingerprint",
                    "derived_train_view_sha256", "candidate_policy", "derived_filter_catalog_sha256")


def _scope(outcomes):
    contexts = [o.model.provenance for o in outcomes if o.status == "ok"]
    prefix = f"Phạm vi tính trên {len(contexts)}/{len(outcomes)} model thành công. "
    if len(contexts) < 2:
        return "unknown", prefix + "Cần ít nhất hai kết quả."
    incomplete = False
    fields = _FORMAT3_CONTEXT if all("derived_mapping_sha256" in c for c in contexts) else _CONTEXT
    for field in fields:
        values = [c.get(field) for c in contexts]
        known = [v for v in values if isinstance(v, str) and v.strip()]
        if len(set(known)) > 1:
            return "independent", prefix + f"Khác ngữ cảnh ({field})."
        incomplete |= len(known) != len(contexts)
    if incomplete:
        return "unknown", prefix + "Chưa đủ thông tin xác minh cùng ngữ cảnh."
    return "matched", prefix + "Đã đối chiếu nguồn, ánh xạ, lịch sử và danh mục."


def _invoke(slot, user, k, exclude, criteria, seen):
    info = slot.info
    if info.status == "error":
        return ModelRecommendationOutcome(info, "error", (), None, None, info.error)
    start = perf_counter()
    try:
        if (criteria.genres or criteria.max_price is not None) and not info.supports_catalog_filters:
            kind = "Genre" if criteria.genres else "Price"
            raise ConfigurationError(f"{kind} filtering is unavailable for this model.")
        rows = slot.provider.recommend_games(
            user, top_k=k, exclude_played=exclude,
            genre_filter=tuple(sorted(criteria.genres)) if criteria.genres else None,
            max_price=criteria.max_price, extra_seen=seen,
        )
        rows = tuple(islice(rows, min(k + 1, maxsize)))
        elapsed = perf_counter() - start
        if len(rows) > k:
            raise DataValidationError("Model returned more than top_k recommendations.")
        for row in rows:
            if (not isinstance(row, RecommendationResult) or not isinstance(row.model_name, str)
                    or not row.model_name.strip()):
                raise DataValidationError("Missing recommendation or model identity.")
            if row.is_fallback:
                if not slot.allow_fallback:
                    raise DataValidationError("This slot does not allow fallback.")
            elif row.model_name != info.provenance["execution_model_name"]:
                raise DataValidationError("Recommendation has the wrong execution identity.")
            if exclude and row.game_id in seen:
                raise DataValidationError("Model returned a game excluded by the session.")
            if not game_passes_filters(row, criteria):
                raise DataValidationError("Model returned a game outside the requested filters.")
        return ModelRecommendationOutcome(info, "ok", rows, rows[0].is_fallback if rows else None, elapsed)
    except (CancelledError, MemoryError):
        raise
    except Exception as exc:
        return ModelRecommendationOutcome(info, "error", (), None, perf_counter() - start,
                                          _failure("recommend", exc))


def _keys(names):
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)) or not names:
        raise InvalidParameterError("Select one or more model keys.")
    keys = tuple(validate_id(name, "model key") for name in names)
    if len(set(keys)) != len(keys):
        raise InvalidParameterError("Duplicate model keys.")
    return keys


class LegacyComparisonMixin:
    """Translate old callers once, keeping the legacy alias and snapshot fields."""

    def compare_recommendations(self, raw_user_id, model_names, top_k=10, exclude_played=True,
                                genre_filter=None, max_price=None, *, extra_seen=()) -> ComparisonResult:
        names = _keys(model_names)
        user = validate_id(raw_user_id, "raw_user_id")
        seen = normalize_extra_seen(extra_seen)
        comparison = self.recommend_models(
            user, model_keys=names, top_k=top_k, exclude_played=exclude_played,
            genre_filter=genre_filter, max_price=max_price, extra_seen=seen,
        )
        results = {}
        for outcome in comparison.outcomes:
            info = outcome.model
            if outcome.error:
                result = ModelComparisonResult(info.key, "error", error_code=outcome.error.code,
                                               error_message=outcome.error.message)
            else:
                rows = outcome.recommendations
                actual = rows[0].model_name if rows else info.provenance.get("execution_model_name", info.model_id)
                legacy = tuple(r if r.is_fallback else replace(r, model_name=info.key) for r in rows)
                result = ModelComparisonResult(info.key, "success", legacy,
                                               actual_model_name=actual, is_fallback=bool(outcome.fallback_used))
            results[info.key] = result
        return ComparisonResult(user, results, "train_plus_snapshot", seen)


class ComparisonService(LegacyComparisonMixin):
    def __init__(self, slots: Sequence[Slot]):
        self._slots = {slot.info.key: slot for slot in slots}
        if not slots or len(slots) != len(self._slots):
            raise ConfigurationError("At least one slot with unique keys is required.")

    @property
    def is_ready(self) -> bool:
        return any(s.info.status == "ready" for s in self._slots.values())

    @property
    def available_models(self) -> tuple[str, ...]:
        return tuple(self._slots)

    def list_models(self) -> tuple[ServingModelInfo, ...]:
        return tuple(s.info for s in self._slots.values())

    def recommend_models(self, raw_user_id: str, *, model_keys: Sequence[str] | None = None,
                         top_k: int = 10, exclude_played: bool = True, genre_filter=None,
                         max_price: float | None = None, extra_seen: Sequence[str] = ()) -> RecommendationComparison:
        start = perf_counter()
        user = validate_id(raw_user_id, "raw_user_id")
        k = validate_top_k(top_k)
        if not isinstance(exclude_played, bool):
            raise InvalidParameterError("exclude_played must be a boolean.")
        if max_price is not None and not isinstance(max_price, Real):
            raise InvalidParameterError("max_price must be a finite non-negative number.")
        criteria = parse_filter_criteria(genre_filter, max_price)
        seen = normalize_extra_seen(extra_seen)
        keys = self.available_models if model_keys is None else _keys(model_keys)
        if any(key not in self._slots for key in keys):
            raise InvalidParameterError("Unknown model key.")
        outcomes = tuple(_invoke(self._slots[key], user, k, exclude_played, criteria, seen) for key in keys)
        scope, note = _scope(outcomes)
        return RecommendationComparison(uuid4().hex, outcomes, scope, note, "sequential", perf_counter() - start)


def load_serving_model(spec: ModelSpec, *, allow_cold_start_fallback: bool) -> ServingRecommendationProvider:
    # Import on demand to keep optional model implementations out of the DTO layer.
    from src.integration import load_serving_model as load
    return load(spec, allow_cold_start_fallback=allow_cold_start_fallback)


def load_comparison_service(config: ComparisonServiceConfig) -> ComparisonService:
    if not isinstance(config, ComparisonServiceConfig) or config.execution_mode != "sequential":
        raise ConfigurationError("Expected ComparisonServiceConfig with sequential execution.")
    if any(s.key != s.key.strip() for s in config.models):
        raise ConfigurationError("Slot keys must have no surrounding whitespace.")
    slots = []
    for spec in config.models:
        policy = spec.allow_cold_start_fallback
        slots.append(load_slot(spec.key, spec.model.model_id, spec.model.display_name, policy,
                               lambda: load_serving_model(spec.model, allow_cold_start_fallback=policy)))
    return ComparisonService(slots)
