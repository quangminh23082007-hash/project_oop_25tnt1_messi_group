from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from src.contracts.dto import ComparisonResult
from src.contracts.exceptions import ConfigurationError
from src.service.validators import normalize_extra_seen


class UIServiceAdapter:
    """Normalize demo and pretrained services for the Streamlit UI."""

    def __init__(
        self,
        service: Any,
        *,
        mode: str,
        supports_catalog_filters: bool,
        supports_price_filter: Optional[bool] = None,
        price_currency: Optional[str] = "USD",
        comparison_service_factory: Optional[Callable[[], Any]] = None,
        comparison_model_names: Sequence[str] = (),
        unavailable_reason: Optional[str] = None,
        benchmark_identity_provider=None,
        feedback_provider: Optional[Callable[[str], dict[str, bool]]] = None,
    ) -> None:
        self._benchmark_identity_provider = benchmark_identity_provider
        self._feedback_provider = feedback_provider
        self._service = service
        self.mode = mode
        self._supports_catalog_filters = supports_catalog_filters
        self._supports_price_filter = (
            supports_catalog_filters if supports_price_filter is None else supports_price_filter
        )
        self.price_currency = price_currency
        self._comparison_service_factory = comparison_service_factory
        self._comparison_model_names = tuple(comparison_model_names)
        self._comparison_service: Any = None
        self._unavailable_reason = unavailable_reason

    def _require_service(self) -> Any:
        if self._service is None:
            reason = self._unavailable_reason or "The selected recommendation model is unavailable."
            raise ConfigurationError(reason)
        return self._service

    @property
    def model_name(self) -> str:
        if self._service is None:
            return f"{self.mode.upper()} (unavailable)"
        return str(self._service.model_name)

    @property
    def is_ready(self) -> bool:
        if self._service is None:
            return False
        return bool(getattr(self._service, "is_ready", True))

    @property
    def allow_cold_start_fallback(self) -> bool:
        if self._service is None:
            return False
        return bool(self._service.allow_cold_start_fallback)

    @allow_cold_start_fallback.setter
    def allow_cold_start_fallback(self, value: bool) -> None:
        self._require_service().allow_cold_start_fallback = value

    @property
    def supports_catalog_filters(self) -> bool:
        return self._supports_catalog_filters

    @property
    def supports_price_filter(self) -> bool:
        return self._supports_price_filter

    @property
    def supports_model_comparison(self) -> bool:
        models = getattr(self._service, "available_models", None)
        return (
            callable(getattr(self._service, "compare_recommendations", None))
            and isinstance(models, Sequence)
            and not isinstance(models, (str, bytes))
        ) or (
            callable(self._comparison_service_factory)
            and len(self._comparison_model_names) >= 2
        )

    @property
    def available_models(self) -> tuple[str, ...]:
        if not self.supports_model_comparison:
            return ()
        if self._comparison_service_factory is not None:
            return self._comparison_model_names
        return tuple(self._service.available_models)

    def get_catalog_options(self) -> dict[str, str]:
        service = self._require_service()
        if not hasattr(self, "_catalog_options"):
            self._catalog_options = {
                gid: f"{service.get_game_details(gid).title} · {gid}"
                for gid in service.get_available_game_ids()
            }
        return self._catalog_options

    def get_user_feedback(self, raw_user_id: str) -> dict[str, bool]:
        provider = self._feedback_provider or getattr(self._service, "get_user_feedback", None)
        return provider(raw_user_id) if callable(provider) else {}

    def get_benchmark_identities(self):
        return self._benchmark_identity_provider() if self._benchmark_identity_provider else {}

    def get_interaction_snapshot(self, raw_user_id):
        provider = getattr(self._service, "get_interaction_snapshot", None)
        return provider(raw_user_id) if callable(provider) else ()

    def compare_recommendations(
        self,
        raw_user_id: str,
        model_names: Sequence[str],
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: Optional[float] = None,
        *, extra_seen=None,
    ) -> ComparisonResult:
        if not self.supports_model_comparison:
            raise ConfigurationError("This service does not support model comparison.")
        backend = self._service
        if self._comparison_service_factory is not None:
            if self._comparison_service is None:
                self._comparison_service = self._comparison_service_factory()
            backend = self._comparison_service
        snapshot = normalize_extra_seen(self.get_interaction_snapshot(raw_user_id) if extra_seen is None else extra_seen)
        history_arguments = {"extra_seen": snapshot} if snapshot else {}
        return backend.compare_recommendations(
            raw_user_id=raw_user_id,
            model_names=model_names,
            top_k=top_k,
            exclude_played=exclude_played,
            genre_filter=genre_filter,
            max_price=max_price,
            **history_arguments,
        )

    def __getattr__(self, name: str) -> Any:
        if self._service is None:
            # Let list controls render empty and allow the comparison tab to
            # accept a manually entered user ID when the primary bundle failed.
            if name in {"get_available_user_ids", "get_available_game_ids", "get_available_genres"}:
                return lambda *args, **kwargs: []
            self._require_service()
        return getattr(self._service, name)


__all__ = ["UIServiceAdapter"]
