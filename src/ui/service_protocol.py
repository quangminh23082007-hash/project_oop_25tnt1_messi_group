from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from src.contracts.dto import ComparisonResult, GameItem, RecommendationResult


class UIRecommendationService(Protocol):
    """Small service surface consumed by the Streamlit application."""

    @property
    def model_name(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...

    @property
    def allow_cold_start_fallback(self) -> bool: ...

    @allow_cold_start_fallback.setter
    def allow_cold_start_fallback(self, value: bool) -> None: ...

    @property
    def supports_catalog_filters(self) -> bool: ...

    @property
    def supports_price_filter(self) -> bool: ...

    @property
    def price_currency(self) -> Optional[str]: ...

    def recommend_games(
        self,
        raw_user_id: str,
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: Optional[float] = None,
    ) -> Sequence[RecommendationResult]: ...

    def recommend_baseline(
        self,
        raw_user_id: Optional[str] = None,
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: Optional[float] = None,
    ) -> Sequence[RecommendationResult]: ...

    def get_user_played_games(self, raw_user_id: str) -> Sequence[GameItem]: ...

    def get_game_details(self, raw_game_id: str) -> GameItem: ...

    def get_available_user_ids(self, limit: Optional[int] = None) -> Sequence[str]: ...

    def get_available_game_ids(self) -> Sequence[str]: ...

    def get_available_genres(self) -> Sequence[str]: ...


@runtime_checkable
class UIComparisonService(Protocol):
    """Optional comparison capability; legacy single-model services need not implement it."""

    @property
    def supports_model_comparison(self) -> bool: ...

    @property
    def available_models(self) -> tuple[str, ...]: ...

    def compare_recommendations(
        self,
        raw_user_id: str,
        model_names: Sequence[str],
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: Optional[float] = None,
        *, extra_seen: Optional[Sequence[str]] = None,
    ) -> ComparisonResult: ...


__all__ = ["UIRecommendationService", "UIComparisonService"]
