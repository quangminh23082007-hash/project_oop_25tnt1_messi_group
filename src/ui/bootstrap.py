from __future__ import annotations

import os
import numpy as np
import streamlit as st

from src.contracts.dto import GameItem, Interaction
from src.contracts.exceptions import ConfigurationError
from src.contracts.interfaces import BaseRecommender
from src.pretrained_catalog import PRETRAINED_MODELS
from src.service.pretrained import PretrainedDatasetProxy
from src.service.recommendation_service import RecommendationService
from src.ui.service_adapter import UIServiceAdapter
from src.ui.service_protocol import UIRecommendationService


class DemoMapper:
    def __init__(self, raw_ids: list[str]) -> None:
        self._raw_ids = list(raw_ids)
        self.size = len(raw_ids)
        self._to_idx = {r: i for i, r in enumerate(raw_ids)}

    def contains_raw(self, raw_id: str) -> bool:
        return raw_id in self._to_idx

    def to_idx(self, raw_id: str) -> int:
        return self._to_idx[raw_id]

    def to_raw(self, index: int) -> str:
        return self._raw_ids[index]


class DemoRecommender(BaseRecommender):
    def __init__(self, name: str = "DemoBPRRecommender") -> None:
        super().__init__(name)
        self._is_fitted = True
        self._num_users = 5
        self._num_items = 6
        self._mapping_fingerprint = "demo-mfp"
        self._train_fingerprint = "demo-train-fp"

    def fit(self, train_dataset, *, validation_score=None, item_features=None, verbose=False):
        self._is_fitted = True
        return self

    def score_items(self, user_id: int, item_ids) -> np.ndarray:
        ids = np.asarray(item_ids, dtype=np.int64)
        scores = np.array([4.2, 3.8, 3.5, 2.9, 2.1, 1.5], dtype=float)
        return scores[ids]

    def config(self) -> dict:
        return {"model": "DemoBPR", "factors": 16}


class DemoPopularityRecommender(BaseRecommender):
    def __init__(self, name: str = "DemoPopularityRecommender") -> None:
        super().__init__(name)
        self._is_fitted = True
        self._num_users = 5
        self._num_items = 6
        self._mapping_fingerprint = "demo-mfp"
        self._train_fingerprint = "demo-train-fp"
        self._counts = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5], dtype=float)

    def fit(self, train_dataset, *, validation_score=None, item_features=None, verbose=False):
        self._is_fitted = True
        return self

    def score_global(self, item_ids) -> np.ndarray:
        ids = np.asarray(item_ids, dtype=np.int64)
        return self._counts[ids]

    def score_items(self, user_id: int, item_ids) -> np.ndarray:
        return self.score_global(item_ids)

    def config(self) -> dict:
        return {"model": "DemoPopularity"}


def create_demo_service() -> RecommendationService:
    raw_user_ids = ["steam_user_101", "steam_user_102", "steam_user_103", "steam_user_104", "steam_user_cold"]
    raw_game_ids = ["570", "730", "1091500", "292030", "367520", "105600"]

    user_mapper = DemoMapper(raw_user_ids)
    item_mapper = DemoMapper(raw_game_ids)

    catalog = {
        "570": GameItem(item_id="570", title="Dota 2", genres=("Action", "MOBA", "Free to Play"), price=0.0, developer="Valve"),
        "730": GameItem(item_id="730", title="Counter-Strike 2", genres=("Action", "FPS", "Shooter"), price=0.0, developer="Valve"),
        "1091500": GameItem(item_id="1091500", title="Cyberpunk 2077", genres=("Action", "RPG", "Open World"), price=59.99, developer="CD PROJEKT RED"),
        "292030": GameItem(item_id="292030", title="The Witcher 3: Wild Hunt", genres=("Action", "RPG", "Open World"), price=29.99, developer="CD PROJEKT RED"),
        "367520": GameItem(item_id="367520", title="Hollow Knight", genres=("Metroidvania", "Action", "Indie"), price=14.99, developer="Team Cherry"),
        "105600": GameItem(item_id="105600", title="Terraria", genres=("Sandbox", "Adventure", "Survival"), price=9.99, developer="Re-Logic"),
    }

    user_seen = {
        0: {0, 1},       # user 101: Dota 2, CS2
        1: {1, 2},       # user 102: CS2, Cyberpunk
        2: {3},          # user 103: Witcher 3
        3: {0, 2, 3},    # user 104: Dota, Cyberpunk, Witcher
        4: {0},          # cold-start user (chỉ có negative review)
    }
    user_pos = {
        0: {0},
        1: {1, 2},
        2: {3},
        3: {2, 3},
        4: set(),        # cold-start: không có tương tác tích cực
    }

    interactions = [
        Interaction(
            user_id=user_id,
            item_id=item_id,
            rating=1.0 if item_id in user_pos.get(user_id, set()) else 0.0,
        )
        for user_id, seen_items in user_seen.items()
        for item_id in sorted(seen_items)
    ]

    dataset = PretrainedDatasetProxy(
        user_mapper=user_mapper,
        item_mapper=item_mapper,
        catalog=catalog,
        user_seen_items=user_seen,
        user_positive_items=user_pos,
        mapping_fingerprint="demo-mfp",
        fingerprint="demo-train-fp",
        interactions=interactions,
    )

    model = DemoRecommender()
    fallback_model = DemoPopularityRecommender()

    svc = RecommendationService(
        model=model,
        fallback_model=fallback_model,
        allow_cold_start_fallback=True,
        train_dataset=dataset,
        model_registry={model.name: model, fallback_model.name: fallback_model},
    )
    return svc


# Hybrid and Best have their own manifest-based loaders; the legacy registry
# remains the source of the independently comparable pretrained checkpoints.
SERVICE_MODES = ("demo", *PRETRAINED_MODELS, "hybrid", "best")


def default_service_mode() -> str:
    configured = os.getenv("RECSYS_MODE", "demo").strip().lower()
    if configured not in SERVICE_MODES:
        raise ConfigurationError(
            f"Invalid RECSYS_MODE={configured!r}. Choose one of: {', '.join(SERVICE_MODES)}."
        )
    return configured


def get_service(mode: str = "demo") -> UIRecommendationService:
    """Keep one adapter per browser session; check bundle stability on every rerun."""
    from src.integration import assert_bundle_inventory_unchanged

    assert_bundle_inventory_unchanged()
    normalized = str(mode).strip().lower()
    services = st.session_state.setdefault("_session_services", {})
    if normalized not in services:
        services[normalized] = _create_ui_service(normalized)
    return services[normalized]


def _create_ui_service(mode: str) -> UIRecommendationService:
    """Return the UI service for the selected demo or pretrained mode."""
    normalized = str(mode).strip().lower()
    if normalized == "demo":
        return UIServiceAdapter(
            create_demo_service(),
            mode="demo",
            supports_catalog_filters=True,
        )
    if normalized in SERVICE_MODES:
        from src.integration import create_real_service

        return create_real_service(normalized)
    raise ValueError(f"Unknown service mode: {mode!r}")
