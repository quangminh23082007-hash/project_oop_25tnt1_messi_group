import pytest
from src.contracts.dto import GameItem, RecommendationResult
from src.contracts.exceptions import (
    ColdStartError,
    ConfigurationError,
    UnknownItemError,
    UnknownUserError,
)
from src.ui.bootstrap import (
    SERVICE_MODES,
    create_demo_service,
    default_service_mode,
    get_service,
)
from src.ui.components.error_handler import handle_ui_error
from src.ui.data import game_id_options, genre_options, user_id_options


def test_bootstrap_service_contract():
    service = create_demo_service()
    assert service.is_ready
    assert service.model_name != ""
    assert service.allow_cold_start_fallback is True


def test_mode_aware_bootstrap_defaults_to_demo(monkeypatch):
    monkeypatch.delenv("RECSYS_MODE", raising=False)
    assert SERVICE_MODES == ("demo", "bpr", "text-bpr", "lightgcn", "hybrid", "best")
    assert default_service_mode() == "demo"

    service = get_service("demo")
    assert service.mode == "demo"
    assert service.is_ready
    assert service.supports_catalog_filters is True


def test_invalid_environment_mode_fails_clearly(monkeypatch):
    monkeypatch.setenv("RECSYS_MODE", "not-a-model")
    with pytest.raises(ConfigurationError, match="RECSYS_MODE"):
        default_service_mode()


def test_ui_option_provider_error_is_not_hidden_as_empty_results():
    class Broken:
        def get_available_user_ids(self, limit=12):
            raise ValueError("backend failure")

    with pytest.raises(ValueError, match="backend failure"):
        user_id_options(Broken())

    with pytest.raises(ConfigurationError, match="get_available_genres"):
        genre_options(object())


def test_ui_dynamic_data_discovery():
    service = create_demo_service()
    users = user_id_options(service)
    genres = genre_options(service)
    games = game_id_options(service)

    assert len(users) > 0
    assert "steam_user_101" in users
    assert len(genres) > 0
    assert "Action" in genres
    assert len(games) > 0
    assert "570" in games


def test_recommend_baseline_contract():
    service = create_demo_service()
    baseline = service.recommend_baseline(raw_user_id="steam_user_101", top_k=3)
    assert len(baseline) <= 3
    for res in baseline:
        assert isinstance(res, RecommendationResult)
        assert res.is_fallback is True
        assert res.rank >= 1
        assert res.game_id != ""


def test_handle_ui_error_catches_recsys_exceptions():
    @handle_ui_error
    def raise_unknown_user():
        raise UnknownUserError("User not found")

    @handle_ui_error
    def raise_cold_start():
        raise ColdStartError("No positive interactions")

    @handle_ui_error
    def raise_unknown_item():
        raise UnknownItemError("Game not found")

    raise_unknown_user()
    raise_cold_start()
    raise_unknown_item()
