"""UI acceptance cases for the PR #22 retrained serving modes."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest, local_script_runner


@pytest.fixture(autouse=True)
def idle_apptest_loop(monkeypatch):
    # These views are synchronous; avoid an unnecessary Windows socket pair.
    if hasattr(local_script_runner, "asyncio"):
        monkeypatch.setattr(
            local_script_runner, "asyncio", SimpleNamespace(new_event_loop=asyncio.BaseEventLoop)
        )


@pytest.mark.parametrize("mode", ["hybrid", "best"])
def test_retrained_modes_use_the_shared_service_factory(monkeypatch, mode):
    import src.integration as integration
    from src.ui.bootstrap import _create_ui_service, default_service_mode

    expected = object()
    calls = []
    monkeypatch.setattr(integration, "create_real_service", lambda selected: calls.append(selected) or expected)
    monkeypatch.setenv("RECSYS_MODE", mode)
    assert default_service_mode() == mode
    assert _create_ui_service(mode) is expected
    assert calls == [mode]


def retrained_recommendation_app():
    from src.contracts.dto import RecommendationResult
    from src.ui.bootstrap import create_demo_service
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.recommend_view import render_recommend_view

    adapter = UIServiceAdapter(
        create_demo_service(), mode="hybrid", supports_catalog_filters=True,
        supports_price_filter=False, price_currency=None,
    )
    adapter.get_available_genres = lambda: []
    adapter.recommend_games = lambda **kwargs: [RecommendationResult(
        rank=1, game_id="292030", title="The Witcher 3", genres=(),
        predicted_score=0.4, model_name="Content", is_fallback=True,
    )]
    render_recommend_view(adapter)


def test_retrained_filters_are_disabled_without_verified_metadata_and_sources_are_preserved():
    app = AppTest.from_function(retrained_recommendation_app, default_timeout=15).run()
    assert not app.exception
    assert app.checkbox(key="rec_limit_price").disabled
    assert app.multiselect(key="rec_genres").disabled
    app.button[0].click().run()
    assert not app.exception
    assert any("Nguồn điểm: Content · is_fallback=True" in caption.value for caption in app.caption)
    assert any("Nguồn đề xuất thay thế: Content" in info.value for info in app.info)
    assert not any("mô hình phổ biến" in info.value for info in app.info)


def fallback_control_app():
    from src.ui.bootstrap import get_service
    from src.ui.views.recommend_view import render_recommend_view
    render_recommend_view(get_service("demo"))


def test_single_model_fallback_control_stays_in_its_browser_session():
    first = AppTest.from_function(fallback_control_app, default_timeout=15).run()
    second = AppTest.from_function(fallback_control_app, default_timeout=15).run()
    first.checkbox(key="rec_allow_fallback").uncheck().run()
    second.run()
    assert not first.exception and not second.exception
    assert first.session_state["_session_services"]["demo"].allow_cold_start_fallback is False
    assert second.session_state["_session_services"]["demo"].allow_cold_start_fallback is True
    first.selectbox(key="rec_user_select").set_value("steam_user_cold")
    first.button[0].click().run()
    assert not first.exception
    assert any("COLD-START" in warning.value for warning in first.warning)


@pytest.mark.parametrize("mode", ["hybrid", "best"])
def test_missing_retrained_mode_keeps_comparison_and_other_modes_accessible(monkeypatch, mode):
    import src.ui.bootstrap as bootstrap
    from src.ui.service_adapter import UIServiceAdapter

    def factory(selected):
        if selected == "demo":
            return UIServiceAdapter(
                bootstrap.create_demo_service(), mode="demo", supports_catalog_filters=True,
            )
        return UIServiceAdapter(
            None, mode=selected, supports_catalog_filters=False, supports_price_filter=False,
            price_currency=None,
            comparison_service_factory=bootstrap.create_demo_service,
            comparison_model_names=("DemoBPRRecommender", "DemoPopularityRecommender"),
            unavailable_reason=f"Missing {selected} manifest in artifacts/full_retrain_v1/models",
        )

    monkeypatch.setenv("RECSYS_MODE", mode)
    monkeypatch.setattr(bootstrap, "get_service", factory)
    entrypoint = Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=15).run()
    assert not app.exception
    assert "So sánh model" in [tab.label for tab in app.tabs]
    assert len(app.multiselect(key="compare_models").value) == 2
    assert app.checkbox(key="rec_limit_price").disabled
    # A selected-mode error must not stop Streamlit before comparison renders.
    assert any("chưa khả dụng" in warning.value for warning in app.warning)
    app.selectbox(key="service_mode").set_value("demo").run()
    assert not app.exception
    assert app.selectbox(key="service_mode").value == "demo"
    assert not app.checkbox(key="rec_limit_price").disabled


def test_best_header_names_the_selected_checkpoint(monkeypatch):
    import src.ui.bootstrap as bootstrap
    from src.ui.service_adapter import UIServiceAdapter

    adapter = UIServiceAdapter(
        bootstrap.create_demo_service(), mode="best", supports_catalog_filters=True,
        supports_price_filter=False, price_currency=None,
    )
    adapter.selected_model_name = "LightGCN"
    adapter.checkpoint_source = "full_retrain_v1"
    monkeypatch.setenv("RECSYS_MODE", "best")
    monkeypatch.setattr(bootstrap, "get_service", lambda mode: adapter)
    entrypoint = Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=15).run()
    assert not app.exception
    assert any("Best theo validation · LightGCN · full_retrain_v1" in c.value for c in app.caption)
