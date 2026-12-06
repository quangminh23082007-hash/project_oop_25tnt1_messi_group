import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1 import local_script_runner

from src.contracts.exceptions import ConfigurationError
from src.ui.service_adapter import UIServiceAdapter


@pytest.fixture(autouse=True)
def idle_apptest_loop(monkeypatch):
    # These synchronous views never drive an async loop. AppTest only installs
    # and closes it. Use a socket-free idle loop so Windows localhost policy
    # cannot block the test runner while creating its self-pipe. Async code is
    # deliberately outside this fixture's coverage.
    if hasattr(local_script_runner, "asyncio"):
        monkeypatch.setattr(
            local_script_runner, "asyncio", SimpleNamespace(new_event_loop=asyncio.BaseEventLoop)
        )


def comparison_app():
    from src.ui.bootstrap import DemoRecommender, create_demo_service
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    class BrokenModel(DemoRecommender):
        def score_items(self, user_id, item_ids):
            raise RuntimeError("unavailable backend")

    service = create_demo_service()
    service.register_model("Broken", BrokenModel())
    adapter = UIServiceAdapter(service, mode="demo", supports_catalog_filters=True)
    render_compare_view(adapter)


def legacy_app():
    from types import SimpleNamespace
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    render_compare_view(UIServiceAdapter(
        SimpleNamespace(model_name="Legacy BPR"), mode="bpr", supports_catalog_filters=False
    ))


def unavailable_primary_app():
    import numpy as np
    from src.contracts.dto import RecommendationResult
    from src.service.pretrained_comparison import PretrainedComparisonMetadata, PretrainedComparisonService
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    class LoadedModel:
        model_name = "text_bpr"
        provenance = {"data_fingerprint": "fp"}
        _users = {"u0": 0}
        _items = ("g0", "g1")
        _seen = np.asarray([[0, 0]], dtype=np.int64)

        @property
        def comparison_metadata(self):
            return PretrainedComparisonMetadata(self.provenance, self._users, self._items, self._seen)
        allow_cold_start_fallback = True

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return [RecommendationResult(
                rank=1, game_id="g1", title="Game 1", genres=(), predicted_score=0.5,
            )]

    backend = PretrainedComparisonService(
        {"TextBPR": LoadedModel()},
        model_errors={"BPR": ("FileNotFoundError", "BPR bundle is missing")},
    )
    adapter = UIServiceAdapter(
        None,
        mode="bpr",
        supports_catalog_filters=False,
        comparison_service_factory=lambda: backend,
        comparison_model_names=("BPR", "TextBPR"),
        unavailable_reason="BPR bundle is missing",
    )
    render_compare_view(adapter)


def test_comparison_ui_keeps_successes_when_one_model_fails():
    app = AppTest.from_function(comparison_app).run()
    app.multiselect(key="compare_models").set_value([
        "DemoBPRRecommender", "Broken", "DemoPopularityRecommender",
    ])
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert len(app.error) == 1
    assert "ModelExecutionError" in app.error[0].value
    assert [header.value for header in app.subheader][1:] == [
        "DemoBPRRecommender", "Broken", "DemoPopularityRecommender",
    ]
    assert sum(caption.value == "4 đề xuất" for caption in app.caption) == 2


def test_comparison_ui_rejects_cold_start_with_one_message():
    app = AppTest.from_function(comparison_app).run()
    app.selectbox(key="compare_user_select").set_value("steam_user_cold")
    app.checkbox(key="compare_limit_price").set_value(True).run()
    app.number_input(key="compare_max_price").set_value(0.0)
    app.multiselect(key="compare_genres").set_value(["RPG"])
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert not app.error
    assert len(app.warning) == 1
    assert "chọn user khác" in app.warning[0].value
    assert len(app.subheader) == 1


def test_comparison_ui_shared_invalid_input_and_empty_selection():
    app = AppTest.from_function(comparison_app).run()
    app.checkbox(key="compare_custom").set_value(True).run()
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert len(app.warning) == 1
    assert "raw_user_id" in app.warning[0].value
    app.multiselect(key="compare_models").set_value([]).run()
    assert app.button(key="compare_submit").disabled


def test_legacy_service_does_not_advertise_unsupported_comparison():
    adapter = UIServiceAdapter(object(), mode="bpr", supports_catalog_filters=False)
    assert not adapter.supports_model_comparison
    assert adapter.available_models == ()
    with pytest.raises(ConfigurationError, match="does not support"):
        adapter.compare_recommendations("u0", ["BPR"])
    app = AppTest.from_function(legacy_app).run()
    assert not app.exception
    assert len(app.info) == 1
    assert not app.button


def test_comparison_ui_works_when_selected_primary_bundle_is_unavailable():
    app = AppTest.from_function(unavailable_primary_app).run()
    app.text_input(key="compare_user_input").set_value("u0")
    app.button(key="compare_submit").click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert "BPR bundle is missing" in app.error[0].value
    assert "TextBPR" in [header.value for header in app.subheader]


def test_backend_with_method_but_no_model_registry_is_unsupported():
    adapter = UIServiceAdapter(
        SimpleNamespace(compare_recommendations=lambda **kwargs: None),
        mode="bpr", supports_catalog_filters=False,
    )
    assert not adapter.supports_model_comparison
    assert adapter.available_models == ()
    with pytest.raises(ConfigurationError, match="does not support"):
        adapter.compare_recommendations("u0", ["BPR"])


def test_main_app_exposes_comparison_tab(monkeypatch):
    monkeypatch.setenv("RECSYS_MODE", "demo")
    entrypoint = Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=10).run()
    assert not app.exception
    assert "So sánh model" in [tab.label for tab in app.tabs]
    assert app.multiselect(key="compare_models").value == [
        "DemoBPRRecommender", "DemoPopularityRecommender",
    ]
