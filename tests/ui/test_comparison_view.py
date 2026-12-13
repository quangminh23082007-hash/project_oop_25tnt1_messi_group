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
                model_name=self.model_name,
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
    app = AppTest.from_function(comparison_app, default_timeout=15).run()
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


def test_comparison_results_survive_rerun_and_clear_when_input_changes():
    app = AppTest.from_function(comparison_app, default_timeout=15).run()
    app.multiselect(key="compare_models").set_value(["DemoBPRRecommender", "Broken"])
    app.button(key="compare_submit").click().run()
    assert len(app.subheader) == 3 and len(app.error) == 1
    saved = app.session_state["compare_saved_result"]
    app.run()
    assert not app.exception and len(app.subheader) == 3 and len(app.error) == 1
    assert app.session_state["compare_saved_result"] == saved
    app.slider(key="compare_top_k").set_value(2).run()
    assert len(app.subheader) == 1 and not app.error
    assert "compare_saved_result" not in app.session_state


def history_comparison_app():
    import streamlit as st
    from src.ui.bootstrap import create_demo_service
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view
    backend = create_demo_service()
    backend.get_interaction_snapshot = lambda user: tuple(st.session_state.get("history", ()))
    render_compare_view(UIServiceAdapter(backend, mode="demo", supports_catalog_filters=True))


def test_comparison_results_invalidate_on_new_interaction():
    app = AppTest.from_function(history_comparison_app, default_timeout=15).run()
    app.button(key="compare_submit").click().run()
    assert len(app.subheader) == 3
    app.session_state["history"] = ["1091500"]
    app.run()
    assert not app.exception and len(app.subheader) == 1
    app.button(key="compare_submit").click().run()
    assert not app.exception and len(app.subheader) == 3
    result = app.session_state["compare_saved_result"][1]
    assert app.session_state["compare_saved_result"][0][-1] == ("1091500",)
    assert all(r.game_id != "1091500" for entry in result.outcomes for r in entry.recommendations)


def test_comparison_ui_preserves_cold_start_columns_and_empty_results():
    app = AppTest.from_function(comparison_app, default_timeout=15).run()
    app.selectbox(key="compare_user_select").set_value("steam_user_cold")
    app.checkbox(key="compare_limit_price").set_value(True).run()
    app.number_input(key="compare_max_price").set_value(0.0)
    app.multiselect(key="compare_genres").set_value(["RPG"])
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert not app.error
    assert not app.warning
    assert len(app.subheader) == 4
    result = app.session_state["compare_saved_result"][1]
    assert all(o.status == "ok" and o.recommendations == () for o in result.outcomes)
    app.checkbox(key="compare_limit_price").uncheck().run()
    app.button(key="compare_submit").click().run()
    assert any("dự phòng" in info.value for info in app.info)


def test_comparison_ui_shared_invalid_input_and_empty_selection():
    app = AppTest.from_function(comparison_app, default_timeout=15).run()
    user = app.selectbox(key="compare_user_select")
    assert user.proto.accept_new_options
    user.options.append(" ")
    user.set_value(" ")
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert len(app.warning) == 1
    assert "raw_user_id" in app.warning[0].value
    app.selectbox(key="compare_user_select").select_index(0)
    app.multiselect(key="compare_models").set_value([]).run()
    assert app.button(key="compare_submit").disabled


def test_legacy_service_does_not_advertise_unsupported_comparison():
    adapter = UIServiceAdapter(object(), mode="bpr", supports_catalog_filters=False)
    assert not adapter.supports_model_comparison
    assert adapter.available_models == ()
    with pytest.raises(ConfigurationError, match="does not support"):
        adapter.compare_recommendations("u0", ["BPR"])
    app = AppTest.from_function(legacy_app, default_timeout=15).run()
    assert not app.exception
    assert len(app.info) == 1
    assert not app.button


def test_comparison_ui_works_when_selected_primary_bundle_is_unavailable():
    app = AppTest.from_function(unavailable_primary_app, default_timeout=15).run()
    user = app.selectbox(key="compare_user_select")
    assert user.proto.accept_new_options
    # AppTest only serializes values listed in its local frontend options.
    user.options.append("u0")
    user.set_value("u0")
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


def recommendation_app():
    import streamlit as st
    from src.ui.bootstrap import get_service
    from src.ui.views.recommend_view import render_recommend_view

    service = get_service("demo")
    original = service._service.recommend_games
    def capture(**kwargs):
        results = original(**kwargs)
        st.session_state["prices"] = [r.price for r in results]
        return results
    service.recommend_games = capture
    render_recommend_view(service)


def test_single_recommendation_ui_free_only_and_unfiltered():
    app = AppTest.from_function(recommendation_app, default_timeout=15).run()
    app.checkbox[0].uncheck()
    app.checkbox(key="rec_limit_price").check()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["prices"]
    assert set(app.session_state["prices"]) == {0.0}
    app.checkbox(key="rec_limit_price").uncheck()
    app.button[0].click().run()
    assert not app.exception
    assert any(price > 0 for price in app.session_state["prices"])


def session_app():
    import streamlit as st
    from src.ui.bootstrap import get_service
    service = get_service("demo")
    if st.button("Disable"):
        service.allow_cold_start_fallback = False
    st.write(service.allow_cold_start_fallback)


def test_streamlit_sessions_keep_independent_fallback_on_rerun():
    first = AppTest.from_function(session_app, default_timeout=15).run()
    second = AppTest.from_function(session_app, default_timeout=15).run()
    first.button[0].click().run()
    second.run()
    assert not first.exception and not second.exception
    assert first.session_state["_session_services"]["demo"].allow_cold_start_fallback is False
    assert second.session_state["_session_services"]["demo"].allow_cold_start_fallback is True


def contract_only_app():
    from src.contracts import (
        ServingModelInfo, ServiceFailure, RecommendationComparison, ModelRecommendationOutcome,
    )
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    class Backend:
        is_ready = True

        def list_models(self):
            return (ServingModelInfo("slot", "model", "My model", "ready", False, {}, 0.1),
                    ServingModelInfo("broken", "err", "Unavailable", "error", False, {}, 0.2,
                                     ServiceFailure("load", "BundleError", "No checkpoint")))

        def recommend_models(self, raw_user_id, *, model_keys, extra_seen, **kwargs):
            assert raw_user_id == "new" and model_keys == ["slot", "broken"] and extra_seen == ()
            a, b = self.list_models()
            return RecommendationComparison("request", (
                ModelRecommendationOutcome(a, "ok", (), None, 0.1),
                ModelRecommendationOutcome(b, "error", (), None, None, b.error),
            ), "unknown", "Only one result", "sequential", 0.2)

    render_compare_view(UIServiceAdapter(Backend(), mode="test", supports_catalog_filters=False))


def test_contract_only_ui_does_not_need_the_old_registry_or_user_selector():
    app = AppTest.from_function(contract_only_app, default_timeout=15).run()
    user = app.selectbox(key="compare_user_select")
    user.options.append("new")
    user.set_value("new")
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert [header.value for header in app.subheader][1:] == ["My model", "Unavailable"]
    assert len(app.error) == 1 and "BundleError" in app.error[0].value
    assert any("Only one result" in c.value for c in app.caption)


def benchmark_app():
    from src.ui.bootstrap import get_service
    from src.ui.views.benchmark_view import render_benchmark_view
    render_benchmark_view(get_service("demo"))


@pytest.mark.parametrize("undefined", [False, True])
def test_report_ui_switches_k_to_auc_without_inventing_coverage(tmp_path, monkeypatch, undefined):
    from tests.service.test_benchmark_reader import publish
    folder = tmp_path / "fixture"
    publish(folder, undefined=undefined)
    monkeypatch.setenv("RECSYS_BENCHMARK_SUMMARY", str(folder / "summary.csv"))
    # A cold import of the Streamlit dataframe renderer can exceed AppTest's 3s default.
    app = AppTest.from_function(benchmark_app, default_timeout=15).run()
    assert not app.exception and not app.error
    assert app.selectbox(key="benchmark_k").value == 5
    app.selectbox(key="benchmark_metric").set_value("AUC").run()
    assert not app.error and not app.exception
    assert all(s.key != "benchmark_k" for s in app.selectbox)
    for table in app.dataframe[:2]:
        row = table.value.iloc[0]
        assert row["Giá trị"] == ("Không xác định" if undefined else "0.0")
        assert row["Lý do"] == ("no_negative (1)" if undefined else "")


def lazy_compare_app():
    import streamlit as st
    from src.ui.bootstrap import create_demo_service
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    st.session_state.setdefault("load_count", 0)
    backend = create_demo_service()

    def load():
        st.session_state["load_count"] += 1
        return backend

    render_compare_view(UIServiceAdapter(
        backend, mode="bpr", supports_catalog_filters=False,
        comparison_model_names=backend.available_models, comparison_service_factory=load,
    ))


def test_installed_choices_do_not_load_extra_bundles_before_submit():
    app = AppTest.from_function(lazy_compare_app, default_timeout=15).run()
    assert not app.exception and not app.error
    assert app.session_state["load_count"] == 0
    app.button(key="compare_submit").click().run()
    assert not app.exception and not app.error
    assert app.session_state["load_count"] == 1


def unavailable_comparison_app():
    from src.service.pretrained_comparison import PretrainedComparisonService
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    backend = PretrainedComparisonService({}, {
        "A": ("MissingA", "Missing bundle A"), "B": ("MissingB", "Missing bundle B"),
    })
    render_compare_view(UIServiceAdapter(backend, mode="test", supports_catalog_filters=False))


def test_unavailable_slots_still_render_in_selection_order():
    app = AppTest.from_function(unavailable_comparison_app, default_timeout=15).run()
    user = app.selectbox(key="compare_user_select")
    user.options.append("new")
    user.set_value("new")
    app.multiselect(key="compare_models").set_value(["B", "A"])
    app.button(key="compare_submit").click().run()
    assert not app.exception
    assert [header.value for header in app.subheader][1:] == ["B", "A"]
    assert [error.value for error in app.error] == ["load · MissingB · Missing bundle B",
                                                    "load · MissingA · Missing bundle A"]


def replacing_registry_app():
    import streamlit as st
    from src.ui.bootstrap import DemoRecommender, create_demo_service
    from src.ui.service_adapter import UIServiceAdapter
    from src.ui.views.compare_view import render_compare_view

    if "registry_service" not in st.session_state:
        st.session_state["registry_service"] = create_demo_service()
    backend = st.session_state["registry_service"]
    if st.button("Replace model", key="replace_model"):
        backend.register_model(backend.model_name, DemoRecommender(), replace=True)
    if st.button("Replace fallback", key="replace_fallback"):
        from src.ui.bootstrap import DemoPopularityRecommender
        backend.fallback_model = DemoPopularityRecommender()
    render_compare_view(UIServiceAdapter(backend, mode="demo", supports_catalog_filters=True))


@pytest.mark.parametrize("button", ["replace_model", "replace_fallback"])
def test_replacing_same_named_model_clears_saved_comparison(button):
    app = AppTest.from_function(replacing_registry_app, default_timeout=15).run()
    app.button(key="compare_submit").click().run()
    assert not app.exception and app.session_state["compare_saved_result"]
    app.button(key=button).click().run()
    assert not app.exception and len(app.subheader) == 1
    assert "compare_saved_result" not in app.session_state
