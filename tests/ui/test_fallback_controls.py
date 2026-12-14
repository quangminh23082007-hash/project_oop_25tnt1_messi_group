"""Exercise the fallback controls together on the production Streamlit entry point."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest, local_script_runner

from src.ui import bootstrap
from src.ui.service_adapter import UIServiceAdapter


APP_PATH = Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py"
RECOMMEND = "rec_allow_fallback"
BENCHMARK = "benchmark_fallback"


@pytest.fixture(autouse=True)
def app_environment(monkeypatch):
    monkeypatch.setenv("RECSYS_MODE", "demo")
    monkeypatch.delenv("RECSYS_BENCHMARK_SUMMARY", raising=False)
    # The views are synchronous. Avoid creating a Windows socket pair in AppTest.
    if hasattr(local_script_runner, "asyncio"):
        monkeypatch.setattr(
            local_script_runner, "asyncio", SimpleNamespace(new_event_loop=asyncio.BaseEventLoop)
        )


@pytest.fixture
def rerun(monkeypatch):
    # Fail quickly on the old loop while allowing normal widget-triggered runs.
    unexpected_rerun = Mock(side_effect=RuntimeError("Fallback controls requested a manual rerun"))
    monkeypatch.setattr(st, "rerun", unexpected_rerun)
    return unexpected_rerun


def _app():
    return AppTest.from_file(APP_PATH, default_timeout=10).run()


def _control(app, key):
    return app.checkbox(key=key) if key == RECOMMEND else app.toggle(key=key)


def _assert_policy(app, expected):
    assert not app.exception
    assert _control(app, RECOMMEND).value is expected
    assert _control(app, BENCHMARK).value is expected
    mode = app.selectbox(key="service_mode").value
    service = app.session_state["_session_services"][mode]
    assert service.allow_cold_start_fallback is expected


@pytest.mark.parametrize("first, second", [(RECOMMEND, BENCHMARK), (BENCHMARK, RECOMMEND)])
def test_fallback_controls_sync_in_both_directions(first, second, rerun):
    app = _app()
    _assert_policy(app, True)

    _control(app, first).set_value(False).run()
    rerun.assert_not_called()
    _assert_policy(app, False)

    _control(app, second).set_value(True).run()
    rerun.assert_not_called()
    _assert_policy(app, True)


def test_benchmark_control_changes_recommendation_for_cold_user(rerun):
    app = _app()
    app.selectbox(key="rec_user_select").set_value("steam_user_cold")
    app.toggle(key=BENCHMARK).set_value(False).run()
    _assert_policy(app, False)
    app.tabs[0].button[0].click().run()
    assert not app.exception
    assert any("[COLD-START]" in warning.value for warning in app.tabs[0].warning)

    app.toggle(key=BENCHMARK).set_value(True).run()
    _assert_policy(app, True)
    app.tabs[0].button[0].click().run()
    assert not app.exception
    assert any("DemoPopularityRecommender" in caption.value and "is_fallback=True" in caption.value
               for caption in app.tabs[0].caption)
    rerun.assert_not_called()


def test_fallback_controls_stay_inside_the_browser_session(rerun):
    first, second = _app(), _app()
    first.toggle(key=BENCHMARK).set_value(False).run()
    _assert_policy(first, False)
    _assert_policy(second.run(), True)

    second.checkbox(key=RECOMMEND).set_value(False).run()
    first.toggle(key=BENCHMARK).set_value(True).run()
    _assert_policy(second.run(), False)
    _assert_policy(first, True)
    rerun.assert_not_called()


def test_fallback_controls_follow_current_mode_and_disable_when_unavailable(monkeypatch, rerun):
    original_factory = bootstrap._create_ui_service

    def create_fixture_service(mode):
        if mode == "bpr":
            return UIServiceAdapter(bootstrap.create_demo_service(), mode=mode, supports_catalog_filters=False)
        if mode == "hybrid":
            return UIServiceAdapter(None, mode=mode, supports_catalog_filters=False)
        return original_factory(mode)

    monkeypatch.setattr(bootstrap, "_create_ui_service", create_fixture_service)
    app = _app()
    app.checkbox(key=RECOMMEND).set_value(False).run()
    _assert_policy(app, False)

    app.selectbox(key="service_mode").set_value("bpr").run()
    _assert_policy(app, True)

    app.selectbox(key="service_mode").set_value("hybrid").run()
    _assert_policy(app, False)
    assert app.checkbox(key=RECOMMEND).disabled
    assert app.toggle(key=BENCHMARK).disabled

    app.selectbox(key="service_mode").set_value("demo").run()
    _assert_policy(app, False)
    assert not app.checkbox(key=RECOMMEND).disabled
    assert not app.toggle(key=BENCHMARK).disabled
    rerun.assert_not_called()
