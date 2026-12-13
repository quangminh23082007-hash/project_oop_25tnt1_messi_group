import subprocess
import sys

import pytest

from src.integration import LegacyPretrainedComparisonAdapter
from src.service.comparison_worker import run_isolated
from src.service.pretrained import PretrainedServiceFacade
from src.service.pretrained_comparison import PretrainedComparisonService
from src.ui.service_adapter import UIServiceAdapter
from tests.service.test_pretrained import StubRealPretrainedRecommender
from tests.service.test_pretrained_comparison import StubPretrained
from tests.evaluation.helpers import make_legacy_fixture


def test_ui_adapter_uses_one_snapshot_for_both_models_and_refills_top_k():
    native = StubRealPretrainedRecommender()
    facade = PretrainedServiceFacade(native)
    seen_arguments = []

    class Model(LegacyPretrainedComparisonAdapter):
        def recommend_games(self, user, **kwargs):
            seen_arguments.append(kwargs["extra_seen"])
            # A concurrent interaction must not change this request's snapshot.
            facade.record_user_interaction(user, "g3")
            return super().recommend_games(user, **kwargs)

    comparison = PretrainedComparisonService({"BPR": Model(native), "TextBPR": Model(native)})
    adapter = UIServiceAdapter(facade, mode="bpr", supports_catalog_filters=False,
                               comparison_service_factory=lambda: comparison,
                               comparison_model_names=("BPR", "TextBPR"))
    facade.record_user_interaction("u0", "g2")
    result = adapter.compare_recommendations("u0", ["BPR", "TextBPR"], top_k=1)
    assert seen_arguments == [("g2",), ("g2",)]
    assert result.extra_seen == ("g2",)
    assert result.history_policy == "train_plus_snapshot"
    assert all(entry.recommendations[0].game_id == "g3" for entry in result.results.values())
    assert all(entry.recommendations[0].rank == 1 for entry in result.results.values())
    included = comparison.compare_recommendations("u0", ["BPR"], top_k=1,
                                                  exclude_played=False, extra_seen=("g2",))
    assert included.results["BPR"].recommendations[0].game_id == "g2"


def test_unknown_key_rejects_request_before_dispatch():
    from src.contracts.exceptions import InvalidParameterError
    from unittest.mock import patch

    provider = StubPretrained("bpr")
    service = PretrainedComparisonService({"BPR": provider})
    with patch.object(provider, "recommend_games") as recommend:
        with pytest.raises(InvalidParameterError):
            service.recommend_models("u0", model_keys=["BPR", "Missing"])
        recommend.assert_not_called()


def test_standard_comparison_refills_and_shares_history():
    from src.ui.bootstrap import create_demo_service
    service = create_demo_service()
    result = service.compare_recommendations("steam_user_101", service.available_models,
                                              top_k=1, extra_seen=("1091500",))
    assert all(len(entry.recommendations) == 1 for entry in result.results.values())
    assert all(entry.recommendations[0].game_id == "292030" for entry in result.results.values())


def test_timeout_is_per_model_and_other_results_survive():
    class Timed(StubPretrained):
        def recommend_with_timeout(self, user, *, timeout, **kwargs):
            if self.model_name == "slow":
                raise TimeoutError("deadline exceeded")
            return self.recommend_games(user, **kwargs)

    service = PretrainedComparisonService({"Slow": Timed("slow"), "Fast": Timed("fast")}, model_timeout_seconds=1)
    result = service.compare_recommendations("u0", ["Slow", "Fast"])
    assert result.results["Slow"].error_code == "ModelTimeoutError"
    assert result.results["Fast"].status == "success"


def test_hard_timeout_terminates_and_reaps_child(monkeypatch, tmp_path):
    original = subprocess.Popen
    children = []

    def slow_child(command, **kwargs):
        child = original([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", slow_child)
    with pytest.raises(TimeoutError, match="worker terminated"):
        run_isolated(tmp_path, "u0", timeout=0.5, top_k=1, exclude_played=True)
    assert len(children) == 1 and children[0].poll() is not None


def test_isolated_worker_matches_in_process_inference(tmp_path):
    from src.models.pretrained import PretrainedRecommender
    fixture = make_legacy_fixture(tmp_path)
    folder = fixture["bundles"]["bpr"]
    user = fixture["user_ids"][0]
    model = PretrainedRecommender.load(folder)
    initial = model.recommend_games(user, top_k=1)
    snapshot = (initial[0].game_id,) if initial else ()
    kwargs = dict(top_k=2, exclude_played=True, extra_seen=snapshot)
    assert run_isolated(folder, user, timeout=20, **kwargs) == model.recommend_games(user, **kwargs)



def test_default_style_deadline_keeps_other_model_running_and_limits_busy_workers(monkeypatch, tmp_path):
    from threading import Event
    from types import MappingProxyType

    import numpy as np

    from src.contracts.dto import RecommendationResult
    from src.models.pretrained import PretrainedRecommender

    release = Event()
    started = Event()
    calls = []

    def recommend(model, user, *, top_k, exclude_played):
        if model.model_name == "slow":
            calls.append(user)
            started.set()
            release.wait(timeout=5)
        return [RecommendationResult(1, "g1", "Game 1", (), 1.0, model_name=model.model_name)]

    monkeypatch.setattr(PretrainedRecommender, "recommend_games", recommend)

    def adapter(name):
        model = PretrainedRecommender()
        model.model_name = name
        model.provenance = {"data_fingerprint": "same"}
        model._users = MappingProxyType({"u0": 0})
        model._items = ("g0", "g1")
        model._seen = np.array([[0, 0]], dtype=np.int64)
        model._seen.flags.writeable = False
        return LegacyPretrainedComparisonAdapter(model, tmp_path, default_timeout_seconds=0.25)

    service = PretrainedComparisonService({"Slow": adapter("slow"), "Fast": adapter("fast")})
    try:
        for _ in range(2):
            results = service.compare_recommendations("u0", ["Slow", "Fast"]).results
            assert started.is_set()
            assert results["Slow"].error_code == "ModelTimeoutError"
            assert results["Fast"].status == "success"
        assert calls == ["u0"]
    finally:
        release.set()



def test_installed_comparison_with_format3_cpu_fixtures(monkeypatch, tmp_path):
    import src.integration as integration

    fixture = make_legacy_fixture(tmp_path, include_lightgcn=True)
    folders = {
        kind: fixture["bundles"][spec.folder] for kind, spec in integration.PRETRAINED_MODELS.items()
    }
    monkeypatch.setattr(integration, "model_dir_for", folders.__getitem__)
    monkeypatch.delenv("RECSYS_COMPARISON_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("RECSYS_COMPARISON_DATA_FINGERPRINT", fixture["fingerprint"])
    user = fixture["user_ids"][0]
    session = integration.create_real_service("bpr")
    names = ["BPR", "TextBPR", "LightGCN"]
    seen = {game.item_id for game in session.get_user_played_games(user)}
    first = session.compare_recommendations(user, names, top_k=2)
    assert all(entry.status == "success" and len(entry.recommendations) == 2 for entry in first.results.values())
    new_seen = first.results["BPR"].recommendations[0].game_id
    session.record_user_interaction(user, new_seen)
    second = session.compare_recommendations(user, names, top_k=2)
    for entry in second.results.values():
        assert entry.status == "success" and len(entry.recommendations) == 2
        assert not {row.game_id for row in entry.recommendations} & (seen | {new_seen})
    another_session = integration.create_real_service("bpr")
    assert another_session.get_interaction_snapshot(user) == ()
