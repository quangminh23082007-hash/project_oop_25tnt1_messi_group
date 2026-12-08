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


def test_unknown_model_preserves_success_and_requested_order():
    service = PretrainedComparisonService({"BPR": StubPretrained("bpr")})
    result = service.compare_recommendations("u0", ["Missing", "BPR"])
    assert tuple(result.results) == ("Missing", "BPR")
    assert result.results["Missing"].error_code == "ConfigurationError"
    assert result.results["BPR"].status == "success"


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
