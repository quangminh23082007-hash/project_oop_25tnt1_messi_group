"""Exercise the public Phase 2 boundary without depending on the old comparison DTO."""
from dataclasses import replace
from concurrent.futures import CancelledError

import pytest

from src.contracts import (
    ComparisonServiceConfig, ConfigurationError, InvalidParameterError, ModelSpec,
    RecommendationComparison, RecommendationResult, ServingModelSpec,
)
from src.service import model_comparison as comparison
from src.service.model_comparison import load_comparison_service
from tests.evaluation.helpers import make_legacy_fixture


def spec(key, kind="bpr", path="unused", fallback=False):
    return ServingModelSpec(key, ModelSpec(kind, key.upper(), "1", {}, "pretrained", str(path)), fallback)


class Provider:
    is_ready = True
    model_name = "engine"
    supports_catalog_filters = True

    def __init__(self, **context):
        self.provenance = {
            "source_namespace": "fixture", "mapping_fingerprint": "map1", "train_fingerprint": "train",
            "history_fingerprint": "history", "catalog_fingerprint": "catalog",
            "candidate_policy": "catalog", **context,
        }
        self.calls = []
        self.row = RecommendationResult(1, "g1", "Game", ("Action",), 0.4, 2., model_name="engine")

    def recommend_games(self, user, **kwargs):
        self.calls.append((user, kwargs))
        return [self.row]


def build(monkeypatch, *providers):
    def load(model, *, allow_cold_start_fallback):
        provider = providers[int(model.display_name)]
        if isinstance(provider, BaseException):
            raise provider
        return provider

    monkeypatch.setattr(comparison, "load_serving_model", load)
    return load_comparison_service(ComparisonServiceConfig(tuple(spec(str(i)) for i in range(len(providers)))))


def test_request_snapshot_order_scope_and_malformed_output(monkeypatch):
    a, b, bad = Provider(), Provider(), Provider(mapping_fingerprint="other")
    bad.row = replace(bad.row, rank=2)
    service = build(monkeypatch, a, FileNotFoundError("private/path"), bad, b)
    assert service.is_ready
    assert [m.status for m in service.list_models()] == ["ready", "error", "ready", "ready"]
    assert all(m.load_seconds >= 0 for m in service.list_models())
    result = service.recommend_models(" u ", model_keys=["3", "2", "1", "0"], extra_seen=["g0", "g0"],
                                      genre_filter=iter(["Action"]), max_price=3.)
    assert isinstance(result, RecommendationComparison)
    assert result.request_id and result.total_elapsed_seconds >= 0 and result.execution_mode == "sequential"
    assert [o.model.key for o in result.outcomes] == ["3", "2", "1", "0"]
    assert [o.status for o in result.outcomes] == ["ok", "error", "error", "ok"]
    assert result.comparison_scope == "matched" and "2/4" in result.comparison_note
    assert result.outcomes[1].error.phase == "recommend"
    assert result.outcomes[2].error.phase == "load" and result.outcomes[2].elapsed_seconds is None
    assert "private/path" not in result.outcomes[2].error.message
    assert a.calls == b.calls and a.calls[0][0] == "u"
    assert a.calls[0][1]["extra_seen"] == ("g0",)
    assert a.calls[0][1]["genre_filter"] == ("action",)
    assert service.recommend_models("u", model_keys=["1", "0"]).comparison_scope == "unknown"


def test_scope_incomplete_or_different_context(monkeypatch):
    service = build(monkeypatch, Provider(), Provider(catalog_fingerprint=None),
                    Provider(history_fingerprint="other"))
    assert service.recommend_models("u", model_keys=["0", "1"]).comparison_scope == "unknown"
    assert service.recommend_models("u").comparison_scope == "independent"


def test_malformed_request_does_not_dispatch(monkeypatch):
    good = Provider()
    service = build(monkeypatch, good)
    for params in ({"model_keys": []}, {"model_keys": ["0", "0"]}, {"model_keys": ["bad"]},
                   {"top_k": True}, {"max_price": float("inf")}, {"extra_seen": "g0"}):
        with pytest.raises(InvalidParameterError):
            service.recommend_models("user", **params)
    assert not good.calls
    with pytest.raises(ConfigurationError):
        load_comparison_service(ComparisonServiceConfig((spec("0"),), "parallel"))
    with pytest.raises(CancelledError):
        build(monkeypatch, CancelledError())


def test_all_load_failures_are_still_selectable():
    service = load_comparison_service(ComparisonServiceConfig((spec("a", "unknown"), spec("b", "other"))))
    assert not service.is_ready
    result = service.recommend_models("user")
    assert [o.model.key for o in result.outcomes] == ["a", "b"]
    assert all(o.error.phase == "load" and not o.recommendations for o in result.outcomes)


def test_empty_error_message_cannot_break_other_slots(monkeypatch):
    service = build(monkeypatch, ConfigurationError("  "), Provider())
    failed, good = service.recommend_models("user").outcomes
    assert failed.error.phase == "load" and failed.error.message.strip()
    assert good.status == "ok"


def test_unsupported_filter_is_a_single_failure(monkeypatch):
    without = Provider()
    without.supports_catalog_filters = False
    result = build(monkeypatch, without, Provider()).recommend_models("u", genre_filter="Action")
    assert [o.status for o in result.outcomes] == ["error", "ok"]
    assert not without.calls


@pytest.mark.parametrize("timeout", ["off", "20"])
def test_real_cpu_slots_share_arrays_but_not_fallback_or_history(tmp_path, monkeypatch, timeout):
    monkeypatch.setenv("RECSYS_COMPARISON_TIMEOUT_SECONDS", timeout)
    fixture = make_legacy_fixture(tmp_path)
    path = fixture["bundles"]["bpr"]
    service = load_comparison_service(ComparisonServiceConfig((
        spec("allow", path=path, fallback=True), spec("deny", path=path),
        spec("wrong-kind", kind="text_bpr", path=path),
    )))
    result = service.recommend_models("new-user", extra_seen=("g0",), top_k=2)
    allowed, denied, wrong = result.outcomes
    assert allowed.status == "ok" and allowed.fallback_used
    assert len(allowed.recommendations) == 2
    assert all(r.game_id != "g0" and r.is_fallback and r.model_name == "Popularity"
               for r in allowed.recommendations)
    assert denied.error.phase == "recommend" and denied.error.code == "UnknownUserError"
    assert wrong.error.phase == "load"
    assert result.comparison_scope == "unknown"
    warm = service.recommend_models(fixture["user_ids"][0], model_keys=["deny", "allow"])
    assert warm.comparison_scope == "matched"
    assert all(o.status == "ok" and o.fallback_used is False for o in warm.outcomes)


def test_direct_serving_model_normalizes_raw_filters_and_snapshot(tmp_path, monkeypatch):
    import json
    from src.integration import load_serving_model

    monkeypatch.setenv("RECSYS_COMPARISON_TIMEOUT_SECONDS", "off")
    fixture = make_legacy_fixture(tmp_path)
    folder = fixture["bundles"]["bpr"]
    path = folder / "model_info.json"
    meta = json.loads(path.read_text(encoding="utf8"))
    for game in ("g3", "g4"):
        meta["catalog"][game]["genres"] = ["Action"]
    path.write_text(json.dumps(meta), encoding="utf8")
    model = load_serving_model(spec("BPR", path=folder).model, allow_cold_start_fallback=True)
    rows = model.recommend_games(fixture["user_ids"][0], genre_filter="Action", extra_seen=["g3"])
    assert [row.game_id for row in rows] == ["g4"]


def test_large_valid_top_k_does_not_overflow_output_validation(monkeypatch):
    from sys import maxsize
    result = build(monkeypatch, Provider()).recommend_models("user", top_k=maxsize)
    assert result.outcomes[0].status == "ok"
    assert len(result.outcomes[0].recommendations) == 1


@pytest.mark.parametrize("invalid", [
    {"rank": 0}, {"rank": 2}, {"predicted_score": float("nan")},
    {"predicted_score": float("inf")}, {"is_fallback": True}, {"model_name": "another"},
])
def test_malformed_recommendation_isolated_from_valid_model(monkeypatch, invalid):
    bad = Provider()
    bad.row = replace(bad.row, **invalid)
    result = build(monkeypatch, bad, Provider()).recommend_models("user")
    assert [o.status for o in result.outcomes] == ["error", "ok"]
    assert result.outcomes[0].error.phase == "recommend"
