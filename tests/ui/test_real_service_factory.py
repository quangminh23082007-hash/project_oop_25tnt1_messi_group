import json
from pathlib import Path

import numpy as np
import pytest

import src.integration as integration
from src.contracts.exceptions import ConfigurationError
from src.ui.bootstrap import get_service


class FakePretrainedService:
    model_name = "bpr"
    allow_cold_start_fallback = True
    model = object()


def _write_bundle_files(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "model_info.json").write_text("{}", encoding="utf-8")
    (folder / "weights.npz").write_bytes(b"weights")


def test_real_factory_wraps_pretrained_service(monkeypatch, tmp_path):
    model_dir = tmp_path / "bpr" / "cpu"
    _write_bundle_files(model_dir)
    loaded = {}

    monkeypatch.setattr(integration, "model_dir_for", lambda model_kind: model_dir)

    def fake_load(folder, *, allow_cold_start_fallback):
        loaded["folder"] = Path(folder)
        loaded["fallback"] = allow_cold_start_fallback
        return FakePretrainedService()

    monkeypatch.setattr(integration.PretrainedServiceFacade, "load", fake_load)

    service = integration.create_real_service("bpr")

    assert loaded == {"folder": model_dir, "fallback": True}
    assert service.mode == "bpr"
    assert service.model_name == "bpr"
    assert service.is_ready is True
    assert service.supports_catalog_filters is False
    assert service.supports_model_comparison is True
    assert service.available_models == ("BPR", "TextBPR", "LightGCN")


@pytest.mark.parametrize("timeout", ["off", "20"])
def test_price_and_genre_filters_drive_single_and_multi_model_top_k(monkeypatch, tmp_path, timeout):
    from tests.evaluation.helpers import make_legacy_fixture

    bundles = make_legacy_fixture(tmp_path, include_lightgcn=True)["bundles"]
    folders = {"bpr": bundles["bpr"], "text-bpr": bundles["text_bpr"], "lightgcn": bundles["lightgcn"]}
    for folder in folders.values():
        metadata_path = folder / "model_info.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["catalog"]["g3"]["genres"] = ["Action"]
        metadata["catalog"]["g4"]["categories"] = ["RPG"]
        metadata["catalog"]["g5"]["genres"] = ["RPG"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(integration, "model_dir_for", folders.__getitem__)
    monkeypatch.setenv("RECSYS_COMPARISON_TIMEOUT_SECONDS", timeout)
    catalog_dir = tmp_path / "catalog"
    catalog_dir.mkdir()
    (catalog_dir / "game_prices.json").write_text(
        '{"g3": 49, "g4": null, "g5": 0, "unmapped": 1}', encoding="utf-8",
    )

    bpr = integration.create_real_service("bpr")
    text_bpr = integration.create_real_service("text-bpr")
    lightgcn = integration.create_real_service("lightgcn")
    assert lightgcn.model_name == "lightgcn"
    user = "fixture-user-0"
    for service in (bpr, text_bpr, lightgcn):
        assert service.supports_catalog_filters
        assert service.supports_price_filter
        assert service.price_currency == "USD"
        assert service.get_game_details("g3").price == 49
        assert service.get_game_details("g4").price is None
        assert service.get_game_details("g4").genres == ()
        assert service.get_available_genres() == ("Action", "RPG")
        unfiltered = service.recommend_games(user, top_k=1)
        assert [(row.game_id, row.price) for row in unfiltered] == [("g3", 49)]
        filtered = service.recommend_games(user, top_k=1, genre_filter="rpg", max_price=0)
        assert [(row.game_id, row.price) for row in filtered] == [("g5", 0)]

    compared = bpr.compare_recommendations(
        user, ["BPR", "TextBPR", "LightGCN"], top_k=1, genre_filter="rpg", max_price=0,
    )
    for entry in compared.results.values():
        assert entry.status == "success", entry.error_message
        assert [(row.game_id, row.price) for row in entry.recommendations] == [("g5", 0)]
    assert compared.results["LightGCN"].actual_model_name == "lightgcn"


def test_real_factory_isolates_sessions_and_reuses_inference_arrays(monkeypatch, tmp_path):
    from src.service.pretrained import PretrainedServiceFacade
    from tests.service.test_pretrained import StubRealPretrainedRecommender

    folder = tmp_path / "bundle"
    _write_bundle_files(folder)
    monkeypatch.setattr(integration, "model_dir_for", lambda kind: folder)
    loads = []

    def load(path, *, allow_cold_start_fallback):
        loads.append(path)
        return PretrainedServiceFacade(
            StubRealPretrainedRecommender(), allow_cold_start_fallback=allow_cold_start_fallback
        )

    monkeypatch.setattr(PretrainedServiceFacade, "load", load)
    first = integration.create_real_service("bpr")
    second = integration.create_real_service("bpr")
    assert first._service is not second._service
    assert first.model._model is second.model._model
    assert len(loads) == 1
    first.allow_cold_start_fallback = False
    assert second.allow_cold_start_fallback
    assert integration._load_pretrained_recommender("bpr").allow_cold_start_fallback
    first.record_user_interaction("u0", "g2")
    assert first.recommend_games("u0", top_k=1)[0].game_id == "g3"
    assert second.recommend_games("u0", top_k=1)[0].game_id == "g2"


def test_real_modes_and_comparison_share_loaded_model(monkeypatch, tmp_path):
    paths = {kind: tmp_path / kind / "cpu" for kind in integration.PRETRAINED_MODELS}
    for folder in paths.values():
        _write_bundle_files(folder)
    monkeypatch.setattr(integration, "model_dir_for", paths.__getitem__)
    loaded = []

    class Facade:
        model_name = "stub"
        allow_cold_start_fallback = True

        def __init__(self):
            self.model = object()

    def load(folder, *, allow_cold_start_fallback):
        loaded.append(folder)
        return Facade()

    monkeypatch.setattr(integration.PretrainedServiceFacade, "load", load)
    bpr = integration.create_real_service("bpr")
    text = integration.create_real_service("text-bpr")
    assert integration._load_pretrained_recommender("bpr") is bpr._service.model
    assert integration._load_pretrained_recommender("text-bpr") is text._service.model
    assert len(loaded) == 2


def test_comparison_validation_is_shared_across_modes(monkeypatch, tmp_path):
    folders = {kind: tmp_path / kind / "cpu" for kind in integration.PRETRAINED_MODELS}
    for folder in folders.values():
        _write_bundle_files(folder)
    monkeypatch.setattr(integration, "model_dir_for", folders.__getitem__)

    class Model:
        model_name = "bpr"
        provenance = {"data_fingerprint": "same"}
        _users = {"u0": 0}
        _items = ("g0", "g1")
        _seen = np.asarray([[0, 0]], dtype=np.int64)

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    class Facade:
        model_name = "bpr"
        allow_cold_start_fallback = True

        def __init__(self):
            self.model = Model()

    monkeypatch.setattr(
        integration.PretrainedServiceFacade, "load",
        lambda folder, *, allow_cold_start_fallback: Facade(),
    )
    first = integration.create_real_service("bpr")
    second = integration.create_real_service("text-bpr")
    first.compare_recommendations("u0", ["BPR"])
    second.compare_recommendations("u0", ["TextBPR"])
    assert first._comparison_service is second._comparison_service


def test_legacy_adapter_exposes_read_only_metadata_without_copying_history():
    class Legacy:
        model_name = "bpr"
        provenance = {"data_fingerprint": "same"}
        _users = {"u0": 0}
        _items = ("g0", "g1")

        def __init__(self):
            self._seen = np.asarray([[0, 0]], dtype=np.int64)

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    legacy = Legacy()
    adapter = integration.LegacyPretrainedComparisonAdapter(legacy)
    metadata = adapter.comparison_metadata
    assert np.shares_memory(metadata.seen, legacy._seen)
    assert not metadata.seen.flags.writeable
    with pytest.raises(TypeError):
        metadata.users["u0"] = 1
    with pytest.raises(ValueError):
        metadata.seen[0, 0] = 1


def test_changed_bundle_is_rejected_without_loading_a_second_copy(monkeypatch, tmp_path):
    folder = tmp_path / "bpr" / "cpu"
    _write_bundle_files(folder)
    loaded = []

    def load(path, *, allow_cold_start_fallback):
        loaded.append(path)
        return FakePretrainedService()

    monkeypatch.setattr(integration.PretrainedServiceFacade, "load", load)
    original = integration._load_shared_facade(folder)
    assert integration._load_shared_facade(folder) is original
    (folder / "weights.npz").write_bytes(b"changed weights")
    with pytest.raises(ConfigurationError, match="Restart the app"):
        integration._load_shared_facade(folder)
    assert len(loaded) == 1


def test_cached_ui_service_detects_newly_installed_bundle(monkeypatch, tmp_path):
    folders = {kind: tmp_path / kind / "cpu" for kind in integration.PRETRAINED_MODELS}
    monkeypatch.setattr(integration, "model_dir_for", folders.__getitem__)
    monkeypatch.setattr(integration, "_startup_inventory", None)
    get_service("demo")
    _write_bundle_files(folders["bpr"])
    with pytest.raises(ConfigurationError, match="Restart the app"):
        get_service("demo")


def test_real_factory_keeps_ui_and_reports_missing_bundle_per_model(monkeypatch, tmp_path):
    model_dir = tmp_path / "missing" / "cpu"
    monkeypatch.setattr(integration, "model_dir_for", lambda model_kind: model_dir)

    service = integration.create_real_service("bpr")

    assert service.supports_model_comparison
    assert service.is_ready is False
    assert service.model_name == "BPR (unavailable)"
    result = service.compare_recommendations("u0", ["BPR", "TextBPR"])
    assert result.results["BPR"].status == "error"
    assert result.results["BPR"].error_code == "FileNotFoundError"
    assert result.results["TextBPR"].status == "error"
    assert result.results["TextBPR"].error_code == "FileNotFoundError"


def test_missing_primary_bundle_does_not_block_other_model_comparison(monkeypatch, tmp_path):
    bpr_dir = tmp_path / "bpr" / "cpu"
    text_dir = tmp_path / "text_bpr" / "cpu"
    _write_bundle_files(text_dir)
    monkeypatch.setattr(
        integration,
        "model_dir_for",
        lambda model_kind: bpr_dir if model_kind == "bpr" else text_dir,
    )

    class LoadedModel:
        model_name = "text_bpr"
        provenance = {"data_fingerprint": "fp"}
        _users = {"u0": 0}
        _items = ("g0", "g1")
        _seen = np.asarray([[0, 0]], dtype=np.int64)
        allow_cold_start_fallback = True

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    loaded_model = LoadedModel()
    def load(model_kind):
        if model_kind == "bpr":
            raise FileNotFoundError("BPR bundle is missing")
        return loaded_model

    monkeypatch.setattr(integration, "_load_pretrained_recommender", load)

    service = integration.create_real_service("bpr")
    result = service.compare_recommendations("u0", ["BPR", "TextBPR"])

    assert result.results["BPR"].status == "error"
    assert result.results["TextBPR"].status == "success"
    assert result.results["TextBPR"].recommendations == ()


def test_pretrained_comparison_keeps_available_model_when_other_bundle_fails(monkeypatch):
    class LoadedModel:
        model_name = "bpr"
        provenance = {"data_fingerprint": "fp"}
        _users = {"u0": 0}
        _items = ("g0", "g1")
        _seen = np.asarray([[0, 0]], dtype=np.int64)
        allow_cold_start_fallback = True

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    def load(model_kind):
        if model_kind == "text-bpr":
            raise FileNotFoundError("TextBPR bundle missing")
        return LoadedModel()

    monkeypatch.setattr(integration, "_load_pretrained_recommender", load)
    service = integration._load_pretrained_comparison_service()
    result = service.compare_recommendations("u0", ["BPR", "TextBPR"])

    assert result.results["BPR"].status == "success"
    assert result.results["TextBPR"].status == "error"
    assert result.results["TextBPR"].error_code == "FileNotFoundError"
