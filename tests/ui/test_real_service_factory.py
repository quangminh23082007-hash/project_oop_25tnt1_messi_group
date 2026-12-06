from pathlib import Path

import numpy as np

import src.integration as integration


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
    assert service.available_models == ("BPR", "TextBPR")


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
    monkeypatch.setattr(integration, "_load_pretrained_recommender", lambda model_kind: loaded_model)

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
