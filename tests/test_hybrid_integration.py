"""Portable terminal and existing service integration for Hybrid deployment."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import src.integration as integration
from src.contracts.exceptions import ConfigurationError, DataValidationError
from src.models._array.data import file_sha256
from src.models.hybrid import load_selected_weight, save_content_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def installed(tmp_path):
    base = tmp_path / "artifacts/full_retrain_v1/models/bpr/cpu"
    content = tmp_path / "artifacts/full_retrain_v1/models/content"
    selection = tmp_path / "artifacts/full_retrain_v1/models/hybrids/bpr.json"
    base.mkdir(parents=True)
    selection.parent.mkdir(parents=True)
    np.savez_compressed(
        base / "weights.npz", P=np.array([[1., 0.]]),
        R=np.array([[9., 0.], [8., 0.], [7., 0.], [6., 0.]]),
        popularity=np.array([4., 3., 2., 1.]),
        train_seen=np.array([[0, 0]], dtype=np.int64))
    ids = ["g0", "g1", "g2", "g3"]
    info = dict(
        format_version=3, representation="compact", model_type="BPRMatrixFactorization",
        config={"factors": 2}, user_ids=["known"], item_ids=ids,
        catalog={i: {"title": i} for i in ids}, data_fingerprint="fixture-data",
        best_epoch=1, history=[], weights_sha256=file_sha256(base / "weights.npz"))
    (base / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    save_content_bundle(
        content, features=np.array([[1., 0.], [0., 1.], [1., 0.], [0., 0.]]),
        item_ids=ids, data_fingerprint="fixture-data",
        positive_pairs=np.array([[0, 0]], dtype=np.int64), n_users=1)
    report = dict(
        format_version=1, data_fingerprint="fixture-data",
        content_sha256=file_sha256(content / "content.npz"),
        base_weights_sha256=file_sha256(base / "weights.npz"),
        selected_content_weight=1., k=10, selection_split="validation",
        primary_metric="ndcg@10", evaluated_users=1,
        trials=[
            {"content_weight": 0., "ndcg@10": .2, "recall@10": .2},
            {"content_weight": 1., "ndcg@10": .8, "recall@10": .8},
        ])
    selection.write_text(json.dumps(report), encoding="utf-8")
    return tmp_path, base, content, selection, report


def cli(installed, *extra):
    _, base, content, selection, _ = installed
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/recommend.py"), "--model", "hybrid",
         "--model-dir", str(base), "--content-dir", str(content),
         "--selection", str(selection), "--user", "known", "--k", "2", *extra],
        capture_output=True, text=True)


def test_selection_weight_is_bound_to_exact_assets(installed):
    _, base, content, selection, report = installed
    assert load_selected_weight(selection, base, content) == 1.
    for update in (
        {"format_version": 2}, {"data_fingerprint": "other-data"},
        {"content_sha256": "wrong"}, {"base_weights_sha256": "wrong"},
        {"selected_content_weight": True}, {"selected_content_weight": -1},
    ):
        selection.write_text(json.dumps(dict(report, **update)), encoding="utf-8")
        with pytest.raises(DataValidationError):
            load_selected_weight(selection, base, content)


def test_selection_rejects_test_origin_and_malformed_validation_evidence(installed):
    _, base, content, selection, report = installed
    for update in (
        {"selection_split": "test"}, {"selection_split": None},
        {"k": True}, {"k": 0}, {"evaluated_users": 0}, {"evaluated_users": 1.5},
        {"primary_metric": "recall@10"}, {"primary_metric": "ndcg@5"},
        {"trials": []}, {"trials": None}, {"trials": ["invalid"]},
        {"trials": [{"content_weight": 0., "ndcg@10": .2, "recall@10": .2}]},
        {"trials": [{"content_weight": 1., "ndcg@10": float("nan"), "recall@10": .2}]},
        {"trials": [{"content_weight": 1., "ndcg@10": .2, "recall@10": True}]},
        {"trials": [{"content_weight": 1., "ndcg@10": .2}]},
        {"trials": report["trials"] + [report["trials"][0]]},
    ):
        selection.write_text(json.dumps(dict(report, **update)), encoding="utf-8")
        with pytest.raises(DataValidationError):
            load_selected_weight(selection, base, content)


def test_missing_selection_explains_next_action(installed):
    _, base, content, selection, _ = installed
    selection.unlink()
    with pytest.raises(ConfigurationError, match="tune_hybrid.py"):
        load_selected_weight(selection, base, content)


def test_cli_uses_selected_weight_and_preserves_bpr_option(installed):
    result = cli(installed)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert rows[0]["game_id"] == "g2"
    assert rows[0]["model_name"] == "Hybrid"
    assert not rows[0]["is_fallback"]
    _, base, _, _, _ = installed
    baseline = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/recommend.py"),
         "--model", "bpr", "--model-dir", str(base), "--user", "known", "--k", "1"],
        capture_output=True, text=True)
    assert baseline.returncode == 0, baseline.stderr
    assert json.loads(baseline.stdout)[0]["game_id"] == "g1"


def test_cli_requires_selection_unless_weight_is_explicit(installed):
    installed[3].unlink()
    missing = cli(installed)
    assert missing.returncode != 0
    assert "tune_hybrid.py" in missing.stderr
    explicit = cli(installed, "--content-weight", "0")
    assert explicit.returncode == 0, explicit.stderr
    assert json.loads(explicit.stdout)[0]["game_id"] == "g1"


def test_cli_favourites_can_personalize_new_user_in_strict_mode(installed):
    result = cli(installed, "--user", "app:new", "--favorite-games", "g0", "--no-fallback")
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert rows[0]["game_id"] == "g2"
    assert rows[0]["model_name"] == "Content"
    strict = cli(installed, "--user", "app:new", "--no-fallback")
    assert strict.returncode != 0
    assert "UnknownUserError" in strict.stderr


def test_factory_builds_existing_ui_facade_with_hybrid(installed, monkeypatch):
    local_root, _, _, _, _ = installed
    monkeypatch.setattr(integration, "PROJECT_ROOT", local_root)
    service = integration.create_real_service("hybrid")
    assert service.mode == "hybrid"
    assert service.model_name == "Hybrid"
    assert service.is_ready
    assert not service.supports_catalog_filters
    assert service.recommend_games("known", top_k=1)[0].game_id == "g2"
    unknown = service.recommend_games("app:new", top_k=1)[0]
    assert unknown.model_name == "Popularity"
    assert unknown.is_fallback


def test_factory_reports_missing_sidecar_or_selection(installed, monkeypatch):
    local_root, _, _, selection, _ = installed
    monkeypatch.setattr(integration, "PROJECT_ROOT", local_root)
    selection.unlink()
    service = integration.create_real_service("hybrid")
    assert not service.is_ready and service.supports_model_comparison
    with pytest.raises(ConfigurationError, match="tune_hybrid.py"):
        service.recommend_games("known", top_k=1)
