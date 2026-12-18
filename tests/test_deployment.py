"""Real NumPy serving from a complete validation-selected CPU deployment."""
import copy
import json

import numpy as np
import pytest

from src.contracts.exceptions import ConfigurationError, DataValidationError, UnknownUserError
from src.models._array.data import file_sha256
from src.models.deployment import load_best_model
from src.models.hybrid import HybridRecommender, save_content_bundle
from src.models.pretrained import PretrainedRecommender


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def deployment(tmp_path):
    root = tmp_path / "models"
    base = root / "bpr/cpu"
    base.mkdir(parents=True)
    np.savez_compressed(
        base / "weights.npz", P=np.array([[1., 0.]]),
        R=np.array([[9., 0.], [8., 0.], [7., 0.], [6., 0.]]),
        popularity=np.array([4., 3., 2., 1.]),
        train_seen=np.array([[0, 0]], dtype=np.int64))
    ids = ["g0", "g1", "g2", "g3"]
    model_info = dict(
        format_version=3, representation="compact", model_type="BPRMatrixFactorization",
        config={"factors": 2}, user_ids=["known"], item_ids=ids,
        catalog={gid: {"title": gid, "genres": ["Action"]} for gid in ids},
        data_fingerprint="fixture-data", best_epoch=1, history=[],
        weights_sha256=file_sha256(base / "weights.npz"))
    write_json(base / "model_info.json", model_info)
    content = root / "content"
    save_content_bundle(
        content, features=np.array([[1., 0.], [0., 1.], [1., 0.], [0., 0.]]),
        item_ids=ids, data_fingerprint="fixture-data",
        positive_pairs=np.array([[0, 0]], dtype=np.int64), n_users=1)
    selection = root / "hybrids/bpr.json"
    selection.parent.mkdir()
    report = dict(
        format_version=1, selection_split="validation", k=10,
        data_fingerprint="fixture-data", primary_metric="ndcg@10", evaluated_users=1,
        selected_content_weight=1., content_sha256=file_sha256(content / "content.npz"),
        base_weights_sha256=model_info["weights_sha256"],
        trials=[{"content_weight": 0., "ndcg@10": .2, "recall@10": .2},
                {"content_weight": 1., "ndcg@10": .8, "recall@10": .8}])
    write_json(selection, report)
    manifest = dict(
        format_version=1, kind="full-retrain-selection", selection_split="validation",
        k=10, primary_metric="ndcg@10", data_fingerprint="fixture-data",
        selected=dict(name="bpr", kind="base", base="bpr", model_dir="bpr/cpu",
                      weights_sha256=model_info["weights_sha256"],
                      validation={"ndcg@10": .2, "recall@10": .2}))
    write_json(root / "best_model.json", manifest)
    return root, manifest, report


def use_hybrid(root, manifest):
    manifest = copy.deepcopy(manifest)
    manifest["selected"].update(
        name="hybrid/bpr", kind="hybrid", content_dir="content", selection="hybrids/bpr.json",
        content_weight=1., validation={"ndcg@10": .8, "recall@10": .8})
    write_json(root / "best_model.json", manifest)
    return manifest


def test_selected_base_loads_real_cpu_weights_and_automatic_fallback(deployment):
    root, _, _ = deployment
    model = load_best_model(root)
    assert isinstance(model, PretrainedRecommender)
    rows = model.recommend_games("known", top_k=2)
    assert [row.game_id for row in rows] == ["g1", "g2"]
    assert all(row.model_name == "bpr" and not row.is_fallback for row in rows)
    assert rows[0].genres == ("Action",)
    fallback = model.recommend_games("new-account", top_k=1)
    assert fallback[0].model_name == "Popularity" and fallback[0].is_fallback
    with pytest.raises(UnknownUserError):
        load_best_model(root, allow_cold_start_fallback=False).recommend_games("new-account")


def test_selected_hybrid_loads_bound_selection_and_content(deployment):
    root, manifest, _ = deployment
    use_hybrid(root, manifest)
    model = load_best_model(root)
    assert isinstance(model, HybridRecommender)
    assert model.recommend_games("known", top_k=1)[0].game_id == "g2"
    assert model.recommend_games("new", favorite_game_ids=["g0"], top_k=1)[0].game_id == "g2"
    with pytest.raises(UnknownUserError):
        load_best_model(root, allow_cold_start_fallback=False).recommend_games("new")


@pytest.mark.parametrize("update", [
    {"format_version": True}, {"format_version": 2}, {"kind": "other"},
    {"k": True}, {"k": 0}, {"k": 1.5}, {"selection_split": "test"},
    {"primary_metric": "recall@10"}, {"data_fingerprint": None},
    {"data_fingerprint": " "}, {"data_fingerprint": "different-data"},
    {"selected": None}, {"selected": []}, {"selected": {}},
])
def test_invalid_manifest_is_rejected(deployment, update):
    root, manifest, _ = deployment
    manifest.update(update)
    write_json(root / "best_model.json", manifest)
    with pytest.raises(DataValidationError):
        load_best_model(root)


@pytest.mark.parametrize("update", [
    {"name": "hybrid/bpr"}, {"base": "unknown"}, {"kind": "unknown"},
    {"weights_sha256": "wrong"}, {"validation": []}, {"validation": None},
    {"validation": {"ndcg@10": True, "recall@10": .2}},
    {"validation": {"ndcg@10": float("nan"), "recall@10": .2}},
    {"validation": {"ndcg@10": .2, "recall@10": -1}},
    {"validation": {"ndcg@10": .2}},
])
def test_invalid_selected_entry_is_rejected(deployment, update):
    root, manifest, _ = deployment
    manifest["selected"].update(update)
    write_json(root / "best_model.json", manifest)
    with pytest.raises(DataValidationError):
        load_best_model(root)


@pytest.mark.parametrize("path", [
    "../outside", "bpr/../../outside", "/absolute", "C:/outside", "C:relative",
    "bpr\\cpu", "bpr/./cpu", "bpr//cpu", "", " ", None, ["bpr", "cpu"],
])
def test_paths_are_portable_relative_and_contained(deployment, path):
    root, manifest, _ = deployment
    manifest["selected"]["model_dir"] = path
    write_json(root / "best_model.json", manifest)
    with pytest.raises(DataValidationError):
        load_best_model(root)


@pytest.mark.parametrize("update", [[], None, {"model_type": "TextBPRMatrixFactorization"},
                                       {"model_type": "BPRMatrixFactorization", "data_fingerprint": "other"}])
def test_malformed_or_unrelated_model_metadata_is_rejected(deployment, update):
    root, _, _ = deployment
    write_json(root / "bpr/cpu/model_info.json", update)
    with pytest.raises(DataValidationError):
        load_best_model(root)


def test_matching_manifest_digest_does_not_bypass_bundle_integrity(deployment):
    root, manifest, _ = deployment
    weights = root / "bpr/cpu/weights.npz"
    with weights.open("ab") as stream:
        stream.write(b"changed")
    manifest["selected"]["weights_sha256"] = file_sha256(weights)
    write_json(root / "best_model.json", manifest)
    with pytest.raises(DataValidationError, match="Saved weights changed"):
        load_best_model(root)


@pytest.mark.parametrize("update", [
    {"content_weight": 0.}, {"content_weight": True}, {"content_weight": None},
    {"content_dir": "../outside"}, {"selection": "../outside.json"},
    {"validation": {"ndcg@10": .7, "recall@10": .8}},
])
def test_hybrid_manifest_must_match_its_validated_assets_and_trial(deployment, update):
    root, manifest, _ = deployment
    manifest = use_hybrid(root, manifest)
    manifest["selected"].update(update)
    write_json(root / "best_model.json", manifest)
    with pytest.raises(DataValidationError):
        load_best_model(root)


def test_hybrid_report_must_use_same_cutoff_and_validation_origin(deployment):
    root, manifest, report = deployment
    use_hybrid(root, manifest)
    report["selection_split"] = "test"
    write_json(root / "hybrids/bpr.json", report)
    with pytest.raises(DataValidationError, match="validation"):
        load_best_model(root)
    report.update(selection_split="validation", k=5, primary_metric="ndcg@5",
                  trials=[{"content_weight": 1., "ndcg@5": .8, "recall@5": .8}])
    write_json(root / "hybrids/bpr.json", report)
    with pytest.raises(DataValidationError, match="settings"):
        load_best_model(root)


def test_missing_and_invalid_manifest_report_actionable_domain_errors(deployment):
    root, _, _ = deployment
    path = root / "best_model.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(DataValidationError, match="best-model"):
        load_best_model(root)
    path.unlink()
    with pytest.raises(ConfigurationError, match="complete|Complete"):
        load_best_model(root)
