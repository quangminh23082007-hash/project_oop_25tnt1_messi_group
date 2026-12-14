"""Comparison respects the trained-profile mask without weakening result checks."""
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.contracts.dto import RecommendationResult
from src.contracts.exceptions import DataValidationError, UnknownUserError
from src.integration import LegacyPretrainedComparisonAdapter
from src.models.pretrained import PretrainedRecommender
from src.service.pretrained_comparison import PretrainedComparisonMetadata, VerifiedBundle


@pytest.fixture
def coverage_bundle(tmp_path):
    folder = tmp_path / "bpr" / "cpu"
    folder.mkdir(parents=True)
    np.savez_compressed(
        folder / "weights.npz", P=np.array([[1.], [9.]]),
        R=np.array([[4.], [3.], [2.]]), popularity=np.array([3., 2., 1.]),
        train_seen=np.array([[0, 0], [1, 1]], dtype=np.int64),
        personalized_users=np.array([True, False]),
    )
    info = dict(
        format_version=3, representation="compact", model_type="BPRMatrixFactorization",
        config={"factors": 1}, user_ids=["trained", "mapped-cold"],
        item_ids=["g0", "g1", "g2"], catalog={f"g{i}": {"title": f"Game {i}"} for i in range(3)},
        data_fingerprint="coverage-fixture", data_config={"coverage_policy": "all_users"},
        best_epoch=1, history=[],
        weights_sha256=hashlib.sha256((folder / "weights.npz").read_bytes()).hexdigest(),
    )
    (folder / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return folder


@pytest.mark.parametrize("hard_timeout", [None, 20.0])
def test_mapped_cold_user_gets_checked_popularity_with_history_and_extra_seen(coverage_bundle, hard_timeout):
    model = PretrainedRecommender.load(coverage_bundle)
    adapter = LegacyPretrainedComparisonAdapter(
        model, coverage_bundle, allow_cold_start_fallback=True,
    )
    provider = VerifiedBundle(adapter, allow_fallback=True, timeout=hard_timeout)
    rows = provider.recommend_games("mapped-cold", top_k=3, extra_seen=["g0"])
    assert [(r.game_id, r.model_name, r.is_fallback) for r in rows] == [("g2", "Popularity", True)]
    trained = provider.recommend_games("trained", top_k=1)
    assert trained[0].model_name == "bpr" and not trained[0].is_fallback


@pytest.mark.parametrize("user", ["mapped-cold", "absent"])
def test_strict_comparison_rejects_missing_profiles_before_inference(coverage_bundle, user):
    adapter = LegacyPretrainedComparisonAdapter(PretrainedRecommender.load(coverage_bundle))
    provider = VerifiedBundle(adapter, allow_fallback=False)
    with pytest.raises(UnknownUserError, match="No trained profile"):
        provider.recommend_games(user)


def public_provider(mask, *, fallback):
    row = RecommendationResult(
        rank=1, game_id="g1", title="Game 1", genres=(), predicted_score=.5,
        model_name="Popularity" if fallback else "bpr", is_fallback=fallback,
    )
    return SimpleNamespace(
        model_name="bpr", comparison_metadata=PretrainedComparisonMetadata(
            {"data_fingerprint": "fixture"}, {"u0": 0}, ("g0", "g1"),
            np.array([[0, 0]], dtype=np.int64), personalized_users=mask,
        ), recommend_games=lambda *_args, **_kwargs: [row],
    )


@pytest.mark.parametrize("has_profile,fallback", [(True, True), (False, False)])
def test_provider_cannot_mislabel_personalized_or_popularity_results(has_profile, fallback):
    model = public_provider(np.array([has_profile]), fallback=fallback)
    provider = VerifiedBundle(model, allow_fallback=True)
    with pytest.raises(DataValidationError):
        provider.recommend_games("u0")


@pytest.mark.parametrize("mask", [np.array([0]), np.array([], dtype=bool), np.array([[False]]), [False]])
def test_invalid_profile_mask_is_rejected(mask):
    with pytest.raises(DataValidationError, match="personalized-user mask"):
        VerifiedBundle(public_provider(mask, fallback=True), allow_fallback=True)


@pytest.mark.parametrize("original", [None, np.array([False])])
def test_profile_policy_change_after_registration_is_rejected(original):
    model = public_provider(original, fallback=True)
    provider = VerifiedBundle(model, allow_fallback=True)
    model.comparison_metadata = replace(model.comparison_metadata, personalized_users=np.array([True]))
    with pytest.raises(DataValidationError, match="changed after registration"):
        provider.recommend_games("u0")
