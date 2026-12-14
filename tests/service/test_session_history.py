import numpy as np
import pytest

from src.contracts.exceptions import InvalidParameterError, UnknownItemError, UnknownUserError
from src.service.history import SQLiteInteractionStore
from src.service.pretrained import PretrainedServiceFacade
from tests.service.test_pretrained import StubRealPretrainedRecommender


def template():
    return PretrainedServiceFacade(StubRealPretrainedRecommender(), allow_cold_start_fallback=True)


def test_sessions_isolate_history_and_fallback_without_copying_weights():
    base = template()
    first, second = base.new_session(), base.new_session()
    assert first.model is not second.model
    assert first.model._model is second.model._model
    assert np.shares_memory(first.model._seen, second.model._seen)
    first.record_user_interaction("u0", "g2")
    assert "g2" in {g.item_id for g in first.get_user_played_games("u0")}
    assert "g2" not in {g.item_id for g in second.get_user_played_games("u0")}
    assert first.recommend_games("u0", top_k=1)[0].game_id == "g3"
    assert second.recommend_games("u0", top_k=1)[0].game_id == "g2"
    first.allow_cold_start_fallback = False
    with pytest.raises(UnknownUserError):
        first.recommend_games("new")
    assert second.recommend_games("new")[0].is_fallback
    assert base.allow_cold_start_fallback


def test_durable_history_reloads_and_is_scoped(tmp_path):
    path = tmp_path / "history.sqlite3"
    store = SQLiteInteractionStore(path, namespace="dataset-v1")
    first = template().new_session(history_store=store, account_id="account-a")
    first.record_user_interaction("u0", "g2", rating=0)
    reloaded = template().new_session(
        history_store=SQLiteInteractionStore(path, namespace="dataset-v1"), account_id="account-a"
    )
    assert reloaded.recommend_games("u0", top_k=1)[0].game_id == "g3"
    assert "g2" in {g.item_id for g in reloaded.get_user_played_games("u0")}
    other = template().new_session(history_store=store, account_id="account-b")
    assert other.recommend_games("u0", top_k=1)[0].game_id == "g2"
    assert not store.read("account-a", "u1")
    assert not SQLiteInteractionStore(path, namespace="dataset-v2").read("account-a", "u0")
    first.record_user_interaction("u0", "g3")
    assert reloaded.recommend_games("u0") == []


def test_invalid_interactions_are_not_persisted(tmp_path):
    store = SQLiteInteractionStore(tmp_path / "history.db", namespace="dataset")
    session = template().new_session(history_store=store, account_id="a")
    with pytest.raises(UnknownItemError):
        session.record_user_interaction("u0", "missing")
    with pytest.raises(InvalidParameterError):
        session.record_user_interaction("u0", "g2", rating=2)
    assert not store.read("a", "u0")
    with pytest.raises(InvalidParameterError):
        template().new_session(history_store=store)


def test_runtime_positive_does_not_create_a_trained_profile():
    from tests.service.helpers import StubDataset, StubModel, StubPopularityRecommender

    data = StubDataset()
    model = StubModel().fit(data)
    fallback = StubPopularityRecommender().fit(data)
    base = PretrainedServiceFacade(
        model, user_mapper=data.user_mapper, item_mapper=data.item_mapper,
        catalog=data._games, user_seen_items={0: {0, 1}, 1: {2}, 2: {3}},
        user_positive_items={0: {0}, 1: {2}, 2: set()},
        mapping_fingerprint=data.mapping_fingerprint, train_fingerprint=data.fingerprint,
        fallback_model=fallback, allow_cold_start_fallback=True,
    )
    first, second = base.new_session(), base.new_session()
    first.record_user_interaction("u2", "g0", rating=1)
    results = first.recommend_games("u2")
    assert results and all(r.is_fallback and r.game_id != "g0" for r in results)
    assert "g0" not in {g.item_id for g in second.get_user_played_games("u2")}
    assert not base._user_positive_items[2]
