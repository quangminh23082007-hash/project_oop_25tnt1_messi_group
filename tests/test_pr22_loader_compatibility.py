"""Regression checks for the Model PR #22 and Service/UI loader boundary."""
import json
import shutil

import numpy as np
import pytest

from src.contracts.dto import GameItem
from src.contracts.exceptions import ConfigurationError, DataValidationError, UnknownUserError
from src.models._array.data import file_sha256
from src.models._array.service import load_bundle
from src.models.pretrained import PretrainedRecommender


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / 'cpu'
    folder.mkdir()
    np.savez_compressed(
        folder / 'weights.npz',
        P=np.array([[1., 0.], [0., 1.]]),
        R=np.array([[3., 0.], [2., 0.], [1., 1.]]),
        popularity=np.array([1., 4., 2.]),
        train_seen=np.array([[0, 0], [1, 2]], dtype=np.int64),
        personalized_users=np.array([True, False]),
    )
    metadata = dict(
        format_version=3, representation='compact', model_type='LightGCNRecommender',
        config={'factors': 2}, user_ids=['known', 'mapped-without-profile'],
        item_ids=['g0', 'g1', 'g2'], data_fingerprint='pr22-fixture',
        data_config={'coverage_policy': 'all_users'}, best_epoch=1, history=[],
        price_metadata={'currency': 'USD'},
        catalog={
            'g0': {'title': 'Played', 'price': 9.},
            'g1': {'title': 'Free game', 'genres': [' Action ', 'Action'],
                   'categories': ['Not a genre'], 'price': 0., 'developer': ' Studio '},
            'g2': {'title': 'Unknown price', 'categories': ['RPG'], 'price': None},
        },
        weights_sha256=file_sha256(folder / 'weights.npz'),
    )
    (folder / 'model_info.json').write_text(json.dumps(metadata), encoding='utf-8')
    return folder, metadata


def rewrite(bundle, **changes):
    folder, metadata = bundle
    metadata.update(changes)
    (folder / 'model_info.json').write_text(json.dumps(metadata), encoding='utf-8')
    return folder


def test_none_external_prices_preserves_embedded_metadata_and_free_filter(bundle):
    model = PretrainedRecommender.load(bundle[0], game_prices=None)
    game = model.get_game_details('g1')
    assert (game.genres, game.price, game.developer) == (('Action',), 0., 'Studio')
    assert model.get_game_details('g2').genres == ()
    assert model.get_game_details('g2').price is None
    assert model.game_prices['g1'] == 0.
    assert [row.game_id for row in model.recommend_games('known', max_price=0)] == ['g1']
    with pytest.raises(TypeError):
        model.game_prices['g1'] = 1.


def test_external_prices_override_embedded_values_without_losing_unknowns(bundle):
    model = PretrainedRecommender.load(bundle[0], game_prices={'g1': None, 'g2': 0.})
    assert model.get_game_details('g1').price is None
    assert model.get_game_details('g2').price == 0.
    assert [row.game_id for row in model.recommend_games('known', max_price=0)] == ['g2']


def test_shared_factory_price_lookup_preserves_explicit_unknown_and_free(bundle, monkeypatch):
    import src.integration as integration
    folder = bundle[0].parent / 'models/lightgcn/cpu'
    shutil.copytree(bundle[0], folder)
    catalog = bundle[0].parent / 'catalog'
    catalog.mkdir()
    (catalog / 'game_prices.json').write_text('{"g1": null, "g2": 0}', encoding='utf-8')
    model = integration.load_recommendation_model('lightgcn', model_dir=folder)
    assert model.get_game_details('g1').price is None
    assert model.get_game_details('g2').price == 0
    assert [row.game_id for row in model.recommend_games('known', max_price=0)] == ['g2']
    monkeypatch.setattr(integration, 'model_dir_for', lambda mode: folder)
    service = integration.create_real_service('lightgcn')
    assert service.is_ready and service.supports_price_filter
    assert [row.game_id for row in service.recommend_games('known', max_price=0)] == ['g2']


def test_external_legacy_prices_work_with_unconfirmed_embedded_currency(bundle):
    folder = rewrite(bundle, price_metadata={'currency': None})
    unconfirmed = PretrainedRecommender.load(folder)
    with pytest.raises(ConfigurationError, match='currency'):
        unconfirmed.recommend_games('known', max_price=0)
    model = PretrainedRecommender.load(folder, game_prices={'g2': 0.})
    assert 'g2' in [row.game_id for row in model.recommend_games('known', max_price=0)]


def test_external_price_overrides_shared_catalog_lookup(bundle):
    model = PretrainedRecommender.load(
        bundle[0], catalog_lookup=lambda gid: GameItem(gid, gid, ('RPG',), 10.),
        game_prices={'g1': 0.},
    )
    assert model.get_game_details('g1').price == 0.
    assert model.get_game_details('g2').price == 10.


@pytest.mark.parametrize('prices', [[], {'': 1}, {'g1': True}, {'g1': -1}, {'g1': float('nan')}])
def test_malformed_external_prices_fail_during_loading(bundle, prices):
    with pytest.raises(DataValidationError, match='game_prices'):
        PretrainedRecommender.load(bundle[0], game_prices=prices)


@pytest.mark.parametrize('user', ['new-account', 'mapped-without-profile'])
def test_missing_personalized_profiles_keep_fallback_and_history_rules(bundle, user):
    model = PretrainedRecommender.load(bundle[0], game_prices=None)
    rows = model.recommend_games(user, extra_seen=['g1'])
    assert rows and all(row.model_name == 'Popularity' and row.is_fallback for row in rows)
    assert all(row.game_id != 'g1' for row in rows)
    if user == 'mapped-without-profile':
        assert all(row.game_id != 'g2' for row in rows)
    strict = PretrainedRecommender.load(bundle[0], allow_cold_start_fallback=False)
    with pytest.raises(UnknownUserError):
        strict.recommend_games(user)


@pytest.mark.parametrize('ids', [[1, 'known'], ['', 'known'], ['known', 'known'], 'known'])
def test_invalid_original_id_mapping_is_rejected(bundle, ids):
    folder = rewrite(bundle, user_ids=ids)
    with pytest.raises(DataValidationError, match='ID|user_ids'):
        PretrainedRecommender.load(folder)


def test_bad_lightgcn_shape_is_rejected_even_with_matching_checksum(bundle):
    folder, _ = bundle
    with np.load(folder / 'weights.npz', allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    arrays['R'] = arrays['R'][:2]
    np.savez_compressed(folder / 'weights.npz', **arrays)
    rewrite(bundle, weights_sha256=file_sha256(folder / 'weights.npz'))
    with pytest.raises(DataValidationError, match='mapping'):
        PretrainedRecommender.load(folder)


def test_lightgcn_integrity_and_coverage_mask_are_both_required(bundle):
    folder, _ = bundle
    with np.load(folder / 'weights.npz', allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files if name != 'personalized_users'}
    np.savez_compressed(folder / 'weights.npz', **arrays)
    with pytest.raises(ValueError, match='changed|incomplete'):
        load_bundle(folder)
    rewrite(bundle, weights_sha256=file_sha256(folder / 'weights.npz'))
    with pytest.raises(DataValidationError, match='personalized_users'):
        PretrainedRecommender.load(folder)
