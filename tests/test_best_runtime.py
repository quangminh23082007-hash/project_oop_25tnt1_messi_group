"""The full-retrain selection works through the existing terminal and UI entry points."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

import src.integration as integration
from src.contracts.exceptions import ConfigurationError
from src.models._array.data import file_sha256
from src.ui import bootstrap
from tests.test_hybrid_integration import installed

ROOT = Path(__file__).resolve().parents[1]


def install_selection(installed, *, hybrid=False):
    local_root, base, content, selection, _ = installed
    models = local_root / 'artifacts/full_retrain_v1/models'
    selected = dict(name='hybrid/bpr' if hybrid else 'bpr',
                    kind='hybrid' if hybrid else 'base', base='bpr',
                    model_dir='bpr/cpu', weights_sha256=file_sha256(base / 'weights.npz'),
                    validation={'ndcg@10': .8, 'recall@10': .8})
    if hybrid:
        selected.update(content_dir='content', selection='hybrids/bpr.json',
                        content_weight=1.)
    manifest = dict(format_version=1, kind='full-retrain-selection',
                    selection_split='validation', primary_metric='ndcg@10', k=10,
                    data_fingerprint='fixture-data', selected=selected)
    (models / 'best_model.json').write_text(json.dumps(manifest), encoding='utf-8')
    return models


def cli(models, *extra):
    return subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/recommend.py'),
        '--model', 'best', '--model-dir', str(models), '--user', 'known', '--k', '1', *extra],
        capture_output=True, text=True)


def test_best_cli_loads_base_selection_and_automatic_fallback(installed):
    models = install_selection(installed)
    result = cli(models)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0]['game_id'] == 'g1'
    result = cli(models, '--user', 'app:new')
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)[0]
    assert row['model_name'] == 'Popularity' and row['is_fallback']
    strict = cli(models, '--user', 'app:new', '--no-fallback')
    assert strict.returncode != 0
    assert 'UnknownUserError' in strict.stderr


def test_best_cli_loads_hybrid_and_supports_explicit_favourites(installed):
    models = install_selection(installed, hybrid=True)
    result = cli(models)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0]['game_id'] == 'g2'
    result = cli(models, '--user', 'app:new', '--favorite-games', 'g0', '--no-fallback')
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)[0]
    assert row['game_id'] == 'g2' and row['model_name'] == 'Content'


@pytest.mark.parametrize('override', [('--content-weight', '0'),
    ('--selection', 'other.json'), ('--content-dir', 'other')])
def test_best_cli_does_not_override_frozen_selection(installed, override):
    result = cli(install_selection(installed, hybrid=True), *override)
    assert result.returncode == 2
    assert 'best uses its saved selection' in result.stderr


def test_best_cli_rejects_favourites_when_base_won(installed):
    result = cli(install_selection(installed), '--favorite-games', 'g0')
    assert result.returncode == 2
    assert 'this deployment selected a base model' in result.stderr


@pytest.mark.parametrize('hybrid', [False, True])
def test_best_ui_factory_uses_selection_and_existing_facade(installed, monkeypatch, hybrid):
    models = install_selection(installed, hybrid=hybrid)
    monkeypatch.setattr(integration, 'PROJECT_ROOT', installed[0])
    assert integration.model_dir_for('best') == models
    service = integration.create_real_service('best')
    assert service.mode == 'best' and service.is_ready
    assert service.allow_cold_start_fallback
    assert service.recommend_games('known', top_k=1)[0].game_id == ('g2' if hybrid else 'g1')
    assert service.recommend_games('app:new', top_k=1)[0].is_fallback


def test_best_ui_missing_export_reports_installation_error(tmp_path, monkeypatch):
    monkeypatch.setattr(integration, 'PROJECT_ROOT', tmp_path)
    service = integration.create_real_service('best')
    assert not service.is_ready and service.supports_model_comparison
    with pytest.raises(ConfigurationError, match='best_model.json'):
        service.recommend_games('known', top_k=1)


def test_best_bootstrap_uses_real_service(monkeypatch):
    marker = object()
    monkeypatch.setenv('RECSYS_MODE', 'best')
    assert bootstrap.default_service_mode() == 'best'
    monkeypatch.setattr(integration, 'create_real_service', lambda mode: marker if mode == 'best' else None)
    # Streamlit services are now cached per browser session, not globally.
    monkeypatch.setattr(bootstrap.st, 'session_state', {})
    assert bootstrap.get_service('best') is marker
    assert bootstrap.get_service('best') is marker
