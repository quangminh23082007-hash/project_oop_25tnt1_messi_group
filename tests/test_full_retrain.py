"""Exercise the fresh recipe with tiny real data and CPU training adapters.

Only hardware allocation and the large encoder are substituted. Source preparation,
all three trainer CLIs, validation selection, deployment and ZIP export run normally.
"""
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from unittest.mock import patch

import numpy as np
import pytest

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')
pytest.importorskip('torch')

from src.contracts.exceptions import ConfigurationError, DataValidationError
from src.models._array.data import PreparedData, file_sha256
from src.models._array.text_features import build_text_features
from src.models.deployment import load_best_model
from src.models.full_retrain import evaluate_selected, load_config, run_full_retrain

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source(tmp_path):
    processed = tmp_path/'database2/processed'
    processed.mkdir(parents=True)
    rows = [dict(user_id=f'u{u}', game_id=f'g{i}', recommended=True)
            for u in range(8) for i in range(8)]
    rows[0]['recommended'] = False
    pq.write_table(pa.Table.from_pylist(rows), processed/'interactions.parquet')
    pq.write_table(pa.Table.from_pylist([
        dict(game_id=f'g{i}', title=f'Game {i}', genres=['Action' if i%2 else 'Puzzle'],
             tags=['Story'], description=f'Adventure number {i}') for i in range(8)
    ]), processed/'games.parquet')
    with (processed/'reviews.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['user_id','game_id','review','language'])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(user_id=row['user_id'], game_id=row['game_id'],
                review=f"Detailed review for {row['game_id']} by {row['user_id']}",
                language='english' if int(row['user_id'][1:])%2 else 'vietnamese'))
    return processed.parent


@pytest.fixture
def tiny_config():
    return dict(data=dict(min_user=1, min_item=1, split_source="raw", coverage_policy="positive_core", compress_reviews=False), encoder=dict(embedding_dimension=32),
        models={kind:dict(factors=4, epochs=1, patience=1, batch_size=8,
                         **({'layers':1, 'graph_updates_per_epoch':1} if kind=='lightgcn' else {}))
                for kind in ('bpr','text_bpr','lightgcn')},
        content=dict(metadata_dimension=32),
        evaluation=dict(k=2, validation_max_users=3, test_max_users=3, hybrid_weights=[0,.5,1]))


def fixture_encode(prepared, out, cfg):
    class Encoder:
        dimension = 32
        info = dict(model=cfg['encoder']['model'], resolved_revision=cfg['encoder']['revision'],
                    dimension=32, max_tokens=cfg['encoder']['max_tokens'], fixture=True)
        def encode(self, texts):
            return np.array([[b+1 for b in hashlib.sha256(t.encode()).digest()]
                             for t in texts], dtype=np.float32)
    return build_text_features(prepared, out, encoder=Encoder(),
        batch_size=cfg['encoder']['batch_size'], max_tokens=cfg['encoder']['max_tokens'],
        max_reviews_per_item=cfg['review_features']['max_reviews_per_item'],
        selection=cfg['review_features']['selection'], selection_seed=cfg['data']['seed'],
        aggregation=cfg['review_features']['aggregation'], clean_reviews=cfg['review_features']['clean_reviews'])


def fixture_jobs(jobs, tokens, *, threads_per_job, on_status):
    # GPU isolation/concurrency is tested separately with actual owned subprocesses.
    assert tokens == ('0','1')
    assert [job.name for job in jobs] == ['text_bpr','bpr','lightgcn']
    statuses = []
    for index, job in enumerate(jobs):
        command = list(job.command)
        assert command[command.index('--device')+1] == 'cuda:0'
        command[command.index('--device')+1] = 'cpu'
        job.log_file.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with job.log_file.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        assert result.returncode == 0, job.log_file.read_text(encoding='utf-8')
        statuses.append(dict(name=job.name, status='completed', returncode=0,
                             gpu_token=tokens[index%2], log_file=str(job.log_file)))
        on_status(statuses)
    return statuses


def complete_fixture(source, out, config):
    with patch('src.models.full_retrain._require_two_gpus', return_value=('0','1')), \
         patch('src.models.full_retrain._encode_reviews', side_effect=fixture_encode), \
         patch('src.models.full_retrain.run_gpu_jobs', side_effect=fixture_jobs), \
         contextlib.redirect_stdout(io.StringIO()):
        return run_full_retrain(source, out, config)


def test_complete_recipe_exports_all_models_and_runs_frozen_test(source, tmp_path, tiny_config):
    before = {p:p.read_bytes() for p in source.rglob('*') if p.is_file()}
    run = tmp_path/'run'
    result = complete_fixture(source, run, tiny_config)
    state = json.loads((run/'run_manifest.json').read_text())
    assert state['status'] == 'complete'
    assert len(state['jobs']) == 3
    assert all(value['status']=='complete' for value in state['phases'].values())
    data = PreparedData.load(run/'prepared')
    assert data.n_users == 8 and data.n_items == 8
    assert data.report['config']['user_fraction'] == 1
    assert (run/'prepared/train_reviews.jsonl').is_file()
    assert all(data.catalog[gid]['genres'] for gid in data.item_ids)
    leaderboard = json.loads((run/'leaderboard.json').read_text())
    assert len(leaderboard['models']) == 6
    assert leaderboard['selection_split'] == 'validation'
    assert leaderboard['evaluation']['evaluated_users'] == 3
    assert all(r['validation']['ndcg@2'] <= leaderboard['models'][0]['validation']['ndcg@2']
               for r in leaderboard['models'])
    manifest = json.loads((run/'models/best_model.json').read_text())
    assert manifest['selected'] == leaderboard['models'][0] == result['selected']
    model = load_best_model(run/'models')
    assert model.recommend_games('u0', top_k=2)
    assert all(r.is_fallback and r.model_name=='Popularity'
               for r in model.recommend_games('app:never-trained', top_k=2))
    for kind in ('bpr','text_bpr','lightgcn'):
        info = json.loads((run/'models'/kind/'cpu/model_info.json').read_text())
        assert info['data_fingerprint'] == data.report['fingerprint']
        assert info['training_info']['actual_device'] == 'cpu'
        assert (run/'models'/kind/'weights.npz').is_file()
    archive = Path(result['cpu_archive'])
    with zipfile.ZipFile(archive) as z:
        checksums = json.loads(z.read('FULL_RETRAIN_SHA256.json'))
        assert all(hashlib.sha256(z.read(name)).hexdigest()==sha for name,sha in checksums.items())
        assert all('train_reviews' not in name and 'prepared/' not in name for name in z.namelist())
        z.extractall(tmp_path/'portable')
    portable = load_best_model(tmp_path/'portable/artifacts/models')
    assert [r.game_id for r in model.recommend_games('u0',top_k=2)] == [r.game_id for r in portable.recommend_games('u0',top_k=2)]
    best_before = (run/'models/best_model.json').read_bytes()
    with patch('src.models.full_retrain._require_two_gpus', side_effect=AssertionError('No GPU needed to reuse completed stages')), \
         patch('src.models.full_retrain._encode_reviews', side_effect=AssertionError('Do not re-encode')), \
         patch('src.models.full_retrain.run_gpu_jobs', side_effect=AssertionError('Do not retrain')), \
         contextlib.redirect_stdout(io.StringIO()):
        run_full_retrain(source, run, tiny_config, resume=True)
    assert (run/'models/best_model.json').read_bytes() == best_before
    config_path = run/'run_config.json'
    original_config = config_path.read_bytes()
    changed = json.loads(original_config)
    changed['evaluation']['test_max_users'] = 4
    config_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(DataValidationError, match='configuration changed'):
        evaluate_selected(run)
    assert not (run/'final_test.json').exists()
    config_path.write_bytes(original_config)
    from src.models.full_retrain import _verify_features, _verify_model
    cfg = load_config(tiny_config)
    feature_path = run/'review_features/feature_info.json'
    feature_info = json.loads(feature_path.read_text())
    original_feature_info = feature_path.read_bytes()
    changed = dict(feature_info)
    changed['encoder'] = dict(changed['encoder'], max_tokens=128)
    feature_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(DataValidationError, match='configuration'):
        _verify_features(run/'prepared', run/'review_features', cfg)
    feature_path.write_bytes(original_feature_info)
    model_path = run/'models/text_bpr/cpu/model_info.json'
    original_model_info = model_path.read_bytes()
    changed = json.loads(original_model_info)
    changed['feature_info']['features_sha256'] = 'different-cache'
    model_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(DataValidationError, match='different review feature cache'):
        _verify_model(run/'models/text_bpr', 'text_bpr', data.report['fingerprint'], cfg,
                      leaderboard['evaluation'], feature_info)
    model_path.write_bytes(original_model_info)
    report_path = run/'models/bpr/validation.json'
    original_report = report_path.read_bytes()
    changed = json.loads(original_report)
    changed['data_fingerprint'] = 'another-split'
    report_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(DataValidationError, match='another prepared split'):
        _verify_model(run/'models/bpr', 'bpr', data.report['fingerprint'], cfg,
                      leaderboard['evaluation'], feature_info)
    report_path.write_bytes(original_report)
    with contextlib.redirect_stdout(io.StringIO()):
        report = evaluate_selected(run)
    assert report['evaluation_split'] == 'test'
    assert report['model']['evaluated_users'] == 3
    assert (run/'models/best_model.json').read_bytes() == best_before
    state = json.loads((run/'run_manifest.json').read_text())
    assert state['phases']['export']['archive_sha256'] == file_sha256(archive)
    with zipfile.ZipFile(archive) as z:
        assert 'artifacts/models/final_test.json' in z.namelist()
    with pytest.raises(FileExistsError, match='already recorded'):
        evaluate_selected(run)
    with pytest.raises(ConfigurationError, match='configuration differs'):
        run_full_retrain(source, run, dict(tiny_config, evaluation=dict(k=3)), resume=True)
    with (source/'processed/reviews.csv').open('a') as f:
        f.write('\n')
    with pytest.raises(DataValidationError, match='Raw dataset changed'):
        run_full_retrain(source, run, tiny_config, resume=True)
    assert all(path.read_bytes()==value for path,value in before.items() if path.name!='reviews.csv')


def test_encoder_failure_retains_prepared_text_and_records_failure(source, tmp_path, tiny_config):
    run = tmp_path/'failed'
    with patch('src.models.full_retrain._require_two_gpus', return_value=('0','1')), \
         patch('src.models.full_retrain._encode_reviews', side_effect=RuntimeError('encoder fixture failure')), \
         contextlib.redirect_stdout(io.StringIO()), pytest.raises(RuntimeError, match='fixture failure'):
        run_full_retrain(source, run, tiny_config)
    state = json.loads((run/'run_manifest.json').read_text())
    assert state['status']=='failed'
    assert 'fixture failure' in state['error']
    assert (run/'prepared/train_reviews.jsonl').is_file()
    assert not (run/'full_retrain_cpu.zip').exists()
    with pytest.raises(ConfigurationError, match='fresh output'):
        run_full_retrain(source, run, tiny_config)
    with pytest.raises(ConfigurationError, match='Finish training'):
        evaluate_selected(run)


@pytest.mark.parametrize('changes', [
    {'data':{'user_fraction':.02}}, {'hardware':{'gpus':1}},
    {'encoder':{'revision':'main'}}, {'encoder':{'worker_timeout':float('inf')}},
    {'evaluation':{'hybrid_weights':[float('nan')]}}, {'not_a_setting':True},
    {'format_version':True}, {'data':{'verified_user_ids':True}},
])
def test_invalid_recipe_is_rejected(changes):
    with pytest.raises((ConfigurationError, ValueError)):
        load_config(changes)
