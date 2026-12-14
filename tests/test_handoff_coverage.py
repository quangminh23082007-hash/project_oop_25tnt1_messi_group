"""Contract tests for supplied team splits, expanded coverage and CPU handoff."""
import csv
from importlib.util import find_spec
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

pa=pytest.importorskip('pyarrow')
pq=pytest.importorskip('pyarrow.parquet')
from src.models._array.data import prepare, PreparedData, file_sha256
from src.models.full_data import prepare_full_dataset
from src.models.full_retrain import load_config
from src.models.handoff import export_handoff, verify_handoff
from src.models.pretrained import PretrainedRecommender

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    from tests.test_full_retrain import complete_fixture, tiny_config


def csv_write(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


@pytest.fixture
def supplied(tmp_path):
    root=tmp_path/'processed-gamedata';p=root/'processed';a=root/'artifacts'
    p.mkdir(parents=True);a.mkdir()
    rows=[]
    for u in range(4):
        for offset,phase in enumerate(('train','train','train','validation','test')):
            rows.append(dict(user_id=f'u{u}',item_id=f'g{u*3+offset}',rating=1,
                             timestamp=1700000000000+len(rows),text='',split=phase))
    rows.extend([dict(user_id='single_positive',item_id='g0',rating=1,timestamp=1700000000000,text='',split='train'),
                 dict(user_id='single_negative',item_id='g1',rating=0,timestamp=1700000000000,text='',split='train'),
                 dict(user_id='holdout_positive',item_id='g2',rating=0,timestamp=1700000000000,text='',split='train'),
                 dict(user_id='holdout_positive',item_id='g3',rating=1,timestamp=1700000000001,text='',split='validation')])
    csv_write(a/'reviews.csv',rows,['user_id','item_id','rating','timestamp','text','split'])
    users=sorted({r['user_id'] for r in rows},reverse=True)
    items=sorted({r['item_id'] for r in rows},reverse=True)
    mapping=dict(user_raw_ids=users,item_raw_ids=items,mapping_fingerprint='team-fingerprint')
    (a/'mapping.json').write_text(json.dumps(mapping),encoding='utf-8')
    report=dict(mapping=dict(num_users=len(users),num_items=len(items)),splits={phase:dict(
        interactions=sum(r['split']==phase for r in rows),positive=sum(r['split']==phase and r['rating']==1 for r in rows))
        for phase in ('train','validation','test')},artifacts={name:dict(sha256=file_sha256(a/name))
        for name in ('reviews.csv','mapping.json')},catalog=dict(price_currency='USD'))
    (a/'data_report.json').write_text(json.dumps(report),encoding='utf-8')
    # Raw interactions are deliberately different: the importer must use the supplied split.
    pq.write_table(pa.Table.from_pylist([dict(user_id='unused',game_id='unused',recommended=False)]),p/'interactions.parquet')
    pq.write_table(pa.Table.from_pylist([dict(game_id=i,name='Game '+i,genres=['Action'],categories=['Singleplayer'],
        tags=['Story'],price=0.0 if i=='g0' else 9.99,is_free=i=='g1',developer='Studio') for i in items]),p/'games.parquet')
    reviews=[dict(user_id=r['user_id'],game_id=r['item_id'],review='REVIEW '+r['split']+' '+r['user_id']+' '+r['item_id']) for r in rows]
    reviews.append(dict(reviews[0],review='CONFLICT later snapshot'))
    csv_write(p/'reviews.csv',reviews,['user_id','game_id','review'])
    for name in ('train_reviews.jsonl','validation_reviews.jsonl','test_reviews.jsonl'):(a/name).write_text('')
    return root,rows,mapping


def import_supplied(supplied,out,**extra):
    return prepare_full_dataset(supplied[0],out,min_user=1,min_item=1,coverage_policy='all_users',
        split_source='provided',currency='USD',**extra)


def test_supplied_split_mapping_singletons_prices_and_train_text(supplied,tmp_path):
    data=import_supplied(supplied,tmp_path/'prepared')
    root,rows,mapping=supplied
    assert data.user_ids==mapping['user_raw_ids'] and data.item_ids==mapping['item_raw_ids']
    user={u:i for i,u in enumerate(data.user_ids)};item={g:i for i,g in enumerate(data.item_ids)}
    for phase in ('train','validation','test'):
        expected={(user[r['user_id']],item[r['item_id']]) for r in rows if r['split']==phase and r['rating']==1}
        assert set(map(tuple,data.arrays[phase]))==expected
    assert (user['single_negative'],item['g1']) in set(map(tuple,data.arrays['train_seen']))
    assert (user['single_negative'],item['g1']) not in set(map(tuple,data.arrays['train']))
    assert data.report['counts']['source_users']==len(mapping['user_raw_ids'])
    assert data.report['counts']['conflicting_train_review_rows_skipped']==1
    text=(tmp_path/'prepared/train_reviews.jsonl').read_text()
    assert 'REVIEW train' in text and 'REVIEW validation' not in text and 'REVIEW test' not in text and 'CONFLICT' not in text
    assert data.catalog['g0']['price'] is None  # zero does not prove free when zero_price_is_free=False
    assert data.catalog['g1']['price']==0.0
    assert data.catalog['g2']['price']==9.99 and data.catalog['g2']['currency']=='USD'
    assert data.catalog['g2']['genres']==['Action'] and data.catalog['g2']['categories']==['Singleplayer']
    assert data.report['full_retrain_source']['split_labels_preserved'] is True
    assert (tmp_path/'prepared/source_data_report.json').is_file()
    free_data=import_supplied(supplied,tmp_path/'prepared_free',zero_price_is_free=True)
    assert free_data.catalog['g0']['price']==0.0
    assert free_data.catalog['g0']['price_status']=='confirmed_free'


def test_supplied_checksum_and_population_guard(supplied,tmp_path):
    root,_,_=supplied
    with (root/'artifacts/reviews.csv').open('a') as f:f.write('tampered')
    with pytest.raises(ValueError,match='checksum mismatch'):import_supplied(supplied,tmp_path/'bad')


def test_all_users_random_anchors_do_not_drop_single_review_users(tmp_path):
    path=tmp_path/'raw.csv'
    rows=[dict(user_id=f'u{i}',game_id=f'g{i%4}',recommended=i%2) for i in range(15)]
    rows += [dict(user_id='many',game_id=f'g{i}',recommended=1) for i in range(8)]
    csv_write(path,rows,['user_id','game_id','recommended'])
    data=prepare(path,tmp_path/'prepared',allow_unverified_users=True,min_user=1,min_item=1,coverage_policy='all_users')
    assert len(data.user_ids)==16
    assert len(np.unique(data.arrays['train_seen'][:,0]))==16
    for name in ('validation','test'):
        assert not set(map(tuple,data.arrays['train_seen'])).intersection(map(tuple,data.arrays[name]))
    assert sum(s['all_reviews'] for s in data.report['splits'].values())==len(rows)


@pytest.mark.skipif(not HAS_TORCH, reason="Full retraining tests require Torch")
def test_full_supplied_recipe_handoff_and_fallback(supplied,tmp_path,tiny_config):
    tiny_config['data'].update(split_source='provided',coverage_policy='all_users',compress_reviews=True)
    run=tmp_path/'run'
    complete_fixture(supplied[0],run,tiny_config)
    data=PreparedData.load(run/'prepared')
    assert data.report['text']['file']=='train_reviews.jsonl.gz'
    assert not (run/'prepared/train_reviews.jsonl').exists()
    for kind in ('bpr','text_bpr','lightgcn'):
        assert (run/'models'/kind/'weights.npz').samefile(run/'models'/kind/'cpu/weights.npz')
        assert not list((run/'models'/kind/'checkpoints').glob('epoch_*'))
    manifest=verify_handoff(run/'handoff')
    assert manifest['cpu_smoke_passed'] and manifest['acceptance_examples_complete']
    assert not manifest['fully_meets_handoff_requirements']  # price date remains unknown
    shared_catalog={row['game_id']:row for row in json.loads((run/'handoff/shared_catalog.json').read_text())}
    assert shared_catalog['g0']['price']==0.0 and shared_catalog['g1']['price']==0.0
    assert 'treated as free' in json.loads((run/'handoff/catalog_metadata.json').read_text())['zero_price_policy']
    examples=json.loads((run/'handoff/acceptance_examples.json').read_text())['examples']
    assert len(examples)==3
    for kind in ('bpr','text_bpr'):
        with zipfile.ZipFile(run/'handoff'/f'{kind}_cpu.zip') as archive:archive.extractall(tmp_path/'portable')
        model=PretrainedRecommender.load(tmp_path/'portable/artifacts/models'/kind/'cpu')
        for user,excluded in (('single_negative','g1'),('holdout_positive','g2')):
            rows=model.recommend_games(user,top_k=5)
            assert rows and all(r.is_fallback and r.model_name=='Popularity' and r.game_id!=excluded for r in rows)
            np.testing.assert_array_equal(model._model.score_all(model._users[user]),model._popularity.counts)
        assert all(not r.is_fallback for r in model.recommend_games('single_positive',top_k=5))
        for example in examples:
            actual=model.recommend_games(example['user_id'],top_k=5)
            assert [r.game_id for r in actual]==[r['game_id'] for r in example['top5'][kind]]
        validation=json.loads((run/'handoff'/f'{kind}_validation.json').read_text())
        assert validation['evaluation_split']=='validation' and validation['is_final_test'] is False and validation['k']==2
    with zipfile.ZipFile(run/'handoff/prepared_evaluation.zip') as archive:archive.extractall(tmp_path/'eval')
    assert PreparedData.load(tmp_path/'eval/prepared').report['fingerprint']==data.report['fingerprint']
    assert export_handoff(run)['files_sha256']==manifest['files_sha256']
    # A valid but changed exported bundle must never reuse an older handoff silently.
    info_path=run/'models/bpr/cpu/model_info.json'
    info=json.loads(info_path.read_text());info['item_ids']=list(reversed(info['item_ids']));info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError,match='stale'):export_handoff(run)
    with pytest.raises(ValueError,match='mismatch'):export_handoff(run,tmp_path/'different')


def test_default_recipe_uses_supplied_data_and_usd():
    config=load_config()
    assert config['data']['split_source']=='provided'
    assert config['data']['min_user']==3 and config['data']['min_item']==2
    assert config['data']['coverage_policy']=='positive_core'
    assert config['data']['currency']=='USD' and config['data']['price_observed_at'] is None
    assert config['data']['zero_price_is_free'] is True


@pytest.fixture
def supplied_core(supplied):
    root,_,_=supplied
    rows=[]
    for user,train,validation,test,negative in (
            ('core0',('g0','g1','g2'),'g3','g4','g5'),
            ('core1',('g0','g3','g4'),'g1','g2','g5'),
            ('core2',('g1','g3','g5'),'g4','g0','g2'),
            ('core3',('g2','g4','g5'),'g0','g1','g3')):
        for game in train:
            rows.append(dict(user_id=user,item_id=game,rating=1,split='train'))
        rows.extend([dict(user_id=user,item_id=validation,rating=1,split='validation'),
                     dict(user_id=user,item_id=test,rating=1,split='test'),
                     dict(user_id=user,item_id=negative,rating=0,split='train')])
    # At least three TOTAL reviews is insufficient: the core is based on
    # positive TRAIN edges, and removing a rare item can cascade to its user.
    rows.extend([dict(user_id='single',item_id='g0',rating=1,split='train'),
                 dict(user_id='two_positive',item_id='g0',rating=1,split='train'),
                 dict(user_id='two_positive',item_id='g1',rating=1,split='train'),
                 dict(user_id='two_positive',item_id='g2',rating=0,split='train'),
                 dict(user_id='heldout_count',item_id='g0',rating=1,split='train'),
                 dict(user_id='heldout_count',item_id='g1',rating=1,split='validation'),
                 dict(user_id='heldout_count',item_id='g2',rating=1,split='test'),
                 dict(user_id='cascade',item_id='g0',rating=1,split='train'),
                 dict(user_id='cascade',item_id='g1',rating=1,split='train'),
                 dict(user_id='cascade',item_id='rare',rating=1,split='train'),
                 dict(user_id='negative_only',item_id='negative_item',rating=0,split='train')])
    for n,row in enumerate(rows):row.update(timestamp=1700000000000+n,text='')
    p=root/'processed';a=root/'artifacts'
    csv_write(a/'reviews.csv',rows,['user_id','item_id','rating','timestamp','text','split'])
    mapping=dict(user_raw_ids=sorted({r['user_id'] for r in rows},reverse=True),
                 item_raw_ids=sorted({r['item_id'] for r in rows},reverse=True))
    (a/'mapping.json').write_text(json.dumps(mapping),encoding='utf-8')
    report=dict(mapping=dict(num_users=len(mapping['user_raw_ids']),num_items=len(mapping['item_raw_ids'])),
        splits={phase:dict(interactions=sum(r['split']==phase for r in rows),
                           positive=sum(r['split']==phase and r['rating']==1 for r in rows))
                for phase in ('train','validation','test')},
        artifacts={name:dict(sha256=file_sha256(a/name)) for name in ('reviews.csv','mapping.json')},
        catalog=dict(price_currency='USD'))
    (a/'data_report.json').write_text(json.dumps(report),encoding='utf-8')
    pq.write_table(pa.Table.from_pylist([dict(game_id=i,name='Game '+i,genres=['Action'],price=9.99)
                                       for i in mapping['item_raw_ids']]),p/'games.parquet')
    csv_write(p/'reviews.csv',[dict(user_id=r['user_id'],game_id=r['item_id'],
              review='REVIEW '+r['split']+' '+r['user_id']+' '+r['item_id']) for r in rows],
              ['user_id','game_id','review'])
    return root,rows,mapping


def test_provided_positive_core_filters_min3_and_keeps_source_order(supplied_core,tmp_path):
    root,rows,mapping=supplied_core
    data=prepare_full_dataset(root,tmp_path/'core',min_user=3,min_item=2,
        coverage_policy='positive_core',split_source='provided',currency='USD')
    expected_users=[u for u in mapping['user_raw_ids'] if u.startswith('core')]
    expected_items=[g for g in mapping['item_raw_ids'] if g.startswith('g')]
    assert data.user_ids==expected_users and data.item_ids==expected_items
    user={u:i for i,u in enumerate(data.user_ids)};item={g:i for i,g in enumerate(data.item_ids)}
    assert len(user)==4 and len(item)==6
    for phase in ('train','validation','test'):
        expected={(user[r['user_id']],item[r['item_id']]) for r in rows
                  if r['user_id'] in user and r['item_id'] in item and r['rating']==1 and r['split']==phase}
        assert set(map(tuple,data.arrays[phase]))==expected
        assert data.report['splits'][phase]['all_reviews']==sum(r['split']==phase for r in rows)
    expected_seen={(user[r['user_id']],item[r['item_id']]) for r in rows
                   if r['user_id'] in user and r['item_id'] in item and r['split']=='train'}
    assert set(map(tuple,data.arrays['train_seen']))==expected_seen
    assert len(expected_seen)==16 and len(data.arrays['train'])==12
    assert np.all(np.bincount(data.arrays['train'][:,0],minlength=data.n_users)>=3)
    assert np.all(np.bincount(data.arrays['train'][:,1],minlength=data.n_items)>=2)
    assert not set(map(tuple,data.arrays['train_seen'])).intersection(map(tuple,data.arrays['validation']))
    assert not set(map(tuple,data.arrays['validation_seen'])).intersection(map(tuple,data.arrays['test']))
    text=(tmp_path/'core/train_reviews.jsonl').read_text()
    text_rows=[json.loads(line) for line in text.splitlines()]
    assert len(text_rows)==16 and any(not r['recommended'] for r in text_rows)
    assert all('REVIEW train core' in r['text'] for r in text_rows)
    assert 'REVIEW validation' not in text and 'REVIEW test' not in text and 'cascade' not in text
    source=data.report['full_retrain_source']
    assert source['source_num_users']==len(mapping['user_raw_ids'])
    assert source['source_num_items']==len(mapping['item_raw_ids'])
    assert source['retained_num_users']==4 and source['retained_num_items']==6
    assert source['excluded_num_users']==5 and source['excluded_num_items']==2
    assert source['split_labels_preserved'] and source['mapping_order_preserved']
    assert source['source_mapping_validated'] and not source['mapping_population_preserved']
    assert 'subset' in source['mapping_policy']
    assert data.report['counts']['users_removed_by_core']==5
    assert data.report['counts']['items_removed_by_core']==2
    assert any('new mapping/fingerprint' in line for line in data.report['limitations'])
    assert not any('mapping order are preserved exactly' in line for line in data.report['limitations'])
    all_data=import_supplied(supplied_core,tmp_path/'all')
    assert data.report['fingerprint']!=all_data.report['fingerprint']
    assert all_data.report['full_retrain_source']['mapping_population_preserved']
    assert PreparedData.load(tmp_path/'core').report['fingerprint']==data.report['fingerprint']


@pytest.mark.parametrize('field,removed,duplicate',[
    ('user_raw_ids','single',False),('item_raw_ids','negative_item',False),
    ('user_raw_ids','single',True),('item_raw_ids','negative_item',True)])
def test_core_import_validates_dropped_source_mapping_ids(supplied_core,tmp_path,field,removed,duplicate):
    root,_,mapping=supplied_core;a=root/'artifacts'
    if duplicate:mapping[field].append(removed)
    else:mapping[field].remove(removed)
    (a/'mapping.json').write_text(json.dumps(mapping),encoding='utf-8')
    report=json.loads((a/'data_report.json').read_text())
    report['artifacts']['mapping.json']['sha256']=file_sha256(a/'mapping.json')
    report['mapping']['num_users']=len(mapping['user_raw_ids'])
    report['mapping']['num_items']=len(mapping['item_raw_ids'])
    (a/'data_report.json').write_text(json.dumps(report),encoding='utf-8')
    # Updating the advertised checksum cannot hide corruption in an ID which
    # the positive core would otherwise remove.
    with pytest.raises(ValueError,match='duplicate IDs' if duplicate else 'source split IDs'):
        prepare_full_dataset(root,tmp_path/'bad_core',min_user=3,min_item=2,
            coverage_policy='positive_core',split_source='provided',currency='USD')
