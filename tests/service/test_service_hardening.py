from dataclasses import replace
import numpy as np
import pytest
from src.contracts.dto import GameItem, Interaction, InteractionRecord
from src.contracts.exceptions import ColdStartError, DataValidationError, EmptyDatasetError
from src.data.dataset import InteractionDataset
from src.service.dataset_access import compact_interactions
from src.service.pretrained import PretrainedServiceFacade, PretrainedDatasetProxy, DatasetHistory
from src.service.pretrained_comparison import PretrainedComparisonService
from src.service.validators import validate_dataset, validate_evaluation_dataset
from tests.service.helpers import StubDataset, StubModel
from tests.service.test_pretrained import StubRealPretrainedRecommender
from tests.service.test_pretrained_comparison import StubPretrained


def adapter(**kwargs):
    data = StubDataset()
    model = StubModel().fit(data)
    arguments = dict(model=model, user_mapper=data.user_mapper, item_mapper=data.item_mapper,
        catalog=data._games, user_seen_items={0:{0,1},1:{2},2:{3}},
        mapping_fingerprint=data.mapping_fingerprint, train_fingerprint=data.fingerprint)
    arguments.update(kwargs)
    return PretrainedServiceFacade(**arguments)


def test_missing_positive_history_is_rejected():
    with pytest.raises(DataValidationError, match='positive TRAIN'):
        adapter()


def test_runtime_like_does_not_create_trained_profile_and_sessions_share_no_history():
    first = adapter(user_positive_items={0:{0},1:{2}})
    second = first.new_session()
    first.record_user_interaction('u2','g4')
    with pytest.raises(ColdStartError):
        first.recommend_games('u2')
    assert first.get_interaction_snapshot('u2') == ('g4',)
    assert second.get_interaction_snapshot('u2') == ()


def test_positive_must_be_seen_in_train():
    with pytest.raises(DataValidationError, match='subset'):
        adapter(user_positive_items={0:{4}})


def test_source_dataset_history_is_lazy():
    data = StubDataset()
    facade = adapter(train_dataset=data)
    assert isinstance(facade._user_seen_items, DatasetHistory)
    assert facade._user_seen_items.dataset is data
    assert facade.recommend_games('u0', top_k=1)[0].game_id == 'g2'


def test_empty_native_dataset_raises_domain_exception():
    with pytest.raises(EmptyDatasetError):
        PretrainedServiceFacade(StubRealPretrainedRecommender(), train_dataset=StubDataset(interactions=[]))


def attested_native(data):
    model = StubRealPretrainedRecommender()
    model._items = tuple(data.item_mapper.to_raw(i) for i in range(data.num_items))
    model._item_map = {v:i for i,v in enumerate(model._items)}
    model._seen = np.array([(r.user_id,r.item_id) for r in data.interactions],dtype=np.int64)
    model.provenance.update(mapping_fingerprint=data.mapping_fingerprint, train_fingerprint=data.fingerprint)
    return model


def test_native_requires_matching_provenance_order_and_history():
    data = StubDataset()
    model = attested_native(data)
    assert PretrainedServiceFacade(model, train_dataset=data).dataset is data
    model._seen = model._seen[:-1]
    with pytest.raises(DataValidationError, match='history'):
        PretrainedServiceFacade(model, train_dataset=data)
    model = attested_native(data)
    model._items = tuple(reversed(model._items))
    with pytest.raises(DataValidationError, match='mapping'):
        PretrainedServiceFacade(model, train_dataset=data)
    model = attested_native(data)
    model.provenance.pop('train_fingerprint')
    with pytest.raises(DataValidationError, match='attest'):
        PretrainedServiceFacade(model, train_dataset=data)


@pytest.mark.parametrize('failure', ['fallback','duplicate','seen','unknown','nan','rank','too_many'])
def test_invalid_model_output_is_isolated(failure):
    class Bad(StubPretrained):
        def recommend_games(self,*args,**kwargs):
            row = super().recommend_games(*args,**kwargs)[0]
            if failure=='fallback': return [replace(row,is_fallback=True,model_name='Popularity')]
            if failure=='duplicate': return [row,replace(row,rank=2)]
            if failure=='seen': return [replace(row,game_id='g0')]
            if failure=='unknown': return [replace(row,game_id='unknown')]
            if failure=='nan': return [replace(row,predicted_score=float('nan'))]
            if failure=='rank': return [replace(row,rank=2)]
            return [row]*3
    service=PretrainedComparisonService({'Bad':Bad('bad'),'Good':StubPretrained('good')})
    result=service.compare_recommendations('u0',['Bad','Good'],top_k=2)
    assert result.results['Bad'].error_code=='DataValidationError'
    assert result.results['Good'].status=='success'


def test_compact_validation_and_overlap_never_materialize_dtos(monkeypatch):
    games={'g0':GameItem(item_id='g0',title='Zero'),'g1':GameItem(item_id='g1',title='One')}
    data=InteractionDataset([InteractionRecord(user_id='u0',item_id='g0',rating=1.,timestamp=1)],games)
    validation=InteractionDataset.from_arrays(split_name='validation',catalog=data._catalog,
        user_mapper=data.user_mapper,item_mapper=data.item_mapper,
        users=np.array([0]),items=np.array([0]),ratings=np.array([1.]),timestamps=np.array([2]),texts={})
    def forbidden(self):
        raise AssertionError('DTO materialization')
    monkeypatch.setattr(InteractionDataset,'interactions',property(forbidden))
    validate_dataset(data,'train')
    with pytest.raises(DataValidationError, match='duplicate user-item'):
        validate_evaluation_dataset(validation,data)


def test_compact_offsets_corruption_is_detected():
    data=InteractionDataset([InteractionRecord(user_id='u0',item_id='g0',rating=1.,timestamp=1)],
        {'g0':GameItem(item_id='g0',title='Game')})
    data._indptr=np.array([0,0])
    with pytest.raises(DataValidationError): validate_dataset(data,'train')


def test_foreign_dataset_private_names_do_not_bypass_public_history_validation():
    data=StubDataset()
    for name in ('_users','_items','_ratings','_indptr','_keys'):
        setattr(data,name,np.array([]))
    assert compact_interactions(data) is None
    data.get_user_positive_items=lambda user: frozenset()
    with pytest.raises(DataValidationError,match='history'):
        validate_dataset(data,'train')


def test_user_limit_does_not_build_full_tuple():
    class Users(dict):
        def __len__(self): return 10_000_000
        def __iter__(self):
            for i in range(10_000_000):
                if i > 2: raise AssertionError('iterated beyond requested limit')
                yield str(i)
    model=StubRealPretrainedRecommender()
    model._users=Users({'0':0})
    facade=PretrainedServiceFacade(model)
    assert facade.get_available_user_ids(limit=2)==('0','1')



@pytest.mark.parametrize("field", ["_users", "_items", "_seen", "_item_map"])
def test_native_facade_rejects_missing_serving_fields(field):
    model = StubRealPretrainedRecommender()
    delattr(model, field)
    with pytest.raises(DataValidationError, match="missing"):
        PretrainedServiceFacade(model)


def test_native_facade_accepts_explicit_empty_history():
    model = StubRealPretrainedRecommender()
    model._seen = np.empty((0, 2), dtype=np.int64)
    facade = PretrainedServiceFacade(model)
    assert facade.get_user_played_games("u0") == []
