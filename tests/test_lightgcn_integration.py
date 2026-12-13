"""LightGCN fits the shared contracts and portable serving/evaluation boundary."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.contracts.dto import GameItem, ModelConfig
from src.contracts.exceptions import ConfigurationError, DataValidationError
from src.contracts.interfaces import BaseRecommender
from src.models.lightgcn import LightGCNRecommender
from src.models._array.data import PreparedData
from src.models._array.popularity import PopularityRecommender
from src.models._array.service import load_bundle, save_bundle
from src.models.pretrained import PretrainedRecommender
from tests.test_team_models import FixtureDataset

ROOT = Path(__file__).resolve().parents[1]


class LightGCNIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lightgcn_integration_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        pairs = lambda rows: np.array(rows, dtype=np.int64).reshape(-1, 2)
        self.data = PreparedData(['known', 'second'], ['g0', 'g1', 'g2', 'g3'],
            {'train': pairs([[0,0],[1,1]]), 'train_seen': pairs([[0,0],[0,1],[1,1]]),
             'validation': pairs([[0,2],[1,3]]),
             'validation_seen': pairs([[0,0],[0,1],[0,2],[1,1],[1,3]]),
             'test': pairs([[0,3],[1,2]])},
            {f'g{i}': {'title':f'Game {i}'} for i in range(4)}, {})
        self.prepared = self.root/'prepared'
        self.data.save(self.prepared)
        from src.models._array.lightgcn import LightGCNRecommender as ArrayLightGCN
        self.engine = ArrayLightGCN(factors=2, layers=2, epochs=1)
        self.engine.n_users, self.engine.n_items = 2, 4
        self.engine.P = np.array([[1.,0.],[0.,1.]], dtype=np.float32)
        self.engine.Q = np.array([[3.,0.],[2.,0.],[1.,4.],[0.,3.]], dtype=np.float32)
        self.engine._is_fitted = True
        self.engine.best_epoch, self.engine.history = 1, []
        self.engine.feature_info = None
        self.engine.training_info = {'embedding_policy':'uniform ego-plus-layer means; final inference factors'}
        self.pop = PopularityRecommender().fit(self.data.arrays['train'],2,4)
        self.bundle = self.root/'lightgcn'/'cpu'
        save_bundle(self.bundle, self.engine, self.pop, self.data, compact=True)

    def test_compact_and_full_final_embeddings_roundtrip(self):
        for compact in (True, False):
            folder = self.bundle if compact else self.root/'full'
            if not compact: save_bundle(folder,self.engine,self.pop,self.data,compact=False)
            model, popularity, info, seen = load_bundle(folder)
            self.assertEqual(info['model_type'],'LightGCNRecommender')
            self.assertEqual(model.source,'lightgcn')
            for user in range(2): np.testing.assert_array_equal(model.score_all(user),self.engine.Q@self.engine.P[user])
            np.testing.assert_array_equal(seen,self.data.arrays['train_seen'])
            np.testing.assert_array_equal(popularity.counts,self.pop.counts)

    def test_serving_preserves_dislike_exclusion_and_automatic_popularity(self):
        model = PretrainedRecommender.load(self.bundle)
        rows=model.recommend_games('known',top_k=10)
        self.assertEqual([r.game_id for r in rows],['g2','g3'])
        self.assertTrue(all(r.model_name=='lightgcn' and not r.is_fallback for r in rows))
        self.assertEqual(model.recommend_games('known',extra_seen=['g2'])[0].game_id,'g3')
        rows=model.recommend_games('app:new',top_k=10,extra_seen=['g0'])
        self.assertEqual(rows[0].game_id,'g1')
        self.assertTrue(all(r.is_fallback and r.model_name=='Popularity' for r in rows))
        lookup=lambda gid: GameItem(gid,gid,('Action',),5 if gid=='g3' else 20)
        filtered=PretrainedRecommender.load(self.bundle,catalog_lookup=lookup)
        self.assertEqual(filtered.recommend_games('known',max_price=10,genre_filter='action')[0].game_id,'g3')

    def test_compact_serving_does_not_import_torch(self):
        code = """import importlib.abc,sys
class RejectTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('Serving must not import Torch')
sys.meta_path.insert(0,RejectTorch())
from src.models.pretrained import PretrainedRecommender
m=PretrainedRecommender.load(sys.argv[1])
assert m.recommend_games('known')[0].model_name=='lightgcn'
assert not any(n=='torch' or n.startswith('torch.') for n in sys.modules)
"""
        result=subprocess.run([sys.executable,'-B','-c',code,str(self.bundle)],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_cli_lightgcn_uses_the_new_bundle_and_source(self):
        result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/recommend.py'),
            '--model','lightgcn','--model-dir',str(self.bundle),'--user','known','--k','1'],
            cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        row=json.loads(result.stdout)[0]
        self.assertEqual((row['game_id'],row['model_name'],row['is_fallback']),('g2','lightgcn',False))

    def test_existing_service_factory_and_menu_can_use_lightgcn(self):
        import src.integration as integration
        from src.ui.bootstrap import SERVICE_MODES
        self.assertIn('lightgcn',SERVICE_MODES)
        self.assertEqual(integration.model_dir_for('lightgcn'),ROOT/'artifacts/models/lightgcn/cpu')
        with patch.object(integration,'model_dir_for',return_value=self.bundle):
            service=integration.create_real_service('lightgcn')
        self.assertEqual(service.mode,'lightgcn')
        self.assertEqual(service.model_name,'lightgcn')
        self.assertEqual(service.recommend_games('known',top_k=1)[0].game_id,'g2')
        with patch.object(integration,'model_dir_for',return_value=self.root/'missing'):
            unavailable=integration.create_real_service('lightgcn')
            self.assertFalse(unavailable.is_ready)
            self.assertTrue(unavailable.supports_model_comparison)
            with self.assertRaisesRegex(ConfigurationError,'LightGCN|LIGHTGCN'):
                unavailable.recommend_games('u0',top_k=1)

    def test_fresh_ranking_evaluation_uses_original_full_catalog(self):
        from benchmarks.legacy_adapter import LegacyPrepared,SavedModelRanker
        from src.evaluation import Evaluator,EvaluationProtocol
        prepared=LegacyPrepared.load(self.prepared)
        ranker=SavedModelRanker.load(self.bundle,prepared,name='LightGCN')
        result=Evaluator(EvaluationProtocol(ks=(1,2))).evaluate_rankings(ranker,prepared.context('validation'))
        self.assertEqual(result.model_name,'LightGCN')
        self.assertEqual(len(result.per_user),2)
        self.assertEqual(result.metrics['Recall@2'],1.)
        self.assertEqual(ranker.metadata()['model_type'],'LightGCNRecommender')

    def test_fresh_benchmark_accepts_lightgcn_without_altering_historical_reference(self):
        from benchmarks import run_pretrained
        self.assertNotIn('lightgcn',run_pretrained.MODEL_TYPES)
        self.assertEqual(run_pretrained.BENCHMARK_MODEL_TYPES['lightgcn'],'LightGCNRecommender')
        config={'run_name':'lightgcn_fixture','prepared_dir':str(self.prepared),
            'models':[{'kind':'lightgcn','name':'LightGCN','model_dir':str(self.bundle)},
                      {'kind':'cornac_most_pop','name':'CornacMostPop'}],
            'protocol':{'ks':[1,2]},'benchmark':{'split':'validation','max_users':0,'seed':42},
            'output_dir':str(self.root/'results')}
        path=self.root/'benchmark.json';path.write_text(json.dumps(config),encoding='utf-8')
        checked=run_pretrained._benchmark_config(path,None,None,None)[3]
        self.assertEqual(checked['models'][0]['kind'],'lightgcn')

    def test_public_adapter_passes_only_positive_train_edges_and_all_seen_history(self):
        data=FixtureDataset()
        model=LightGCNRecommender(ModelConfig(n_factors=2,n_epochs=1),layers=0,device='cpu',batch_size=4)
        self.assertIsInstance(model,BaseRecommender)
        observed={}
        def fit(pairs,n_users,n_items,**kwargs):
            observed.update(pairs=pairs.copy(),seen=kwargs['observed'].copy(),device=kwargs['device'],batch_size=kwargs['batch_size'])
            engine=model.core_model
            engine.n_users,engine.n_items=n_users,n_items
            engine.P=np.ones((n_users,2));engine.Q=np.ones((n_items,2))
            engine._is_fitted=True
            if kwargs['validation_score'] is not None: self.assertEqual(kwargs['validation_score'](engine),.5)
            return engine
        with patch.object(model.core_model,'fit',side_effect=fit):
            model.fit(data,validation_score=lambda candidate: .5)
        np.testing.assert_array_equal(observed['pairs'],[[0,0],[1,1],[1,2]])
        np.testing.assert_array_equal(observed['seen'],[[0,0],[0,1],[1,1],[1,2],[2,3]])
        self.assertEqual((observed['device'],observed['batch_size']),('cpu',4))
        self.assertTrue(model.is_fitted)
        self.assertEqual(model.mapping_fingerprint,data.mapping_fingerprint)
        self.assertEqual(model.score_items(0,[1,3]).tolist(),[2.,2.])
        with self.assertRaises(ConfigurationError): model.fit(data,item_features=np.eye(4))
        self.assertFalse(model.is_fitted)
        with self.assertRaises(DataValidationError): model.fit(replace(data,split_name='validation'))

    def test_public_settings_reject_invalid_runtime_options(self):
        for kwargs in ({'layers':True},{'layers':-1},{'graph_updates_per_epoch':0},
                       {'device':'mps'},{'device':None},{'batch_size':False},{'batch_size':0}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ConfigurationError): LightGCNRecommender(**kwargs)


if __name__=='__main__': unittest.main()
