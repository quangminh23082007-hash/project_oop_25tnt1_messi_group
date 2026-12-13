"""Fresh single-visible-GPU BPR/TextBPR training and portable checkpoint tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.contracts.exceptions import ConfigurationError
from src.models._array.data import PreparedData, file_sha256
from src.models._array.service import load_bundle
from src.models.pretrained import PretrainedRecommender
from src.models.recommender_training import train_recommender

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(torch is None, 'Install the train extra to fit recommender models')
class RecommenderTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='fresh_recommender_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prepared = self.root / 'prepared'
        pairs = lambda rows: np.array(rows, dtype=np.int64).reshape(-1, 2)
        self.data = PreparedData(['alice','bob'], [f'g{i}' for i in range(5)], {
            'train': pairs([[0,0],[0,1],[1,2],[1,3]]),
            'train_seen': pairs([[0,0],[0,1],[0,4],[1,2],[1,3]]),
            'validation': pairs([[0,2],[1,4]]),
            'validation_seen': pairs([[0,0],[0,1],[0,2],[0,4],[1,2],[1,3],[1,4]]),
            'test': pairs([[0,3],[1,0]]),
        }, {f'g{i}': {'title':f'Game {i}','categories':['Legacy'],
                       'genres':['Action' if i < 3 else 'Puzzle']}
             for i in range(5)}, {'config':{'train_fraction':.7,'validation_fraction':.15}})
        self.data.save(self.prepared)
        source = self.prepared / 'train_reviews.jsonl'
        positive = set(map(tuple,self.data.arrays['train']))
        records = [dict(user_idx=int(u),item_idx=int(i),game_id=f'g{i}',text=f'review {u} {i}',
                        recommended=(int(u),int(i)) in positive)
                   for u,i in self.data.arrays['train_seen']]
        source.write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf-8')
        self.data.report['text']={'sha256':file_sha256(source)}
        self.data.save(self.prepared)
        self.features = self.root / 'features'
        self.features.mkdir()
        self.X = np.array([[1,0],[1,0],[0,1],[0,1],[2**-.5,2**-.5]],dtype=np.float32)
        np.savez_compressed(self.features/'features.npz',X=self.X,
                            review_counts=np.ones(5,dtype=np.int64))
        info=dict(format_version=1,data_fingerprint=self.data.report['fingerprint'],
                  train_reviews_sha256=file_sha256(source),features_sha256=file_sha256(self.features/'features.npz'),
                  n_items=5,dimension=2,reviews_encoded=5,encoder={'model':'test-fixed-encoder'})
        (self.features/'feature_info.json').write_text(json.dumps(info),encoding='utf-8')

    def train(self,out,kind='bpr',**changes):
        options=dict(model_kind=kind,features_dir=self.features if kind=='text-bpr' else None,
                     device='cpu',factors=4,epochs=3,patience=3,batch_size=2,k=2,
                     eval_max_users=0,seed=42)
        options.update(changes)
        with contextlib.redirect_stdout(io.StringIO()):
            return train_recommender(self.prepared,out,**options)

    def test_fresh_bpr_and_text_exports_preserve_data_and_exclude_all_history(self):
        before={p:p.read_bytes() for p in self.prepared.iterdir()}
        for kind in ('bpr','text-bpr'):
            with self.subTest(model=kind):
                out=self.root/kind
                with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'7'}): report=self.train(out,kind)
                self.assertEqual(report['model'],kind)
                self.assertEqual(report['selection_split'],'validation')
                self.assertEqual(report['validation']['evaluated_users'],2)
                self.assertEqual(report['validation']['candidate_catalog_size'],5)
                self.assertEqual(report['training_info']['cuda_visible_devices'],'7')
                self.assertIsNone(report['training_info']['physical_gpu_token'])
                self.assertEqual(report['training_info']['actual_device'],'cpu')
                full,_,_,_=load_bundle(out)
                compact,_,_,_=load_bundle(out/'cpu')
                np.testing.assert_allclose(full.score_all(0),compact.score_all(0),atol=1e-6)
                if kind=='text-bpr':
                    np.testing.assert_array_equal(full.X,self.X)
                    self.assertGreater(float(np.linalg.norm(full.W)),0)
                model=PretrainedRecommender.load(out/'cpu')
                self.assertTrue(all(r.game_id not in {'g0','g1','g4'} for r in model.recommend_games('alice')))
                self.assertTrue(all(r.is_fallback and r.model_name=='Popularity'
                                    for r in model.recommend_games('app:new')))
                self.assertTrue(all(r.genres for r in model.recommend_games('alice')))
                self.assertEqual([r.game_id for r in model.recommend_games('alice',genre_filter='puzzle')],['g3'])
                checkpoint=json.loads((out/'best_checkpoint.json').read_text(encoding='utf-8'))
                self.assertEqual(checkpoint['best_epoch'],report['best_epoch'])
                self.assertEqual(PretrainedRecommender.load(out/checkpoint['path']).model_name,kind.replace('-','_'))
                self.assertTrue(1<=len(list((out/'checkpoints').iterdir()))<=2)
                with self.assertRaises(ConfigurationError): self.train(out,kind)
        for p,raw in before.items(): self.assertEqual(p.read_bytes(),raw)

    def test_feature_cache_mismatch_rejected_before_training_outputs(self):
        path=self.features/'feature_info.json'
        info=json.loads(path.read_text(encoding='utf-8'));info['data_fingerprint']='other-split'
        path.write_text(json.dumps(info),encoding='utf-8')
        out=self.root/'bad-cache'
        with self.assertRaisesRegex(ValueError,'different split'):self.train(out,'text-bpr')
        self.assertFalse(out.exists())

    def test_feature_requirements_and_parameters_are_explicit(self):
        for options in ({'model_kind':'invalid'}, {'model_kind':'bpr','features_dir':self.features},
                        {'model_kind':'text-bpr'}, {'model_kind':'bpr','batch_size':0},
                        {'model_kind':'bpr','learning_rate':True}):
            with self.subTest(options=options):
                with self.assertRaises(ConfigurationError):
                    train_recommender(self.prepared,self.root/'invalid',device='cpu',**options)

    def test_only_two_successful_best_checkpoints_are_retained(self):
        values=iter([.1,.2,.3,.4,.4,.4])
        def metric(*args,**kwargs):
            score=next(values)
            return {'ndcg@2':score,'recall@2':score,'evaluated_users':2,
                    'eligible_users':2,'candidate_catalog_size':5,'candidate_policy':'all train items minus observed history'}
        out=self.root/'retention'
        with patch('src.models.recommender_training.evaluate',side_effect=metric):
            report=self.train(out,epochs=4,patience=10)
        self.assertEqual(report['best_epoch'],4)
        self.assertEqual(sorted(p.name for p in (out/'checkpoints').iterdir()),['epoch_0003','epoch_0004'])

    def test_failed_validation_preserves_last_good_checkpoint_without_final_success(self):
        calls=0
        def metric(*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls==2: raise ValueError('deliberate validation failure')
            return {'ndcg@2':.1,'recall@2':.1,'evaluated_users':2}
        out=self.root/'failed'
        with patch('src.models.recommender_training.evaluate',side_effect=metric):
            with self.assertRaisesRegex(ValueError,'deliberate'):self.train(out)
        self.assertFalse((out/'validation.json').exists())
        self.assertFalse((out/'weights.npz').exists())
        checkpoint=json.loads((out/'best_checkpoint.json').read_text(encoding='utf-8'))
        self.assertEqual(PretrainedRecommender.load(out/checkpoint['path']).model_name,'bpr')

    def test_invalid_validation_metric_is_never_saved_as_success(self):
        for index,value in enumerate((True,float('nan'),1.1)):
            out=self.root/f'invalid-metric-{index}'
            with patch('src.models.recommender_training.evaluate',return_value={'ndcg@2':value}):
                with self.assertRaisesRegex(ValueError,'Validation NDCG'):self.train(out)
            self.assertFalse((out/'best_checkpoint.json').exists())
            self.assertFalse((out/'validation.json').exists())

    def test_physical_gpu_provenance_resolves_visible_logical_index(self):
        from src.models.recommender_training import _runtime_provenance
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'7,3'}):
            self.assertEqual(_runtime_provenance('cuda:0',2,0,42)['physical_gpu_token'],'7')
            self.assertEqual(_runtime_provenance('cuda:1',2,0,42)['physical_gpu_token'],'3')

    def test_cli_trains_text_model_using_current_feature_cache(self):
        out=self.root/'cli'
        command=[sys.executable,'-B',str(ROOT/'scripts/train_recommender.py'),
                 '--model','text-bpr','--data',str(self.prepared),'--features',str(self.features),
                 '--out',str(out),'--device','cpu','--factors','4','--epochs','1',
                 '--patience','1','--batch-size','2','--k','2','--eval-max-users','0']
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads((out/'validation.json').read_text(encoding='utf-8'))['model'],'text-bpr')


if __name__=='__main__':unittest.main()
