"""End-to-end content building and validation selection on a fixed miniature split."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.contracts.exceptions import DataValidationError
from src.models._array.data import PreparedData, file_sha256
from src.models.content_features import build_content_sidecar, catalog_features
from src.models.hybrid import HybridRecommender, load_content_bundle, load_selected_weight
from src.models.hybrid_tuning import tune_content_weight


class HybridWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='hybrid_workflow_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prepared = self.root / 'prepared'
        self.base = self.root / 'bpr'
        self.base.mkdir()
        pairs = lambda rows: np.array(rows, dtype=np.int64).reshape(-1, 2)
        self.data = PreparedData(['alice', 'bob'], ['g0','g1','g2','g3','g4'],
            {'train': pairs([[0,0],[1,3]]), 'train_seen': pairs([[0,0],[0,1],[1,3]]),
             'validation': pairs([[0,2],[1,4]]),
             'validation_seen': pairs([[0,0],[0,1],[0,2],[1,3],[1,4]]),
             'test': pairs([[0,4],[1,2]])},
            {gid: {'title': gid, 'categories': [genre]}
             for gid,genre in zip(['g0','g1','g2','g3','g4'],['combat','puzzle','combat','puzzle','puzzle'])}, {})
        self.data.save(self.prepared)
        np.savez_compressed(self.base/'weights.npz', P=np.eye(2),
            R=np.array([[0.,3.],[0.,2.],[1.,3.],[4.,0.],[3.,1.]]),
            popularity=np.arange(5,dtype=float), train_seen=self.data.arrays['train_seen'])
        info = {'format_version':3, 'representation':'compact','model_type':'BPRMatrixFactorization',
            'config':{'factors':2},'user_ids':self.data.user_ids,'item_ids':self.data.item_ids,
            'catalog':self.data.catalog,'data_fingerprint':self.data.report['fingerprint'],
            'best_epoch':1,'history':[], 'weights_sha256':file_sha256(self.base/'weights.npz')}
        (self.base/'model_info.json').write_text(json.dumps(info),encoding='utf-8')
        self.content = self.root / 'content'

    def build(self):
        return build_content_sidecar(self.prepared,self.base,self.content)

    def test_content_profiles_use_positive_train_and_preserve_existing_artifacts(self):
        before = {p: p.read_bytes() for p in [self.base/'weights.npz', self.base/'model_info.json',
            self.prepared/'dataset.npz',self.prepared/'mappings.json']}
        self.build()
        bundle = load_content_bundle(self.content)
        np.testing.assert_array_equal(bundle.positive_pairs,self.data.arrays['train'])
        self.assertNotIn([0,1],bundle.positive_pairs.tolist())
        model = HybridRecommender.load(self.base,self.content,content_weight=1)
        self.assertEqual(model.recommend_games('alice',top_k=1)[0].game_id,'g2')
        for p,raw in before.items(): self.assertEqual(p.read_bytes(),raw)

    def test_validation_grid_is_reproducible_and_report_loads_for_serving(self):
        self.build()
        report=tune_content_weight(self.prepared,self.base,self.content,weights=[0,1],max_users=0,k=1)
        self.assertGreater(report['trials'][1]['ndcg@1'],report['trials'][0]['ndcg@1'])
        self.assertEqual(report['selected_content_weight'],1)
        self.assertEqual(report['selection_split'],'validation')
        path=self.root/'selection.json'
        path.write_text(json.dumps(report),encoding='utf-8')
        self.assertEqual(load_selected_weight(path,self.base,self.content),1)
        again=tune_content_weight(self.prepared,self.base,self.content,weights=[0,1],max_users=1,k=1,seed=42)
        other=tune_content_weight(self.prepared,self.base,self.content,weights=[0,1],max_users=1,k=1,seed=42)
        self.assertEqual(again['evaluated_user_indices_sha256'],other['evaluated_user_indices_sha256'])
        self.assertEqual(again['trials'],other['trials'])

    def test_metadata_ignores_ratings_counts_and_does_not_amplify_genre_aliases(self):
        baseline=catalog_features(self.data.catalog,self.data.item_ids)
        changed={gid:dict(row,rating=999,review_count=500,genres=row['categories'])
                 for gid,row in self.data.catalog.items()}
        np.testing.assert_array_equal(baseline,catalog_features(changed,self.data.item_ids))

    def test_mismatched_mapping_and_existing_outputs_are_rejected(self):
        self.build()
        with self.assertRaises(DataValidationError): self.build()
        path=self.base/'model_info.json'
        info=json.loads(path.read_text(encoding='utf-8'))
        info['item_ids']=list(reversed(info['item_ids']))
        path.write_text(json.dumps(info),encoding='utf-8')
        with self.assertRaisesRegex(DataValidationError,'mapping'):
            build_content_sidecar(self.prepared,self.base,self.root/'other-content')

    def test_review_cache_is_checked_against_train_text_and_combined_with_catalog(self):
        source=self.prepared/'train_reviews.jsonl'
        source.write_text(json.dumps({'user_idx':0,'item_idx':0,'text':'great combat'})+'\n',encoding='utf-8')
        self.data.report['text']={'sha256':file_sha256(source)}
        self.data.save(self.prepared)
        feature_dir=self.root/'features'
        feature_dir.mkdir()
        np.savez_compressed(feature_dir/'features.npz',X=np.eye(5,dtype=np.float32),review_counts=np.ones(5,dtype=np.int64))
        fi={'format_version':1,'data_fingerprint':self.data.report['fingerprint'],
            'train_reviews_sha256':file_sha256(source),'features_sha256':file_sha256(feature_dir/'features.npz'),
            'dimension':5,'n_items':5,'reviews_encoded':5}
        (feature_dir/'feature_info.json').write_text(json.dumps(fi),encoding='utf-8')
        result=build_content_sidecar(self.prepared,self.base,self.content,features_dir=feature_dir)
        self.assertEqual(result['dimension'],1029)
        source.write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'review text changed'):
            build_content_sidecar(self.prepared,self.base,self.root/'changed',features_dir=feature_dir)

    def test_review_blend_keeps_available_content_at_endpoints(self):
        from unittest.mock import patch
        reviews=np.zeros((5,3),dtype=np.float32)
        reviews[0,0]=1
        with patch('src.models.content_features.load_text_features',return_value=(reviews,{})):
            build_content_sidecar(self.prepared,self.base,self.content,features_dir='injected',review_weight=1)
        values=load_content_bundle(self.content).features
        self.assertGreater(np.linalg.norm(values[1]),0)  # Metadata survives missing reviews.
        self.assertEqual(float(np.linalg.norm(values[0,:1024])),0)  # Both present: requested endpoint.

    def test_cli_build_then_tune_then_recommend(self):
        repo=Path(__file__).resolve().parents[1]
        def run(script,*args):
            p=subprocess.run([sys.executable,'-B',str(repo/'scripts'/script),*map(str,args)],
                             cwd=repo,capture_output=True,text=True,check=True)
            return json.loads(p.stdout)
        run('build_hybrid.py','--data',self.prepared,'--model-dir',self.base,'--out',self.content)
        report=self.root/'selection.json'
        result=run('tune_hybrid.py','--data',self.prepared,'--model-dir',self.base,
            '--content-dir',self.content,'--out',report,'--weights',0,1,'--k',1,'--max-users',0)
        self.assertEqual(result['selected_content_weight'],1)
        rows=run('recommend.py','--model','hybrid','--model-dir',self.base,
            '--content-dir',self.content,'--selection',report,'--user','alice','--k',1)
        self.assertEqual(rows[0]['game_id'],'g2')


if __name__=='__main__': unittest.main()
