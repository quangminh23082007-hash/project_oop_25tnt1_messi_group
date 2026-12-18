"""Frozen-split audit and actual CPU train/export/serve workflow for LightGCN."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.contracts.exceptions import ConfigurationError,DataValidationError
from src.models._array.data import PreparedData,file_sha256
from src.models.lightgcn_training import audit_prepared,train_lightgcn
from src.models.pretrained import PretrainedRecommender

try:
    import torch
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]


class _LightGCNFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='lightgcn_workflow_')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.prepared=self.root/'prepared'
        pair=lambda x:np.array(x,dtype=np.int64).reshape(-1,2)
        self.data=PreparedData(['alice','bob'],[f'g{i}' for i in range(5)],
            {'train':pair([[0,0],[0,1],[1,2],[1,3]]),
             'train_seen':pair([[0,0],[0,1],[0,4],[1,2],[1,3]]),
             'validation':pair([[0,2],[1,4]]),
             'validation_seen':pair([[0,0],[0,1],[0,2],[0,4],[1,2],[1,3],[1,4]]),
             'test':pair([[0,3],[1,0]])},
            {f'g{i}':{'title':f'Game {i}'} for i in range(5)},
            {'config':{'split':'random','train_fraction':.7,'validation_fraction':.15,'seed':42}})
        self.data.save(self.prepared)

class LightGCNDataAuditTests(_LightGCNFixture):
    def test_audit_graph_excludes_negative_and_holdout_edges(self):
        audit=audit_prepared(self.data,4)
        self.assertEqual(audit['graph_directed_edges'],8)
        self.assertEqual(audit['train_positive_pairs'],4)
        self.assertEqual(audit['train_explicit_negative_pairs'],1)
        self.assertFalse(audit['review_text_required'])
        self.assertEqual(audit['data_fingerprint'],self.data.report['fingerprint'])

    def test_audit_rejects_holdout_leakage_and_duplicate_pairs(self):
        self.data.arrays['validation']=np.array([[0,0]],dtype=np.int64)
        with self.assertRaisesRegex(DataValidationError,'overlaps'): audit_prepared(self.data)
        self.data.arrays['train']=np.array([[0,0],[0,0]],dtype=np.int64)
        with self.assertRaisesRegex(DataValidationError,'duplicate'): audit_prepared(self.data)

    def test_cli_audit_needs_no_review_file_or_model_weights(self):
        result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/train_lightgcn.py'),
            '--data',str(self.prepared),'--audit-only'],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout)['graph_directed_edges'],8)


@unittest.skipIf(torch is None,'Install train extra for CPU LightGCN fitting')
class LightGCNTrainingWorkflowTests(_LightGCNFixture):
    def train(self,out,**overrides):
        options=dict(device='cpu',factors=4,layers=1,epochs=3,patience=3,
                     graph_updates_per_epoch=2,batch_size=2,k=2,eval_max_users=0,seed=42)
        options.update(overrides)
        return train_lightgcn(self.prepared,out,**options)

    def test_train_best_checkpoints_export_and_cpu_recommendation(self):
        before={p:p.read_bytes() for p in self.prepared.iterdir()}
        out=self.root/'run'
        report=self.train(out)
        self.assertEqual(report['model'],'lightgcn')
        self.assertEqual(report['selection_split'],'validation')
        self.assertEqual(report['training_info']['graph_positive_pairs'],4)
        self.assertEqual(report['validation']['evaluated_users'],2)
        self.assertEqual(report['validation']['candidate_catalog_size'],5)
        self.assertTrue((out/'best_checkpoint.json').is_file())
        checkpoints=list((out/'checkpoints').iterdir())
        self.assertTrue(1<=len(checkpoints)<=2)
        self.assertEqual(file_sha256(out/'weights.npz'),file_sha256(out/'cpu/weights.npz'))
        model=PretrainedRecommender.load(out/'cpu')
        self.assertEqual(model.model_name,'lightgcn')
        self.assertTrue(all(r.game_id not in {'g0','g1','g4'} for r in model.recommend_games('alice')))
        self.assertTrue(all(r.model_name=='Popularity' and r.is_fallback for r in model.recommend_games('app:new')))
        checkpoint=json.loads((out/'best_checkpoint.json').read_text(encoding='utf-8'))
        self.assertEqual(checkpoint['best_epoch'],report['best_epoch'])
        self.assertEqual(PretrainedRecommender.load(out/checkpoint['path']).model_name,'lightgcn')
        for p,b in before.items():self.assertEqual(p.read_bytes(),b)
        with self.assertRaises(ConfigurationError):self.train(out)

    def test_existing_content_workflow_accepts_lightgcn_and_requires_new_selection(self):
        from src.models.content_features import build_content_sidecar
        from src.models.hybrid_tuning import tune_content_weight
        from src.models.hybrid import HybridRecommender
        out=self.root/'graph-content'; self.train(out,epochs=1)
        content=self.root/'content'
        build_content_sidecar(self.prepared,out/'cpu',content)
        report=tune_content_weight(self.prepared,out/'cpu',content,weights=[0,.5],k=2,max_users=0)
        model=HybridRecommender.load(out/'cpu',content,content_weight=report['selected_content_weight'])
        self.assertEqual(model._base_model_name,'lightgcn')
        self.assertEqual(report['data_fingerprint'],self.data.report['fingerprint'])

    def test_original_bpr_comparison_uses_same_validation_cohort(self):
        from src.models._array.matrix_factorization import BPRMatrixFactorization
        from src.models._array.popularity import PopularityRecommender
        from src.models._array.service import save_bundle
        bpr=BPRMatrixFactorization(factors=4,epochs=1,seed=42)
        bpr.fit(self.data.arrays['train'],2,5,observed=self.data.arrays['train_seen'])
        pop=PopularityRecommender().fit(self.data.arrays['train'],2,5)
        baseline=self.root/'bpr'; save_bundle(baseline,bpr,pop,self.data,compact=True)
        original_hash=file_sha256(baseline/'weights.npz')
        report=self.train(self.root/'with-baseline',compare_bpr=baseline)
        for field in ('evaluated_users','eligible_users','candidate_catalog_size','candidate_policy'):
            self.assertEqual(report['validation'][field],report['bpr_validation'][field])
        self.assertEqual(file_sha256(baseline/'weights.npz'),original_hash)

    def test_keeps_only_two_completed_best_checkpoints(self):
        calls=iter([.1,.2,.3,.4,.4,.4])
        def metric(model,*a,**kw):
            value=next(calls)
            return {'ndcg@2':value,'recall@2':value,'evaluated_users':2,
                    'eligible_users':2,'candidate_catalog_size':5,'candidate_policy':'all train items minus observed history'}
        with patch('src.models.lightgcn_training.evaluate',side_effect=metric):
            report=self.train(self.root/'checkpoints',epochs=4,patience=10)
        self.assertEqual(report['best_epoch'],4)
        self.assertEqual(sorted(p.name for p in (self.root/'checkpoints/checkpoints').iterdir()),
                         ['epoch_0003','epoch_0004'])

    def test_training_cli_and_generic_evaluator_roundtrip(self):
        out=self.root/'cli'
        args=[sys.executable,'-B',str(ROOT/'scripts/train_lightgcn.py'),'--data',str(self.prepared),
              '--out',str(out),'--device','cpu','--factors','4','--layers','1','--epochs','1',
              '--patience','1','--graph-updates-per-epoch','1','--batch-size','2','--k','2','--eval-max-users','0']
        result=subprocess.run(args,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        ev=subprocess.run([sys.executable,'-B','-m','src','evaluate','--data',str(self.prepared),
            '--model',str(out/'cpu'),'--split','validation','--k','2'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(ev.returncode,0,ev.stderr)
        self.assertEqual(json.loads(ev.stdout)['model']['evaluated_users'],2)


if __name__=='__main__':unittest.main()
