"""Independent graph/gradient checks and small CPU LightGCN training regressions."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from src.models._array.lightgcn import (
    LightGCNRecommender, _NegativeSampler, _normalized_graph, _propagate, _backward_group,
)

HAS_TORCH = importlib.util.find_spec('torch') is not None


class LightGCNInputTests(unittest.TestCase):
    def test_hyperparameters_reject_invalid_values(self):
        for kwargs in ({'factors':0},{'layers':-1},{'layers':True},{'learning_rate':True},
                       {'learning_rate':0},{'reg':-1},{'reg':float('nan')},
                       {'epochs':0},{'seed':-1},{'seed':True},{'patience':0},
                       {'graph_updates_per_epoch':0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LightGCNRecommender(**kwargs)

    def test_sampler_maps_uniform_complement_ranks_without_rejection(self):
        observed=np.array([[0,0],[0,1],[0,3],[1,0],[1,1],[1,2],[1,3],[2,2]],dtype=np.int64)
        sampler=_NegativeSampler(observed,3,5)
        users=np.array([0,0,1,2,2,2,2],dtype=np.int64)
        class Ranks:
            def integers(self,low,high,dtype):
                np.testing.assert_array_equal(high,[2,2,1,4,4,4,4])
                return np.array([0,1,0,0,1,2,3],dtype=dtype)
        negatives=sampler.sample(users,Ranks())
        np.testing.assert_array_equal(negatives,[2,4,4,0,1,3,4])
        blocked=set(map(tuple,observed))
        self.assertTrue(all((int(u),int(i)) not in blocked for u,i in zip(users,negatives)))
        a=sampler.sample(np.repeat([0,1,2],100),np.random.default_rng(42))
        b=sampler.sample(np.repeat([0,1,2],100),np.random.default_rng(42))
        np.testing.assert_array_equal(a,b)

    def test_missing_observed_positive_and_saturated_training_fail_before_fit(self):
        model=LightGCNRecommender(epochs=1)
        with self.assertRaisesRegex(ValueError,'include every positive'):
            model.fit(np.array([[0,0]]),1,2,observed=np.array([[0,1]]))
        with self.assertRaisesRegex(ValueError,'No valid BPR triples'):
            model.fit(np.array([[0,0],[0,1]]),1,2)
        with self.assertRaises(RuntimeError): model.score_all(0)

    def test_noninteger_or_outside_pairs_are_rejected(self):
        for pairs in (np.array([[0.,0.]]),np.array([[1,0]]),np.array([[0,-1]])):
            with self.subTest(pairs=pairs),self.assertRaises(ValueError):
                LightGCNRecommender().fit(pairs,1,2)


@unittest.skipUnless(HAS_TORCH,'Install the train extra to exercise LightGCN training')
class LightGCNMathTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch
        self.pairs=np.array([[0,0],[0,1],[1,1]],dtype=np.int64)
        raw=np.zeros((5,5),dtype=np.float64)
        for user,item in self.pairs:
            raw[user,2+item]=raw[2+item,user]=1
        degree=raw.sum(axis=1)
        inverse=np.zeros_like(degree)
        inverse[degree>0]=1/np.sqrt(degree[degree>0])
        self.dense=inverse[:,None]*raw*inverse[None,:]

    def test_sparse_graph_and_propagation_match_independent_dense_reference(self):
        torch=self.torch
        graph=_normalized_graph(self.pairs,2,3)
        self.assertTrue(graph.is_sparse)
        self.assertEqual(graph._nnz(),6)
        np.testing.assert_allclose(graph.to_dense().numpy(),self.dense,rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(np.diag(graph.to_dense().numpy()),np.zeros(5))
        ego=np.arange(15,dtype=np.float32).reshape(5,3)/10
        expected=(ego+self.dense@ego+self.dense@self.dense@ego)/3
        result=_propagate(torch.tensor(ego),graph,2).numpy()
        np.testing.assert_allclose(result,expected,rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(_propagate(torch.tensor(ego),graph,0).numpy(),ego)
        # The last item is isolated: only the ego layer contributes.
        np.testing.assert_allclose(result[-1],ego[-1]/3,rtol=1e-7)

    def test_group_gradient_matches_full_dense_autograd_at_every_microbatch_size(self):
        torch=self.torch
        import torch.nn.functional as F
        initial=np.arange(15,dtype=np.float64).reshape(5,3)/17-.3
        triples=np.array([[0,0,2],[0,1,2],[1,1,0],[1,1,2]],dtype=np.int64)
        graph=_normalized_graph(self.pairs,2,3).to(dtype=torch.float64)
        dense=graph.to_dense()
        ref=torch.tensor(initial,requires_grad=True)
        layer=ref
        all_layers=[layer]
        for _ in range(2):
            layer=dense@layer
            all_layers.append(layer)
        final=torch.stack(all_layers).mean(dim=0)
        u=torch.tensor(triples[:,0]);p=2+torch.tensor(triples[:,1]);n=2+torch.tensor(triples[:,2])
        reg=.07
        loss=F.softplus(-(final[u]*(final[p]-final[n])).sum(dim=1)).mean()
        loss=loss+reg*.5*(ref[u].square().sum(1)+ref[p].square().sum(1)+ref[n].square().sum(1)).mean()
        loss.backward()
        for batch_size in (1,2,3,99):
            with self.subTest(batch_size=batch_size):
                ego=torch.tensor(initial,requires_grad=True)
                actual=_backward_group(ego,graph,2,triples,n_users=2,reg=reg,batch_size=batch_size)
                self.assertAlmostEqual(actual,float(loss.detach()),places=12)
                np.testing.assert_allclose(ego.grad.numpy(),ref.grad.numpy(),rtol=1e-10,atol=1e-12)

    def test_zero_layers_produce_the_standard_mf_bpr_ego_gradient(self):
        torch=self.torch
        initial=np.arange(10,dtype=np.float64).reshape(5,2)/13
        graph=_normalized_graph(self.pairs,2,3).to(dtype=torch.float64)
        ego=torch.tensor(initial,requires_grad=True)
        triples=np.array([[0,0,2]],dtype=np.int64)
        value=_backward_group(ego,graph,0,triples,n_users=2,reg=.02,batch_size=1)
        p,qi,qj=initial[0],initial[2],initial[4]
        delta=p@(qi-qj); sigmoid=1/(1+np.exp(delta))
        expected=np.zeros_like(initial)
        expected[0]=-sigmoid*(qi-qj)+.02*p
        expected[2]=-sigmoid*p+.02*qi
        expected[4]=sigmoid*p+.02*qj
        expected_loss=np.logaddexp(0,-delta)+.01*(p@p+qi@qi+qj@qj)
        self.assertAlmostEqual(value,expected_loss,places=12)
        np.testing.assert_allclose(ego.grad.numpy(),expected,rtol=1e-10,atol=1e-12)


@unittest.skipUnless(HAS_TORCH,'Install the train extra to exercise LightGCN training')
class LightGCNTrainingTests(unittest.TestCase):
    def setUp(self):
        self.pairs=np.array([[0,0],[0,1],[1,1],[1,2]],dtype=np.int64)
        self.observed=np.array([[0,0],[0,1],[0,2],[1,0],[1,1],[1,2]],dtype=np.int64)

    def model(self,**kwargs):
        args=dict(factors=3,layers=2,epochs=3,patience=2,graph_updates_per_epoch=2)
        args.update(kwargs)
        return LightGCNRecommender(**args)

    def test_small_cpu_training_and_scoring_are_reproducible(self):
        a=self.model().fit(self.pairs,3,4,observed=self.observed,batch_size=1)
        b=self.model().fit(self.pairs,3,4,observed=self.observed,batch_size=99)
        self.assertEqual(a.P.dtype,np.float32)
        self.assertEqual(a.Q.dtype,np.float32)
        self.assertEqual(a.P.shape,(3,3)); self.assertEqual(a.Q.shape,(4,3))
        self.assertTrue(np.isfinite(a.score_all(2)).all())
        np.testing.assert_allclose(a.P,b.P,rtol=2e-6,atol=1e-7)
        np.testing.assert_allclose(a.Q,b.Q,rtol=2e-6,atol=1e-7)
        self.assertAlmostEqual(a.score(0,3),float(a.P[0]@a.Q[3]),places=7)
        self.assertEqual(a.best_epoch,3)
        self.assertEqual(a.training_info['graph_positive_pairs'],len(self.pairs))
        self.assertEqual(a.training_info['observed_train_pairs'],len(self.observed))
        self.assertIn('not per microbatch',a.training_info['optimizer_schedule'])
        self.assertEqual(a.training_info['actual_graph_updates_per_epoch'],2)
        self.assertTrue(all(row['training_examples']==len(self.pairs) for row in a.history))

    def test_validation_checkpoint_restores_the_best_propagated_vectors(self):
        snapshots=[]
        def score(candidate):
            snapshots.append((candidate.P.copy(),candidate.Q.copy()))
            self.assertTrue(np.isfinite(candidate.score_all(0)).all())
            return 4-len(snapshots)
        model=self.model(epochs=10).fit(self.pairs,2,4,observed=self.observed,
                                        validation_score=score,batch_size=2)
        self.assertEqual(model.best_epoch,1)
        self.assertEqual(len(model.history),3)
        np.testing.assert_array_equal(model.P,snapshots[0][0])
        np.testing.assert_array_equal(model.Q,snapshots[0][1])

    def test_callback_failure_and_invalid_metric_invalidate_previous_fit(self):
        model=self.model(epochs=1).fit(self.pairs,2,4,observed=self.observed)
        def fail(candidate): raise LookupError('callback failed')
        with self.assertRaisesRegex(LookupError,'callback failed'):
            model.fit(self.pairs,2,4,observed=self.observed,validation_score=fail)
        with self.assertRaises(RuntimeError): model.score_all(0)
        for value in (True,float('nan'),float('inf'),'1'):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'finite real scalar'):
                model.fit(self.pairs,2,4,observed=self.observed,validation_score=lambda _:value)
            self.assertFalse(model._is_fitted)

    def test_saturated_users_are_skipped_for_triples_but_kept_in_graph(self):
        pairs=np.array([[0,0],[0,1],[1,0],[1,0]],dtype=np.int64)
        model=self.model(epochs=1).fit(pairs,2,2,batch_size=2)
        self.assertEqual(model.skipped_pairs,2)
        self.assertEqual(model.training_info['graph_positive_pairs'],3)
        self.assertEqual(model.training_info['graph_directed_edges'],6)
        self.assertEqual(model.training_info['eligible_training_pairs'],1)
        self.assertEqual(model.history[0]['training_examples'],1)

    def test_unavailable_cuda_does_not_silently_train_on_cpu(self):
        with patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'CUDA GPU is unavailable'):
                self.model(epochs=1).fit(self.pairs,2,4,observed=self.observed,device='cuda:0')
        with self.assertRaises(RuntimeError):
            self.model().score_all(0)


if __name__=='__main__': unittest.main()
