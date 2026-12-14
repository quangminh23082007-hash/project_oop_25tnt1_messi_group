"""Failed array-engine fits must never leave partial checkpoints scoreable."""
import importlib.util
import inspect
import unittest

import numpy as np

from src.models._array.matrix_factorization import BPRMatrixFactorization
from src.models._array.text_bpr import TextBPRMatrixFactorization
from src.models._array.torch_training import fit_torch


class EngineLifecycleTests(unittest.TestCase):
    backend = 'numpy'

    def models(self):
        return [BPRMatrixFactorization(factors=2, epochs=2, seed=7),
                TextBPRMatrixFactorization(factors=2, epochs=2, seed=7)]

    def fit(self, model, **kwargs):
        pairs = np.array([[0, 0], [1, 1]], dtype=np.int64)
        options = dict(validation_score=None, verbose=False)
        options.update(kwargs)
        if isinstance(model, TextBPRMatrixFactorization):
            options.setdefault('item_features', np.array([[1., 0.], [0., 1.], [0., 0.]]))
        if self.backend == 'torch':
            return fit_torch(model, pairs, 2, 3, device='cpu', batch_size=2, **options)
        if self.backend == 'lightgcn':
            options.update(device='cpu', batch_size=2)
        return model.fit(pairs, 2, 3, **options)

    def assert_unavailable(self, model):
        self.assertFalse(model._is_fitted)
        with self.assertRaisesRegex(RuntimeError, 'fit'):
            model.score_all(0)
        with self.assertRaisesRegex(RuntimeError, 'fit'):
            model.score(0, 0)
        if isinstance(model, TextBPRMatrixFactorization):
            self.assertIsNone(model._effective_items)

    def test_callback_exception_and_interrupt_invalidate_fresh_fit_and_refit(self):
        for model in self.models():
            for refit in (False, True):
                for error_type in (RuntimeError, KeyboardInterrupt):
                    with self.subTest(model=type(model).__name__, refit=refit, error=error_type.__name__):
                        if refit:
                            self.fit(model)
                            model.score_all(0)  # Also populate the TextBPR projection cache.
                        error = error_type('validation stopped')
                        scored = []
                        def fail(current):
                            self.assertIs(current, model)
                            scored.append(current.score_all(0))
                            raise error
                        with self.assertRaises(error_type) as caught:
                            self.fit(model, validation_score=fail)
                        self.assertIs(caught.exception, error)
                        self.assertEqual(len(scored), 1)
                        self.assertTrue(np.isfinite(scored[0]).all())
                        self.assert_unavailable(model)

    def test_nonfinite_validation_invalidates_current_weights(self):
        for model in self.models():
            for value in (float('nan'), float('inf')):
                with self.subTest(model=type(model).__name__, value=value):
                    self.fit(model)
                    with self.assertRaisesRegex(ValueError, 'finite'):
                        self.fit(model, validation_score=lambda current: value)
                    self.assert_unavailable(model)

    def test_success_restores_best_epoch_and_failed_fit_can_be_retried(self):
        for model in self.models():
            with self.subTest(model=type(model).__name__):
                snapshots = []
                def validate(current):
                    current.score_all(0)
                    snapshots.append({name: getattr(current, name).copy()
                                      for name in current.parameter_names})
                    return 1. if len(snapshots) == 1 else 0.
                self.assertIs(self.fit(model, validation_score=validate), model)
                self.assertEqual(model.best_epoch, 1)
                self.assertEqual(len(snapshots), 2)
                for name, value in snapshots[0].items():
                    np.testing.assert_allclose(getattr(model, name), value, rtol=1e-6, atol=1e-7)
                successful_scores = model.score_all(0).copy()
                def stopped(current):
                    raise RuntimeError('stopped')
                with self.assertRaisesRegex(RuntimeError, 'stopped'):
                    self.fit(model, validation_score=stopped)
                self.assert_unavailable(model)
                snapshots.clear()
                self.fit(model, validation_score=validate)
                np.testing.assert_array_equal(model.score_all(0), successful_scores)

    def test_invalid_refit_input_invalidates_previous_success(self):
        for model in self.models():
            with self.subTest(model=type(model).__name__):
                self.fit(model)
                model.score_all(0)
                options = dict(verbose=False)
                if isinstance(model, TextBPRMatrixFactorization):
                    options['item_features'] = np.array([[1., 0.], [0., 1.], [0., 0.]])
                if self.backend == 'torch':
                    call = lambda: fit_torch(model, np.empty((0, 2), dtype=np.int64), 2, 3,
                                             device='cpu', **options)
                else:
                    call = lambda: model.fit(np.empty((0, 2), dtype=np.int64), 2, 3, **options)
                with self.assertRaises(ValueError):
                    call()
                self.assert_unavailable(model)

    def test_text_feature_error_clears_cache_before_delegated_fit(self):
        for model in self.models():
            if not isinstance(model, TextBPRMatrixFactorization):
                continue
            self.fit(model)
            model.score_all(0)
            self.assertIsNotNone(model._effective_items)
            with self.assertRaisesRegex(ValueError, 'shape'):
                self.fit(model, item_features=np.ones((2, 2)))
            self.assert_unavailable(model)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch training dependency unavailable')
class TorchEngineLifecycleTests(EngineLifecycleTests):
    backend = 'torch'

    def test_invalid_model_keeps_type_error(self):
        with self.assertRaisesRegex(TypeError, 'requires'):
            fit_torch(object(), np.array([[0, 0]]), 1, 2, device='cpu')


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch training dependency unavailable')
class LightGCNEngineLifecycleTests(EngineLifecycleTests):
    backend = 'lightgcn'

    def models(self):
        from src.models._array.lightgcn import LightGCNRecommender
        return [LightGCNRecommender(factors=2, layers=1, epochs=2, seed=7,
                                    graph_updates_per_epoch=1)]


class LifecycleAPICompatibilityTests(unittest.TestCase):
    def test_wrapped_functions_keep_signatures_and_names(self):
        for function in (BPRMatrixFactorization.fit, TextBPRMatrixFactorization.fit, fit_torch):
            with self.subTest(function=function.__qualname__):
                self.assertEqual(inspect.signature(function), inspect.signature(function.__wrapped__))
                self.assertEqual(function.__name__, function.__wrapped__.__name__)
                self.assertEqual(inspect.signature(function).parameters['validation_score'].kind,
                                 inspect.Parameter.KEYWORD_ONLY)


if __name__ == '__main__':
    unittest.main()
