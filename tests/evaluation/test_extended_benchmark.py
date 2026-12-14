"""Extended benchmark configuration and integration tests.

Small synthetic datasets and predefined checkpoint factors exercise the real
legacy loaders and Cornac MostPop. Their metrics are not project benchmark
results. Integration tests need Cornac from requirements-evaluation.txt.
"""
import copy
import csv
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from hashlib import sha256
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from benchmarks import run_extended as runner
from tests.evaluation.helpers import make_legacy_fixture
from src.contracts.exceptions import ConfigurationError, DataValidationError, TrainingError
from src.contracts.extensions import ModelCapabilities


REPO = Path(__file__).resolve().parents[2]
CORNAC_AVAILABLE = find_spec('cornac') is not None
BAD = (ConfigurationError, DataValidationError)
PAYLOAD_KEYS = {
    'summary', 'per_user', 'skipped_users', 'run_config',
    'score_summary', 'score_per_user', 'cohorts', 'result_manifest',
}


class ExtendedBenchmarkFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.revision = subprocess.check_output(
                ['git', '--no-optional-locks', '-C', str(REPO), 'rev-parse', 'HEAD'],
                text=True, stderr=subprocess.DEVNULL, timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            # A declared fixture revision also lets these tests run from a
            # source ZIP. This constant describes test output, not a real run.
            cls.revision = '1' * 40

    def setUp(self):
        temporary_parent = Path(tempfile.gettempdir())
        if os.name == 'nt' and len(str(temporary_parent)) > 100:
            # App-contained Windows TEMP paths can exceed MAX_PATH once the
            # timestamped run and staging names are appended. Use a short,
            # owned temporary sibling of the checkout in that environment.
            temporary_parent = REPO.parent
        temporary = tempfile.TemporaryDirectory(prefix='eb_', dir=temporary_parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = make_legacy_fixture(self.root)
        self.output = self.root / 'results'
        self.path = self.root / 'config.json'
        self.config = {
            'schema_version': 'benchmark_config/2.0', 'run_name': 'tiny_extended_fixture',
            'data': {'kind': 'legacy_prepared', 'path': str(self.fixture['prepared_dir'])},
            'models': [
                {'model_id': kind, 'display_name': name, 'config_version': '1',
                 'mode': 'pretrained', 'parameters': {}, 'artifact_path': str(self.fixture['bundles'][kind])}
                for kind, name in (('bpr', 'BPR'), ('text_bpr', 'TextBPR'))
            ] + [{
                'model_id': 'cornac_most_pop', 'display_name': 'CornacMostPop',
                'config_version': '1', 'mode': 'train',
                'parameters': {'random_seed': 42}, 'artifact_path': None,
            }],
            'protocol': {
                'ks': [1, 3], 'ranking_metrics': ['recall', 'ndcg', 'precision'],
                'score_metrics': ['auc'], 'history_policy': 'train_validation',
                'candidate_policy': 'full_train_catalog_minus_history',
                'auc_negative_policy': 'catalog_complement',
                'empty_ground_truth_policy': 'skip', 'cold_start_policy': 'skip',
            },
            'evaluation': {'split': 'test', 'max_users': 0, 'user_selection_seed': 42,
                           'cohort_boundaries': [3]},
            'output_root': str(self.output),
        }
        root_patch = patch.object(runner, 'ROOT', REPO)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def write_config(self, config=None):
        self.path.write_text(json.dumps(self.config if config is None else config), encoding='utf-8')
        return self.path

    def run_fixture(self, config=None, **overrides):
        return runner.run_extended(
            self.write_config(config), producer_revision=self.revision, **overrides)

    def csv(self, path):
        with Path(path).open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            return tuple(reader.fieldnames or ()), list(reader)

    def assert_no_completed_results(self):
        if self.output.exists():
            self.assertEqual(list(self.output.rglob('result_manifest.json')), [])

    def schema21(self):
        config = copy.deepcopy(self.config)
        models = config.pop('models')
        config['schema_version'] = 'benchmark_config/2.1'
        config['variants'] = [
            {'variant_id': f'fixture_{index}', 'model': model,
             'feature_build': None, 'feature_artifact_path': None}
            for index, model in enumerate(models)
        ]
        return config

    def checkpoint(self, kind):
        folder = self.fixture['bundles'][kind]
        with np.load(folder / 'weights.npz', allow_pickle=False) as archive:
            weights = {name: archive[name].copy() for name in archive.files}
        return weights, json.loads((folder / 'model_info.json').read_text(encoding='utf-8'))

    def rewrite_checkpoint(self, kind, weights, info):
        folder = self.fixture['bundles'][kind]
        if isinstance(weights, bytes):
            (folder / 'weights.npz').write_bytes(weights)
        else:
            np.savez_compressed(folder / 'weights.npz', **weights)
        info = copy.deepcopy(info)
        info['weights_sha256'] = sha256((folder / 'weights.npz').read_bytes()).hexdigest()
        (folder / 'model_info.json').write_text(json.dumps(info), encoding='utf-8')

    @staticmethod
    def full_checkpoint(kind, weights, info):
        weights, info = copy.deepcopy(weights), copy.deepcopy(info)
        weights['Q'] = weights.pop('R')
        if kind == 'text_bpr':
            weights['X'] = np.eye(len(weights['Q']))
            weights['W'] = np.zeros((weights['P'].shape[1], weights['X'].shape[1]))
        info['representation'] = 'full'
        return weights, info


class ExtendedConfigTests(ExtendedBenchmarkFixture):
    def test_schema20_normalizes_to_frozen_plan_and_resolves_paths_from_root(self):
        config = copy.deepcopy(self.config)
        config['output_root'] = 'results/relative_extended_fixture'
        plan = runner.load_config(self.write_config(config))
        self.assertEqual(plan.output_root, (REPO / config['output_root']).resolve())
        self.assertEqual(plan.data_kind, 'legacy_prepared')
        self.assertIsInstance(plan.variants, tuple)
        self.assertEqual(len({variant.variant_id for variant in plan.variants}), 3)
        self.assertEqual(tuple(variant.model.display_name for variant in plan.variants),
                         ('BPR', 'TextBPR', 'CornacMostPop'))
        self.assertEqual(plan.protocol.ks, (1, 3))
        self.assertEqual((plan.split, plan.max_users, plan.user_selection_seed), ('test', 0, 42))
        self.assertEqual(plan.cohort_spec.boundaries, (3,))
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            plan.split = 'validation'

    def test_unknown_schema_and_keys_fail_before_loading_source(self):
        changes = (
            {'schema_version': 'benchmark_config/99'}, {'unexpected_key': True},
            {'data': {'kind': 'legacy_prepared', 'path': str(self.fixture['prepared_dir']), 'unexpected': 1}},
        )
        for change in changes:
            config = copy.deepcopy(self.config)
            config.update(change)
            with self.subTest(change=change), patch.object(runner, 'load_benchmark_source') as load:
                with self.assertRaises(BAD):
                    self.run_fixture(config)
                load.assert_not_called()
            self.assert_no_completed_results()

    def test_unknown_model_modes_and_parameters_do_not_start_fit(self):
        for key, value in (('model_id', 'not_registered'), ('mode', 'unknown_mode'),
                           ('parameters', {'factors': 999})):
            config = copy.deepcopy(self.config)
            config['models'][0][key] = value
            with self.subTest(key=key), patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
                with self.assertRaises(BAD):
                    self.run_fixture(config)
                fit.assert_not_called()
            self.assert_no_completed_results()

    def test_missing_full_scoring_capability_fails_before_any_model_fit(self):
        capabilities = ModelCapabilities(True, False, True, False, False)
        with patch.object(runner, 'preflight_benchmark_provider', return_value=capabilities):
            with patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
                with patch('benchmarks.legacy_adapter.SavedModelRanker.load') as load:
                    with self.assertRaises(BAD):
                        self.run_fixture()
                    fit.assert_not_called()
                    load.assert_not_called()
        self.assert_no_completed_results()

    def test_invalid_history_and_metric_policies_are_not_repaired_by_override(self):
        for key, value in (
            ('history_policy', 'train_only'), ('candidate_policy', 'sampled_candidates'),
            ('auc_negative_policy', 'sampled_negatives'), ('score_metrics', ['auc_at_3']),
            ('ranking_metrics', ['unknown_metric']), ('cold_start_policy', 'fallback'),
        ):
            config = copy.deepcopy(self.config)
            config['protocol'][key] = value
            with self.subTest(key=key), self.assertRaises(BAD):
                runner.load_config(self.write_config(config), split='validation')

    def test_missing_native_integration_or_manifest_fails_without_legacy_fallback(self):
        config = copy.deepcopy(self.config)
        config['data'] = {'kind': 'native_bundle', 'path': str(self.root / 'missing_manifest.json')}
        with patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
            with self.assertRaises((ConfigurationError, DataValidationError, FileNotFoundError, ImportError)):
                self.run_fixture(config)
            fit.assert_not_called()
        self.assert_no_completed_results()

    def test_schema21_rejects_duplicate_ids_names_and_models_variants_mixture(self):
        variants = []
        duplicate_ids = self.schema21()
        duplicate_ids['variants'][1]['variant_id'] = duplicate_ids['variants'][0]['variant_id']
        variants.append(duplicate_ids)
        duplicate_names = self.schema21()
        duplicate_names['variants'][1]['model']['display_name'] = duplicate_names['variants'][0]['model']['display_name']
        variants.append(duplicate_names)
        mixed = self.schema21()
        mixed['models'] = copy.deepcopy(self.config['models'])
        variants.append(mixed)
        for config in variants:
            with self.subTest(config=config), self.assertRaises(BAD):
                runner.load_config(self.write_config(config))
        self.assert_no_completed_results()

    def test_progress_throttles_intermediate_updates_but_prints_start_and_end(self):
        now, lines = [0.], []
        callback = runner.make_progress_reporter(
            'TimedFixture', interval_seconds=10., clock=lambda: now[0], emit=lines.append)
        callback(0, 10)
        now[0] = 1.
        callback(1, 10)
        now[0] = 9.9
        callback(5, 10)
        now[0] = 10.
        callback(6, 10)
        now[0] = 11.
        callback(10, 10)
        self.assertEqual(len(lines), 3)
        self.assertTrue(all('TimedFixture' in line for line in lines))
        self.assertRegex(lines[0], r'0(?:\.0+)?%')
        self.assertRegex(lines[-1], r'100(?:\.0+)?%')
        self.assertRegex(lines[0], r'\b0\s*/\s*10\b')
        self.assertRegex(lines[-1], r'\b10\s*/\s*10\b')
        self.assertTrue(all('elapsed' in line.lower() and 'eta' in line.lower() for line in lines))

    def test_progress_eta_uses_elapsed_time_of_current_model(self):
        now, lines = [0.], []
        first = runner.make_progress_reporter('First', clock=lambda: now[0], emit=lines.append)
        first(0, 10)
        now[0] = 20.
        first(2, 10)
        second = runner.make_progress_reporter('Second', clock=lambda: now[0], emit=lines.append)
        second(0, 10)
        now[0] = 30.
        second(2, 10)
        self.assertRegex(lines[1].lower(), r'elapsed.*20')
        self.assertRegex(lines[1].lower(), r'eta.*(?:80|1:20|01:20)')
        self.assertRegex(lines[-1].lower(), r'elapsed.*10')
        self.assertRegex(lines[-1].lower(), r'eta.*(?:40|0:40|00:40)')

    def test_bad_producer_revision_does_not_start_model_fit(self):
        head = 'a' * 40
        for revision in ('main', '0' * 40):
            with self.subTest(revision=revision), patch.object(
                runner.subprocess, 'run',
                return_value=subprocess.CompletedProcess([], 0, stdout=head + '\n', stderr=''),
            ), patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
                with self.assertRaises(BAD):
                    runner.run_extended(self.write_config(), producer_revision=revision)
                fit.assert_not_called()
            self.assert_no_completed_results()

    def test_non_path_output_config_is_rejected_before_source_loading(self):
        for value in (False, 123, [], {}):
            config = copy.deepcopy(self.config)
            config['output_root'] = value
            with self.subTest(value=value), patch.object(runner, 'load_benchmark_source') as load:
                with self.assertRaises(ConfigurationError):
                    runner.run_extended(self.write_config(config), producer_revision=self.revision)
                load.assert_not_called()

    def test_progress_rejects_clock_regression_after_an_update(self):
        now, lines = [0.], []
        progress = runner.make_progress_reporter('Model', clock=lambda: now[0], emit=lines.append)
        progress(0, 10)
        now[0] = 20.
        progress(1, 10)
        now[0] = 10.
        with self.assertRaises(ConfigurationError):
            progress(2, 10)

    def test_last_variant_preflight_failure_prevents_all_model_preparation(self):
        config = copy.deepcopy(self.config)
        config['models'][-1]['parameters']['unsupported_parameter'] = 1
        with patch.object(runner, 'prepare_benchmark_provider') as prepare, patch(
            'benchmarks.legacy_adapter.SavedModelRanker.load'
        ) as load, patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
            with self.assertRaises(ConfigurationError):
                self.run_fixture(config)
            prepare.assert_not_called()
            load.assert_not_called()
            fit.assert_not_called()
        self.assert_no_completed_results()

    def test_corrupt_second_checkpoint_prevents_preparing_first_model(self):
        weights = self.fixture['bundles']['text_bpr'] / 'weights.npz'
        weights.write_bytes(weights.read_bytes() + b'fixture checksum corruption')
        with patch.object(runner, 'prepare_benchmark_provider') as prepare, patch(
            'benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy'
        ) as fit:
            with self.assertRaises(DataValidationError):
                self.run_fixture()
            prepare.assert_not_called()
            fit.assert_not_called()
        self.assert_no_completed_results()

    def test_checksum_consistent_bad_second_checkpoint_fails_check_only(self):
        compact_weights, compact_info = self.checkpoint('text_bpr')
        for representation in ('compact', 'full'):
            weights, info = (copy.deepcopy(compact_weights), copy.deepcopy(compact_info))
            if representation == 'full':
                weights, info = self.full_checkpoint('text_bpr', weights, info)
            cases = [('unreadable_npz', b'checksum-consistent invalid archive', info)]
            for name in weights:
                missing = copy.deepcopy(weights)
                del missing[name]
                cases.append((f'missing_{name}', missing, info))
            for name in ('P', 'R') if representation == 'compact' else ('P', 'Q', 'W', 'X'):
                nonfinite = copy.deepcopy(weights)
                nonfinite[name].flat[0] = np.inf
                cases.append((f'nonfinite_{name}', nonfinite, info))
            for name in ('P', 'R' if representation == 'compact' else 'Q'):
                wrong_shape = copy.deepcopy(weights)
                wrong_shape[name] = wrong_shape[name][:-1]
                cases.append((f'wrong_shape_{name}', wrong_shape, info))
            wrong_factors = copy.deepcopy(info)
            wrong_factors['config']['factors'] = 3
            cases.append(('wrong_factor_count', weights, wrong_factors))
            positive_only = copy.deepcopy(weights)
            positive_only['train_seen'] = self.fixture['arrays']['train'].copy()
            cases.append(('missing_negative_train_observation', positive_only, info))
            wrong_history = copy.deepcopy(weights)
            wrong_history['train_seen'][2] = [0, 3]
            cases.append(('different_same_size_train_history', wrong_history, info))
            for case, payload, metadata in cases:
                with self.subTest(representation=representation, case=case):
                    self.rewrite_checkpoint('text_bpr', payload, metadata)
                    with patch.object(runner, 'prepare_benchmark_provider') as prepare, patch(
                        'benchmarks.legacy_adapter.SavedModelRanker.load'
                    ) as ranker, patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy') as fit:
                        with self.assertRaises(DataValidationError):
                            self.run_fixture(check_only=True)
                        prepare.assert_not_called()
                        ranker.assert_not_called()
                        fit.assert_not_called()
                    self.assertFalse(self.output.exists())
                    self.assert_no_completed_results()

    def test_train_first_and_invalid_later_checkpoint_abort_before_any_prepare(self):
        config = copy.deepcopy(self.config)
        config['models'] = [config['models'][2], *config['models'][:2]]
        weights, info = self.checkpoint('text_bpr')
        weights['train_seen'] = self.fixture['arrays']['train'].copy()
        self.rewrite_checkpoint('text_bpr', weights, info)
        with patch('benchmarks.providers._load_cornac'), patch.object(
            runner, 'prepare_benchmark_provider'
        ) as prepare, patch('benchmarks.legacy_adapter.SavedModelRanker.load') as ranker, patch(
            'benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy'
        ) as fit, patch.object(runner.Evaluator, 'evaluate_rankings_report') as evaluate, patch.object(
            runner, 'save_evaluation_reports'
        ) as save:
            with self.assertRaisesRegex(DataValidationError, 'training history'):
                self.run_fixture(config)
            for operation in (prepare, ranker, fit, evaluate, save):
                operation.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assert_no_completed_results()

    def test_lightgcn_compact_preflight_and_prepare_verify_type_history_and_internal_scores(self):
        from benchmarks.legacy_adapter import LegacyPrepared
        from benchmarks.providers import preflight_benchmark_provider, prepare_benchmark_provider
        from src.contracts import ModelSpec

        fixture = make_legacy_fixture(self.root, include_lightgcn=True)
        prepared = LegacyPrepared.load(fixture['prepared_dir'])
        folder = fixture['bundles']['lightgcn']
        spec = ModelSpec('lightgcn', 'LightGCN', '1', {}, 'pretrained', str(folder))
        self.assertTrue(preflight_benchmark_provider(spec, prepared).can_score_items)
        provider, metadata = prepare_benchmark_provider(spec, prepared)
        self.assertIs(metadata['fit_performed'], False)
        np.testing.assert_array_equal(provider.score_items(0, [3, 0, 3]), [3., 6., 3.])
        bad_spec = ModelSpec('bpr', 'wrong type', '1', {}, 'pretrained', str(folder))
        info_path = folder / 'model_info.json'
        info = json.loads(info_path.read_text(encoding='utf-8'))
        for operation in (preflight_benchmark_provider, prepare_benchmark_provider):
            with self.assertRaises(DataValidationError):
                operation(bad_spec, prepared)
        for change in ({'representation': 'full'}, {'weights_sha256': '0' * 64},
                       {'item_ids': list(reversed(info['item_ids']))}):
            info_path.write_text(json.dumps({**info, **change}), encoding='utf-8')
            for operation in (preflight_benchmark_provider, prepare_benchmark_provider):
                with self.subTest(change=change, operation=operation.__name__), self.assertRaises(DataValidationError):
                    operation(spec, prepared)

    def test_valid_compact_and_full_preflight_release_cores_without_fit_or_score(self):
        from src.models._array import service

        config = copy.deepcopy(self.config)
        config['models'] = config['models'][:2]
        originals = {kind: self.checkpoint(kind) for kind in ('bpr', 'text_bpr')}
        for representation in ('compact', 'full'):
            for kind, (weights, info) in originals.items():
                if representation == 'full':
                    weights, info = self.full_checkpoint(kind, weights, info)
                self.rewrite_checkpoint(kind, weights, info)
            cores = []
            load_bundle = service.load_bundle

            def checked_load(folder):
                self.assertTrue(all(reference() is None for reference in cores))
                loaded = load_bundle(folder)
                cores.append(weakref.ref(loaded[0]))
                return loaded

            with self.subTest(representation=representation), ExitStack() as stack:
                loader = stack.enter_context(patch.object(service, 'load_bundle', side_effect=checked_load))
                ranker = stack.enter_context(patch('benchmarks.legacy_adapter.SavedModelRanker.load'))
                prepare = stack.enter_context(patch.object(runner, 'prepare_benchmark_provider'))
                for model in (service.CompactRecommender, service.BPRMatrixFactorization,
                              service.TextBPRMatrixFactorization):
                    for operation in ('fit', 'score_all'):
                        stack.enter_context(patch.object(model, operation, side_effect=AssertionError(
                            f'Preflight called {model.__name__}.{operation}')))
                self.assertEqual(self.run_fixture(config, check_only=True), {})
                self.assertEqual(loader.call_count, 2)
                ranker.assert_not_called()
                prepare.assert_not_called()
            self.assertTrue(all(reference() is None for reference in cores))
            self.assertFalse(self.output.exists())

    def test_prepare_loads_once_after_preflight_and_accepts_both_representations(self):
        from benchmarks import providers
        from src.models._array.service import load_bundle

        source = providers.load_benchmark_source('legacy_prepared', self.fixture['prepared_dir'])
        specs = runner.load_config(self.write_config()).variants[:2]
        originals = {kind: self.checkpoint(kind) for kind in ('bpr', 'text_bpr')}
        for representation in ('compact', 'full'):
            for variant in specs:
                kind = variant.model.model_id
                weights, info = originals[kind]
                if representation == 'full':
                    weights, info = self.full_checkpoint(kind, weights, info)
                self.rewrite_checkpoint(kind, weights, info)
                with self.subTest(representation=representation, kind=kind), patch(
                    'src.models._array.service.load_bundle', wraps=load_bundle
                ) as loader:
                    expected = providers.preflight_benchmark_provider(variant.model, source)
                    provider, metadata = providers.prepare_benchmark_provider(variant.model, source)
                    self.assertEqual(loader.call_count, 2)
                    self.assertEqual(provider.capabilities, expected)
                    self.assertIs(metadata['fit_performed'], False)
                    self.assertIsNone(metadata['fit_seconds'])
                    np.testing.assert_array_equal(provider.score_items(0, [5, 4]), [1., 2.])

    def test_prepare_revalidates_changed_checkpoint_history_and_model_type(self):
        from benchmarks import providers

        source = providers.load_benchmark_source('legacy_prepared', self.fixture['prepared_dir'])
        spec = runner.load_config(self.write_config()).variants[0].model
        weights, info = self.checkpoint('bpr')
        for change in ('history', 'model_type'):
            self.rewrite_checkpoint('bpr', weights, info)
            providers.preflight_benchmark_provider(spec, source)
            changed_weights, changed_info = copy.deepcopy(weights), copy.deepcopy(info)
            if change == 'history':
                changed_weights['train_seen'] = self.fixture['arrays']['train'].copy()
            else:
                changed_info['model_type'] = 'TextBPRMatrixFactorization'
            self.rewrite_checkpoint('bpr', changed_weights, changed_info)
            with self.subTest(change=change), self.assertRaises(DataValidationError):
                providers.prepare_benchmark_provider(spec, source)

    def test_duplicate_json_keys_and_nonfinite_json_fail_before_source_loading(self):
        raw = json.dumps(self.config)
        invalid = (
            raw.replace('"max_users": 0', '"max_users": 0, "max_users": 1', 1).encode(),
            json.dumps({**self.config, 'invalid': float('nan')}).encode(),
            json.dumps({**self.config, 'invalid': float('inf')}).encode(),
            b'[]', b'{"schema_version":', b'\xff',
        )
        for index, payload in enumerate(invalid):
            with self.subTest(case=index):
                self.path.write_bytes(payload)
                with patch.object(runner, 'load_benchmark_source') as load:
                    with self.assertRaises(ConfigurationError):
                        runner.run_extended(self.path, producer_revision=self.revision)
                    load.assert_not_called()
                self.assert_no_completed_results()

    def test_invalid_sampling_cutoffs_and_metric_ids_fail_before_source_loading(self):
        cases = (
            ('evaluation', 'max_users', True), ('evaluation', 'max_users', -1),
            ('evaluation', 'user_selection_seed', True),
            ('evaluation', 'user_selection_seed', -1),
            ('evaluation', 'user_selection_seed', 2**32),
            ('protocol', 'ks', [0]), ('protocol', 'ks', [True]),
            ('protocol', 'ks', [1, 1]),
            ('protocol', 'ranking_metrics', []),
            ('protocol', 'ranking_metrics', ['recall', 'recall']),
            ('protocol', 'score_metrics', ['auc', 'auc']),
            ('evaluation', 'cohort_boundaries', [3, 3]),
        )
        for section, key, value in cases:
            with self.subTest(section=section, key=key, value=value):
                config = copy.deepcopy(self.config)
                config[section][key] = value
                with patch.object(runner, 'load_benchmark_source') as load:
                    with self.assertRaises(BAD):
                        self.run_fixture(config)
                    load.assert_not_called()
                self.assert_no_completed_results()

    def test_progress_never_rounds_incomplete_work_up_to_one_hundred_percent(self):
        now, lines = [0.0], []
        progress = runner.make_progress_reporter('LargeFixture', clock=lambda: now[0], emit=lines.append)
        progress(0, 1_000_000)
        now[0] = 10.0
        progress(999_999, 1_000_000)
        now[0] = 10.1
        progress(1_000_000, 1_000_000)
        self.assertEqual(len(lines), 3)
        self.assertIn('99.9%', lines[1])
        self.assertNotIn('100.0%', lines[1])
        self.assertIn('100.0%', lines[2])
        self.assertIn('1,000,000/1,000,000', lines[2])

    def test_progress_rejects_invalid_counts_or_changing_totals(self):
        for processed, total in ((True, 10), (-1, 10), (11, 10), (1, True), (1, -1)):
            with self.subTest(processed=processed, total=total):
                progress = runner.make_progress_reporter('Fixture', clock=lambda: 0.0, emit=lambda line: None)
                with self.assertRaises(ConfigurationError):
                    progress(processed, total)
        progress = runner.make_progress_reporter('Fixture', clock=lambda: 0.0, emit=lambda line: None)
        progress(0, 10)
        progress(5, 10)
        with self.assertRaises(ConfigurationError):
            progress(4, 10)
        with self.assertRaises(ConfigurationError):
            progress(6, 11)

    def test_cli_reports_failure_and_interruption_with_nonzero_exit_codes(self):
        for error, expected in ((ConfigurationError('fixture failure'), 2), (KeyboardInterrupt(), 130)):
            with self.subTest(exit_code=expected), patch.object(
                runner, 'run_extended', side_effect=error
            ), patch.object(runner, '_emit') as emit, patch('sys.stderr', new_callable=io.StringIO) as stderr:
                code = runner.main(['--config', str(self.path)])
                self.assertEqual(code, expected)
                if expected == 2:
                    self.assertIn('fixture failure', stderr.getvalue())
                else:
                    self.assertTrue(any('interrupted' in call.args[0].lower() for call in emit.call_args_list))
                self.assert_no_completed_results()

    def test_source_archive_requires_explicit_revision_and_records_its_origin(self):
        with patch.object(runner.subprocess, 'run', side_effect=FileNotFoundError('Git unavailable')):
            with self.assertRaises(ConfigurationError):
                runner._producer_info()
            info = runner._producer_info('a' * 40)
        self.assertEqual(info, {
            'producer_revision': 'a' * 40,
            'producer_revision_origin': 'cli_declared',
            'working_tree_dirty': None,
        })


@unittest.skipUnless(CORNAC_AVAILABLE, "Install requirements-evaluation.txt to run real Cornac integration tests.")
class ExtendedBenchmarkIntegrationTests(ExtendedBenchmarkFixture):
    def test_real_legacy_models_publish_precision_auc_cohorts_and_all_checksums(self):
        with patch('src.models._array.service.CompactRecommender.fit',
                   side_effect=AssertionError('Saved model was fitted')):
            paths = self.run_fixture()
        self.assertEqual(set(paths), PAYLOAD_KEYS)
        manifest = json.loads(paths['result_manifest'].read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'completed')
        self.assertEqual(set(manifest['files']), PAYLOAD_KEYS - {'result_manifest'})
        for key, file in manifest['files'].items():
            payload = paths[key].read_bytes()
            self.assertEqual(file['sha256'], sha256(payload).hexdigest())
            self.assertEqual(file['size_bytes'], len(payload))
            self.assertEqual(file['path'], paths[key].name)
        _, rows = self.csv(paths['summary'])
        self.assertEqual({row['model_name'] for row in rows}, {'BPR', 'TextBPR', 'CornacMostPop'})
        for row in rows:
            self.assertEqual(float(row['Recall@1']), 1.)
            self.assertAlmostEqual(float(row['Precision@3']), 1 / 3)
        scores = {row['model_name']: row for row in self.csv(paths['score_summary'])[1]}
        for name in ('BPR', 'TextBPR', 'CornacMostPop'):
            self.assertEqual((scores[name]['num_defined_users'], scores[name]['num_undefined_users']), ('1', '1'))
            self.assertEqual(json.loads(scores[name]['undefined_reasons']), {'no_negative': 1})
            self.assertEqual(float(scores[name]['value']), .5 if name == 'CornacMostPop' else 1.)
        config = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(config['producer_revision'], self.revision)
        self.assertEqual(config['protocol_profile'], 'topk_binary/2.0')
        self.assertIs(config['recomputed'], True)
        self.assertEqual(config['source_kind'], 'recomputed_benchmark')
        for name in ('BPR', 'TextBPR'):
            self.assertIs(config['models'][name]['fit_performed'], False)
            self.assertIsNone(config['models'][name]['fit_seconds'])
        self.assertIs(config['models']['CornacMostPop']['fit_performed'], True)
        self.assertGreaterEqual(config['models']['CornacMostPop']['fit_seconds'], 0.)
        users = self.csv(paths['per_user'])[1]
        for name in config['models']:
            selected = [row for row in users if row['model_name'] == name]
            self.assertEqual({int(row['user_id']): int(row['candidate_count']) for row in selected}, {0: 2, 1: 1})
            self.assertEqual([member['positive_train_count'] for member in config['models'][name]['cohort_members']], [2, 4])
        self.assertEqual(len(list(paths['summary'].parent.iterdir())), 8)

    def test_schema21_plain_variants_run_real_baselines(self):
        paths = self.run_fixture(self.schema21())
        config = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(set(config['models']), {'BPR', 'TextBPR', 'CornacMostPop'})
        self.assertEqual(set(config['variant_models']), {variant['variant_id'] for variant in config['variants']})
        for variant_id, display_name in config['variant_models'].items():
            model = config['models'][display_name]
            self.assertEqual(model['variant_id'], variant_id)
            self.assertEqual(model['model_spec']['display_name'], display_name)
            self.assertEqual(model['variant_spec']['variant_id'], variant_id)
            self.assertNotIn('feature_artifact_id', model)
        self.assertEqual(len(self.csv(paths['score_summary'])[1]), 3)

    def test_check_only_never_fits_evaluates_or_publishes(self):
        with patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy',
                   side_effect=AssertionError('check-only fitted')):
            with patch('src.evaluation.evaluator.Evaluator.evaluate_rankings_report',
                       side_effect=AssertionError('check-only evaluated')):
                result = self.run_fixture(check_only=True)
        self.assertEqual(result, {})
        self.assertFalse(self.output.exists())
        self.assert_no_completed_results()

    def test_sample_override_uses_identical_users_across_models_and_runs(self):
        first = self.run_fixture(max_users=1)
        second = self.run_fixture(max_users=1)
        self.assertNotEqual(first['summary'].parent, second['summary'].parent)
        first_rows = self.csv(first['per_user'])[1]
        self.assertEqual(first_rows, self.csv(second['per_user'])[1])
        self.assertEqual(len(first_rows), 3)
        self.assertEqual(len({row['user_id'] for row in first_rows}), 1)

    def test_validation_override_resolves_train_only_history(self):
        plan = runner.load_config(self.write_config(), split='validation')
        self.assertEqual(plan.split, 'validation')
        paths = self.run_fixture(split='validation')
        config = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(config['history_policy'], 'train_only')
        self.assertEqual(config['split'], 'validation')
        scores = self.csv(paths['score_summary'])[1]
        self.assertTrue(all(row['num_defined_users'] == '2' and row['num_undefined_users'] == '0' for row in scores))
        self.assertTrue(all(float(row['value']) == .5 for row in scores))

    def test_cli_accepts_check_only_and_supported_overrides(self):
        code = runner.main([
            '--config', str(self.write_config()), '--split', 'validation', '--max-users', '1',
            '--output-root', str(self.output), '--producer-revision', self.revision, '--check-only',
        ])
        self.assertEqual(code, 0)
        self.assertFalse(self.output.exists())
        self.assert_no_completed_results()

    def test_backend_fit_failure_does_not_publish_partial_run(self):
        with patch('benchmarks.cornac_adapter.CornacMostPopAdapter.fit_legacy',
                   side_effect=TrainingError('Synthetic baseline fit failure')):
            with self.assertRaises(TrainingError):
                self.run_fixture()
        self.assert_no_completed_results()

    def test_ranking_only_run_preserves_empty_score_sidecars(self):
        config = copy.deepcopy(self.config)
        config['protocol']['score_metrics'] = []
        paths = self.run_fixture(config)
        for key in ('score_summary', 'score_per_user'):
            columns, rows = self.csv(paths[key])
            self.assertTrue(columns)
            self.assertEqual(rows, [])
        self.assertTrue(self.csv(paths['cohorts'])[1])
        self.assertNotIn('AUC', self.csv(paths['summary'])[0])

    def test_global_preflight_precedes_sequential_prepare_evaluate_and_export(self):
        events, contexts = [], []
        original_preflight = runner.preflight_benchmark_provider
        original_prepare = runner.prepare_benchmark_provider
        original_evaluate = runner.Evaluator.evaluate_rankings_report
        original_save = runner.save_evaluation_reports

        def preflight(spec, source):
            events.append(('preflight', spec.display_name))
            return original_preflight(spec, source)

        def prepare(spec, source, **kwargs):
            events.append(('prepare', spec.display_name))
            return original_prepare(spec, source, **kwargs)

        def evaluate(evaluator, provider, data, **kwargs):
            events.append(('evaluate', provider.name))
            contexts.append(data)
            return original_evaluate(evaluator, provider, data, **kwargs)

        def save(reports, destination, config):
            events.append(('export', None))
            return original_save(reports, destination, config)

        with patch.object(runner, 'preflight_benchmark_provider', side_effect=preflight), patch.object(
            runner, 'prepare_benchmark_provider', side_effect=prepare
        ), patch.object(runner.Evaluator, 'evaluate_rankings_report', evaluate), patch.object(
            runner, 'save_evaluation_reports', side_effect=save
        ):
            paths = self.run_fixture()

        names = ('BPR', 'TextBPR', 'CornacMostPop')
        expected = [('preflight', name) for name in names]
        for name in names:
            expected.extend((('prepare', name), ('evaluate', name)))
        expected.append(('export', None))
        self.assertEqual(events, expected)
        self.assertEqual(len(contexts), 3)
        self.assertTrue(all(context is contexts[0] for context in contexts))
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(saved['config_sha256'], sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(saved['selection']['max_users'], 0)

    def test_conflicting_factory_metadata_is_rejected_before_model_scoring(self):
        config = copy.deepcopy(self.config)
        config['models'] = config['models'][:1]
        original_prepare = runner.prepare_benchmark_provider
        for case in ('capabilities', 'model_spec', 'fit_flag'):
            with self.subTest(case=case):
                prepared = []

                def prepare(spec, source, **kwargs):
                    provider, metadata = original_prepare(spec, source, **kwargs)
                    prepared.append(provider.name)
                    metadata = copy.deepcopy(metadata)
                    if case == 'capabilities':
                        metadata['capabilities']['can_fit'] = True
                    elif case == 'model_spec':
                        metadata['model_spec']['display_name'] = 'Wrong factory name'
                    else:
                        metadata['fit_performed'] = True
                    provider.score_items = lambda *args, **kwargs: self.fail(
                        'A model was scored before its metadata was validated.'
                    )
                    return provider, metadata

                with patch.object(runner, 'prepare_benchmark_provider', side_effect=prepare), patch.object(
                    runner, 'save_evaluation_reports'
                ) as save:
                    with self.assertRaises(DataValidationError):
                        self.run_fixture(config)
                    save.assert_not_called()
                self.assertEqual(prepared, ['BPR'])
                self.assert_no_completed_results()

    def test_source_payload_change_during_evaluation_prevents_export(self):
        original_evaluate = runner.Evaluator.evaluate_rankings_report
        catalog = self.fixture['prepared_dir'] / 'catalog.json'
        evaluated = []

        def evaluate(evaluator, provider, data, **kwargs):
            report = original_evaluate(evaluator, provider, data, **kwargs)
            evaluated.append(provider.name)
            if provider.name == 'CornacMostPop':
                # Harmless JSON whitespace still changes the frozen source bytes.
                catalog.write_bytes(catalog.read_bytes() + b'\n')
            return report

        with patch.object(runner.Evaluator, 'evaluate_rankings_report', evaluate), patch.object(
            runner, 'save_evaluation_reports'
        ) as save:
            with self.assertRaisesRegex(DataValidationError, 'Source payload changed'):
                self.run_fixture()
            save.assert_not_called()
        self.assertEqual(evaluated, ['BPR', 'TextBPR', 'CornacMostPop'])
        self.assert_no_completed_results()

    def test_producer_source_change_during_run_prevents_export(self):
        original_sources = runner._producer_sources
        snapshots = []

        def source_snapshot():
            current = original_sources()
            if snapshots:
                current = {**current, '__fixture_producer_change__': 'f' * 64}
            snapshots.append(current)
            return current

        with patch.object(runner, '_producer_sources', side_effect=source_snapshot), patch.object(
            runner, 'save_evaluation_reports'
        ) as save:
            with self.assertRaisesRegex(DataValidationError, 'implementation files changed'):
                self.run_fixture()
            save.assert_not_called()
        self.assertEqual(len(snapshots), 2)
        self.assert_no_completed_results()


if __name__ == "__main__":
    unittest.main()
