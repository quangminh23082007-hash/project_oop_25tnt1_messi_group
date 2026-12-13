"""Tests for complete, comparable and atomic evaluation report exports.

Fixtures contain synthetic scores to test serialization and validation. They
are not benchmark results for the project's trained models.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from tests.evaluation.helpers import FixedScoreModel, FixtureDataset, FixtureMapper, make_splits
from src.contracts.dto import Interaction
from src.contracts.exceptions import ConfigurationError, DataValidationError, InvalidParameterError
from src.contracts.extensions import CohortSpec
from src.evaluation.evaluator import Evaluator
from src.evaluation.protocol import EvaluationProtocol, RankingEvaluationData
from src.evaluation.result import save_results
from src.evaluation.score_metrics import AUC
from src.evaluation import reporting


BAD = (ConfigurationError, DataValidationError)
PAYLOADS = {
    'summary': 'summary.csv', 'per_user': 'per_user.csv',
    'skipped_users': 'skipped_users.csv', 'run_config': 'run_config.json',
    'score_summary': 'score_summary.csv', 'score_per_user': 'score_per_user.csv',
    'cohorts': 'cohorts.csv',
}
SCORE_SUMMARY = (
    'model_name', 'split_name', 'metric_name', 'value', 'status',
    'num_defined_users', 'num_undefined_users', 'undefined_reasons',
    'cohort_fingerprint', 'defined_user_fingerprint',
)
SCORE_USERS = (
    'model_name', 'split_name', 'user_id', 'metric_name', 'value', 'status',
    'undefined_reason', 'positive_count', 'negative_count',
)
COHORTS = (
    'model_name', 'split_name', 'cohort_id', 'positive_train_min',
    'positive_train_max_exclusive', 'metric_name', 'value', 'status',
    'num_users', 'num_defined_users', 'num_undefined_users', 'undefined_reasons',
)


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='reporting_tests_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.destination = self.root / 'run_fixture'

    def provider_report(self):
        seen = {0: frozenset({0}), 1: frozenset({0, 4, 5})}
        truth = {0: frozenset({1}), 1: frozenset({1, 2})}
        data = RankingEvaluationData(
            split_name="test", num_users=2, num_items=6, user_ids=(0, 1),
            get_relevant_items=lambda user: truth[user],
            get_seen_items=lambda user: seen[user],
            has_positive_train=lambda user: True,
            data_fingerprint="a" * 64,
        )

        class PublicScoreProvider:
            name = "Provider"
            num_users = data.num_users
            num_items = data.num_items
            data_fingerprint = data.data_fingerprint

            def score_items(self, user_id, item_ids):
                return [float(int(item) % 3) for item in item_ids]

            def rank_items(self, user_id, *, top_k, seen_items):
                raise AssertionError("AUC and top-K must share the full score vector.")

        report = Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_rankings_report(
            PublicScoreProvider(), data, score_metrics=(AUC(),)
        )
        return report, data

    def report(self, *, name='Mô hình fixture', scores=True, cohorts=True,
               zero_auc=False, different_truth=False):
        users = FixtureMapper(('user-0', 'user-1'))
        items = FixtureMapper(tuple(f'item-{i}' for i in range(5)))
        train = FixtureDataset('train', (
            Interaction(0, 0, 1.), Interaction(0, 4, 0.), Interaction(1, 0, 1.),
        ), users, items)
        target = FixtureDataset('validation', (
            Interaction(0, 1 if different_truth else 2, 1.),
            *(Interaction(1, item, 1.) for item in range(1, 5)),
        ), users, items)
        model = FixedScoreModel(train)
        model.name = name
        values = {1: .5, 2: -.1 if zero_auc else .5, 3: .1, 4: 0.}
        model.output = lambda user, ids: [values.get(int(item), 0.) for item in ids]
        return Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_report(
            model, train, target, score_metrics=(AUC(),) if scores else (),
            cohort_spec=CohortSpec(boundaries=(2,)) if cohorts else None)

    def config(self, *reports):
        first = reports[0]
        return {
            'producer_revision': '1' * 40,
            'data_identity': {
                'profile': 'native_bundle', 'bundle_fingerprint': 'b' * 64,
                'mapping_fingerprint': first.metadata['mapping_fingerprint'],
                'train_fingerprint': first.metadata['train_fingerprint'],
            },
            'models': {
                report.ranking_result.model_name: {
                    'model_spec': {
                        'model_id': f'fixture_{index}',
                        'display_name': report.ranking_result.model_name,
                        'config_version': 'fixture/1', 'mode': 'pretrained',
                        'parameters': {}, 'artifact_path': 'fixtures/synthetic_model.npz',
                    },
                    'resolved_config': {},
                    'capabilities': {
                        'can_fit': True, 'can_score_items': True, 'can_rank_items': True,
                        'can_score_global': False, 'requires_item_features': False,
                    },
                    'artifact_checksums': {'synthetic_model.npz': 'c' * 64},
                    'fit_performed': False, 'fit_seconds': None,
                }
                for index, report in enumerate(reports)
            },
            'selection': {'max_users': 0, 'user_selection_seed': 42},
        }

    def save(self, report=None, *, config=None, destination=None):
        report = self.report() if report is None else report
        return reporting.save_evaluation_reports(
            [report], self.destination if destination is None else destination,
            self.config(report) if config is None else config)

    def csv(self, path):
        with Path(path).open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            return tuple(reader.fieldnames or ()), list(reader)

    def assert_not_published(self):
        self.assertFalse(self.destination.exists())
        self.assertFalse(self.destination.is_symlink())
        self.assertEqual(list(self.root.rglob('result_manifest.json')), [])

    def test_completed_manifest_binds_exact_seven_payloads(self):
        paths = self.save()
        self.assertEqual(set(paths), set(PAYLOADS) | {'result_manifest'})
        manifest = json.loads(paths['result_manifest'].read_text(encoding='utf-8'))
        self.assertEqual(manifest['schema_version'], 'evaluation_report/2.0')
        self.assertEqual(manifest['run_id'], self.destination.name)
        self.assertEqual(manifest['status'], 'completed')
        created = datetime.fromisoformat(manifest['created_at_utc'].replace('Z', '+00:00'))
        self.assertIsNotNone(created.tzinfo)
        self.assertEqual(created.utcoffset(), timezone.utc.utcoffset(created))
        self.assertEqual(set(manifest['files']), set(PAYLOADS))
        for key, filename in PAYLOADS.items():
            self.assertTrue(paths[key].samefile(self.destination / filename))
            item = manifest['files'][key]
            self.assertEqual(item['path'], filename)
            payload = paths[key].read_bytes()
            self.assertEqual(item['size_bytes'], len(payload))
            self.assertEqual(item['sha256'], sha256(payload).hexdigest())
        self.assertEqual(set(path.name for path in self.destination.iterdir()),
                         set(PAYLOADS.values()) | {'result_manifest.json'})

    def test_legacy_ranking_csv_bytes_remain_compatible(self):
        report = self.report()
        old = save_results([report.ranking_result], self.root / 'legacy', {})
        new = self.save(report)
        for key in ('summary', 'per_user', 'skipped_users'):
            self.assertEqual(new[key].read_bytes(), old[key].read_bytes())
            self.assertNotIn('AUC', self.csv(new[key])[0])

    def test_auc_has_own_mean_coverage_and_undefined_rows(self):
        report = self.report()
        paths = self.save(report)
        columns, rows = self.csv(paths['score_summary'])
        self.assertEqual(columns, SCORE_SUMMARY)
        self.assertEqual(len(rows), 1)
        summary = rows[0]
        self.assertEqual((float(summary['value']), summary['status']), (.75, 'ok'))
        self.assertEqual((summary['num_defined_users'], summary['num_undefined_users']), ('1', '1'))
        self.assertEqual(json.loads(summary['undefined_reasons']), {'no_negative': 1})
        self.assertEqual(summary['cohort_fingerprint'], report.metadata['cohort_fingerprint'])
        self.assertEqual(summary['defined_user_fingerprint'],
                         report.metadata['defined_user_fingerprints']['AUC'])
        columns, users = self.csv(paths['score_per_user'])
        self.assertEqual(columns, SCORE_USERS)
        self.assertEqual([row['status'] for row in users], ['ok', 'undefined'])
        self.assertEqual(users[1]['value'], '')
        self.assertEqual(users[1]['undefined_reason'], 'no_negative')
        self.assertEqual((users[1]['positive_count'], users[1]['negative_count']), ('4', '0'))

    def test_zero_auc_stays_defined_and_json_null_stays_undefined(self):
        report = self.report(zero_auc=True)
        paths = self.save(report)
        _, rows = self.csv(paths['score_summary'])
        self.assertEqual((float(rows[0]['value']), rows[0]['status']), (0., 'ok'))
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        coverage = saved['models'][report.ranking_result.model_name]['coverage']['score_metrics']['AUC']
        self.assertEqual(coverage['value'], 0.)
        cohorts = saved['models'][report.ranking_result.model_name]['cohort_summaries']
        empty = [metric for group in cohorts for metric in group['metrics']
                 if metric['num_defined_users'] == 0]
        self.assertTrue(empty)
        self.assertTrue(all(metric['value'] is None for metric in empty))
        for key in ('score_summary', 'score_per_user', 'cohorts', 'run_config'):
            self.assertNotIn('NaN', paths[key].read_text(encoding='utf-8'))

    def test_disabled_extensions_still_write_sidecar_headers(self):
        paths = self.save(self.report(scores=False, cohorts=False))
        for key, expected in (('score_summary', SCORE_SUMMARY),
                              ('score_per_user', SCORE_USERS), ('cohorts', COHORTS)):
            columns, rows = self.csv(paths[key])
            self.assertEqual(columns, expected)
            self.assertEqual(rows, [])

    def test_cohort_members_and_all_empty_group_metrics_are_persisted(self):
        report = self.report()
        paths = self.save(report)
        columns, rows = self.csv(paths['cohorts'])
        self.assertEqual(columns, COHORTS)
        self.assertEqual(len(rows), 2 * len(report.metric_definitions))
        self.assertTrue(any(row['num_users'] == '0' and row['value'] == '' for row in rows))
        config = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        model = config['models'][report.ranking_result.model_name]
        self.assertEqual(model['cohort_members'], [
            {'user_id': 0, 'positive_train_count': 1},
            {'user_id': 1, 'positive_train_count': 1},
        ])
        self.assertEqual(sum(group['num_users'] for group in model['cohort_summaries']), 2)

    def test_existing_empty_populated_directory_and_file_are_preserved(self):
        report = self.report()
        for kind in ('empty', 'populated', 'file'):
            with self.subTest(kind=kind):
                target = self.root / kind
                if kind == 'file':
                    target.write_bytes(b'preserve file')
                else:
                    target.mkdir()
                    if kind == 'populated':
                        (target / 'sentinel.bin').write_bytes(b'preserve sentinel')
                with self.assertRaises(FileExistsError):
                    self.save(report, destination=target)
                if kind == 'file':
                    self.assertEqual(target.read_bytes(), b'preserve file')
                else:
                    self.assertEqual(sorted(path.name for path in target.iterdir()),
                                     ['sentinel.bin'] if kind == 'populated' else [])

    def test_existing_symlink_is_rejected_without_changing_referent(self):
        referent = self.root / 'referent'
        referent.mkdir()
        (referent / 'sentinel').write_bytes(b'preserve')
        try:
            self.destination.symlink_to(referent, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('Creating symlinks is unavailable in this test environment')
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertTrue(self.destination.is_symlink())
        self.assertEqual((referent / 'sentinel').read_bytes(), b'preserve')
        self.assertEqual(sorted(path.name for path in referent.iterdir()), ['sentinel'])

    def test_failures_during_each_publish_stage_do_not_complete_a_run(self):
        sentinel = self.root / 'unrelated_sibling'
        sentinel.mkdir()
        (sentinel / 'keep').write_bytes(b'keep')
        report = self.report()
        original_csv, original_json = reporting._write_csv, reporting._write_json

        def fail_csv(path, columns, rows):
            if Path(path).name == 'score_per_user.csv':
                raise OSError('injected sidecar failure')
            return original_csv(path, columns, rows)

        def fail_json(path, value):
            if Path(path).name == 'result_manifest.json':
                raise OSError('injected manifest failure')
            return original_json(path, value)

        failures = (
            ('save_results', {'side_effect': OSError('injected legacy failure')}),
            ('_write_csv', {'side_effect': fail_csv}),
            ('_write_json', {'side_effect': fail_json}),
            ('_publish', {'side_effect': OSError('injected publish failure')}),
        )
        for hook, arguments in failures:
            with self.subTest(hook=hook), patch.object(reporting, hook, **arguments):
                with self.assertRaises(OSError):
                    self.save(report)
            self.assert_not_published()
            self.assertEqual((sentinel / 'keep').read_bytes(), b'keep')

    def test_concurrent_publish_has_one_winner_and_preserves_it(self):
        report = self.report()
        barrier = Barrier(2)
        original_publish = reporting._publish

        def simultaneous_publish(staging, destination):
            barrier.wait(timeout=15)
            return original_publish(staging, destination)

        with patch.object(reporting, '_publish', side_effect=simultaneous_publish):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(self.save, report) for _ in range(2)]
                outcomes = []
                for future in futures:
                    try:
                        outcomes.append(future.result(timeout=30))
                    except FileExistsError:
                        outcomes.append(None)
        winners = [outcome for outcome in outcomes if outcome is not None]
        self.assertEqual(len(winners), 1)
        manifest = json.loads(winners[0]['result_manifest'].read_text(encoding='utf-8'))
        for key in PAYLOADS:
            self.assertEqual(sha256(winners[0][key].read_bytes()).hexdigest(),
                             manifest['files'][key]['sha256'])

    def test_invalid_json_and_missing_revision_fail_before_publication(self):
        report = self.report()
        variants = []
        for value in (float('nan'), float('inf'), -float('inf'), object()):
            config = self.config(report)
            config['invalid'] = value
            variants.append(config)
        config = self.config(report)
        del config['producer_revision']
        variants.append(config)
        config = self.config(report)
        config['producer_revision'] = 'main'
        variants.append(config)
        for config in variants:
            with self.subTest(config=config), self.assertRaises(BAD):
                self.save(report, config=config)
            self.assert_not_published()

    def test_mutated_dto_metrics_and_score_support_are_revalidated(self):
        for field in ('ranking', 'score'):
            with self.subTest(field=field):
                report = self.report()
                if field == 'ranking':
                    object.__setattr__(report.ranking_result, 'metrics', {'Recall@1': float('nan')})
                else:
                    object.__setattr__(report.score_values[0], 'positive_count', 99)
                with self.assertRaises(BAD):
                    self.save(report)
                self.assert_not_published()

    def test_mixed_comparison_contexts_and_duplicate_model_names_are_rejected(self):
        first = self.report()
        different = self.report(name='Other fixture', different_truth=True)
        for reports in ((first, different), (first, first)):
            with self.subTest(names=[r.ranking_result.model_name for r in reports]):
                with self.assertRaises(BAD):
                    reporting.save_evaluation_reports(reports, self.destination, self.config(*reports))
                self.assert_not_published()

    def test_protected_context_and_model_metadata_cannot_override_report(self):
        report = self.report()
        variants = []
        for key, value in (('split', 'test'), ('comparison_key', 'f' * 64)):
            config = self.config(report)
            config[key] = value
            variants.append(config)
        config = self.config(report)
        config['models'][report.ranking_result.model_name]['evaluate_seconds'] = -1.
        variants.append(config)
        for config in variants:
            with self.subTest(config=config), self.assertRaises(BAD):
                self.save(report, config=config)
            self.assert_not_published()

    def test_producer_input_and_fit_provenance_are_preserved_without_mutation(self):
        report = self.report()
        requested = self.config(report)
        before = copy.deepcopy(requested)
        paths = self.save(report, config=requested)
        self.assertEqual(requested, before)
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(saved['producer_revision'], before['producer_revision'])
        self.assertEqual(saved['selection'], before['selection'])
        model = saved['models'][report.ranking_result.model_name]
        for key in ('model_spec', 'resolved_config', 'capabilities', 'artifact_checksums'):
            self.assertEqual(model[key], before['models'][report.ranking_result.model_name][key])
        self.assertIs(model['fit_performed'], False)
        self.assertIsNone(model['fit_seconds'])
        self.assertGreaterEqual(model['evaluate_seconds'], 0.)
        self.assertEqual(saved['source_kind'], 'recomputed_benchmark')
        self.assertIs(saved['recomputed'], True)

    def test_training_fit_time_updates_export_copy_and_preserves_report(self):
        report = self.report()
        original_result = report.ranking_result
        original_fit = original_result.fit_seconds
        original_users = original_result.per_user
        config = self.config(report)
        model = config['models'][original_result.model_name]
        model['model_spec'].update(mode='train', artifact_path=None)
        model.update(fit_performed=True, fit_seconds=12.5, artifact_checksums={})
        paths = self.save(report, config=config)
        _, rows = self.csv(paths['summary'])
        self.assertEqual(float(rows[0]['fit_seconds']), 12.5)
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(saved['models'][original_result.model_name]['fit_seconds'], 12.5)
        self.assertIs(saved['models'][original_result.model_name]['fit_performed'], True)
        self.assertIs(report.ranking_result, original_result)
        self.assertEqual(original_result.fit_seconds, original_fit)
        self.assertEqual(original_result.per_user, original_users)

    def test_all_users_skipped_writes_no_defined_users_without_score_rows(self):
        splits = make_splits()
        target = replace(splits.validation, interactions=(Interaction(2, 1, 1.),))
        report = Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_report(
            FixedScoreModel(splits.train), splits.train, target,
            score_metrics=(AUC(),), cohort_spec=CohortSpec())
        self.assertEqual(report.ranking_result.per_user, ())
        paths = self.save(report)
        _, summaries = self.csv(paths['score_summary'])
        self.assertEqual(len(summaries), 1)
        self.assertEqual((summaries[0]['value'], summaries[0]['status']),
                         ('', 'no_defined_users'))
        self.assertEqual((summaries[0]['num_defined_users'], summaries[0]['num_undefined_users']),
                         ('0', '0'))
        self.assertEqual(json.loads(summaries[0]['undefined_reasons']), {})
        self.assertEqual(self.csv(paths['score_per_user'])[1], [])
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        model = saved['models'][report.ranking_result.model_name]
        self.assertIsNone(model['coverage']['score_metrics']['AUC']['value'])
        self.assertEqual(model['cohort_members'], [])

    def test_native_provider_requires_matching_verified_bundle_identity(self):
        report, data = self.provider_report()
        config = self.config(self.report())
        entry = next(iter(config['models'].values()))
        entry['model_spec']['display_name'] = report.ranking_result.model_name
        config['models'] = {report.ranking_result.model_name: entry}
        config['data_identity'] = {
            'profile': 'native_bundle', 'bundle_fingerprint': data.data_fingerprint,
            'mapping_fingerprint': 'fixture-opaque-mapping',
            'train_fingerprint': 'fixture-opaque-train',
        }
        paths = self.save(report, config=config)
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(saved['data_identity'], config['data_identity'])
        mismatch = self.root / 'mismatched_bundle'
        config['data_identity']['bundle_fingerprint'] = 'd' * 64
        with self.assertRaises(BAD):
            self.save(report, config=config, destination=mismatch)
        self.assertFalse(mismatch.exists())

    def test_auc_rejects_missing_or_disabled_full_scoring_capability(self):
        report = self.report()
        for missing in (False, True):
            with self.subTest(missing=missing):
                config = self.config(report)
                capabilities = config['models'][report.ranking_result.model_name]['capabilities']
                if missing:
                    del capabilities['can_score_items']
                else:
                    capabilities['can_score_items'] = False
                with self.assertRaises(BAD):
                    self.save(report, config=config)
                self.assert_not_published()

    def test_missing_verified_bundle_identity_is_not_invented(self):
        report = self.report()
        for field in ('data_identity', 'bundle_fingerprint'):
            with self.subTest(field=field):
                config = self.config(report)
                if field == 'data_identity':
                    del config[field]
                else:
                    del config['data_identity'][field]
                with self.assertRaises(BAD):
                    self.save(report, config=config)
                self.assert_not_published()

    def test_run_config_rejects_dataclass_and_set_objects(self):
        @dataclass
        class OpaqueMetadata:
            seed: int

        report = self.report()
        for value in (OpaqueMetadata(42), {'AUC', 'Recall@1'}):
            with self.subTest(value=type(value).__name__):
                config = self.config(report)
                config['unserialized'] = value
                with self.assertRaises(BAD):
                    self.save(report, config=config)
                self.assert_not_published()

    def test_multiple_models_and_escaped_unicode_names_round_trip(self):
        names = ('BPR, "thử nghiệm"\nA', 'TextBPR — mô hình B')
        reports = (self.report(name=names[0]), self.report(name=names[1], zero_auc=True))
        config = self.config(*reports)
        before = copy.deepcopy(config)
        paths = reporting.save_evaluation_reports(
            (report for report in reports), self.destination, config
        )
        self.assertEqual(config, before)
        _, summary = self.csv(paths['summary'])
        self.assertEqual([row['model_name'] for row in summary], list(names))
        _, scores = self.csv(paths['score_summary'])
        self.assertEqual([row['model_name'] for row in scores], list(names))
        self.assertEqual([float(row['value']) for row in scores], [0.75, 0.0])
        _, users = self.csv(paths['per_user'])
        self.assertEqual([row['model_name'] for row in users], [names[0]] * 2 + [names[1]] * 2)
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(set(saved['models']), set(names))
        self.assertEqual(
            saved['defined_user_fingerprints'],
            {report.ranking_result.model_name: dict(report.metadata['defined_user_fingerprints'])
             for report in reports},
        )

    def test_evaluated_users_with_only_undefined_auc_keep_ranking_rows(self):
        users = FixtureMapper(('user-0', 'user-1'))
        items = FixtureMapper(tuple(f'item-{item}' for item in range(5)))
        train = FixtureDataset('train', (
            Interaction(0, 0, 1.0), Interaction(0, 4, 0.0), Interaction(1, 0, 1.0),
        ), users, items)
        target = FixtureDataset('validation', tuple(
            Interaction(user, item, 1.0)
            for user, positives in ((0, (1, 2, 3)), (1, (1, 2, 3, 4)))
            for item in positives
        ), users, items)
        report = Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_report(
            FixedScoreModel(train), train, target,
            score_metrics=(AUC(),), cohort_spec=CohortSpec(boundaries=(2,)),
        )
        paths = self.save(report)
        _, ranking_users = self.csv(paths['per_user'])
        self.assertEqual(len(ranking_users), 2)
        _, summaries = self.csv(paths['score_summary'])
        self.assertEqual(len(summaries), 1)
        self.assertEqual((summaries[0]['value'], summaries[0]['status']), ('', 'no_defined_users'))
        self.assertEqual(
            (summaries[0]['num_defined_users'], summaries[0]['num_undefined_users']), ('0', '2')
        )
        self.assertEqual(json.loads(summaries[0]['undefined_reasons']), {'no_negative': 2})
        _, score_users = self.csv(paths['score_per_user'])
        self.assertEqual(len(score_users), 2)
        self.assertTrue(all(row['value'] == '' and row['status'] == 'undefined' for row in score_users))
        self.assertTrue(all(row['undefined_reason'] == 'no_negative' for row in score_users))
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        coverage = saved['models'][report.ranking_result.model_name]['coverage']
        self.assertEqual(coverage['num_evaluated_users'], 2)
        self.assertIsNone(coverage['score_metrics']['AUC']['value'])

    def test_legacy_prepared_identity_and_checksums_are_preserved(self):
        report, data = self.provider_report()
        config = self.config(self.report(name=report.ranking_result.model_name))
        config['data_identity'] = {
            'profile': 'legacy_prepared',
            'data_fingerprint': data.data_fingerprint,
            'prepared_checksums': {'dataset.npz': 'd' * 64, 'mapping.json': 'e' * 64},
        }
        paths = self.save(report, config=config)
        saved = json.loads(paths['run_config'].read_text(encoding='utf-8'))
        self.assertEqual(saved['data_identity'], config['data_identity'])
        self.assertEqual(saved['history_policy'], 'provided_context')
        self.assertEqual(saved['protocol_profile'], 'custom')

    def test_legacy_prepared_identity_mismatch_or_missing_checksums_is_rejected(self):
        report, data = self.provider_report()
        for case in ('fingerprint_mismatch', 'missing_checksums', 'empty_checksums', 'invalid_checksum'):
            with self.subTest(case=case):
                config = self.config(self.report(name=report.ranking_result.model_name))
                identity = {
                    'profile': 'legacy_prepared', 'data_fingerprint': data.data_fingerprint,
                    'prepared_checksums': {'dataset.npz': 'd' * 64},
                }
                if case == 'fingerprint_mismatch':
                    identity['data_fingerprint'] = 'f' * 64
                elif case == 'missing_checksums':
                    del identity['prepared_checksums']
                elif case == 'empty_checksums':
                    identity['prepared_checksums'] = {}
                else:
                    identity['prepared_checksums'] = {'dataset.npz': 'not-a-checksum'}
                config['data_identity'] = identity
                with self.assertRaises(DataValidationError):
                    self.save(report, config=config)
                self.assert_not_published()

    def test_actual_candidate_counts_and_truth_must_match_despite_declared_context(self):
        first = self.report(scores=False, cohorts=False)
        for case in ('candidate_count', 'ground_truth'):
            with self.subTest(case=case):
                second = self.report(
                    name='Other fixture', scores=False, cohorts=False,
                    different_truth=case == 'ground_truth',
                )
                if case == 'candidate_count':
                    rows = second.ranking_result.per_user
                    changed = replace(rows[0], candidate_count=rows[0].candidate_count + 1)
                    second = replace(second, ranking_result=replace(
                        second.ranking_result, per_user=(changed, *rows[1:])
                    ))
                # Simulate a producer reusing a comparison context incorrectly.
                # Both envelopes satisfy their DTO invariants on their own.
                second = replace(second, metadata=first.metadata)
                with self.assertRaisesRegex(DataValidationError, 'actual eligible users, candidate counts or ground truth'):
                    reporting.save_evaluation_reports(
                        (first, second), self.destination, self.config(first, second)
                    )
                self.assert_not_published()

    def test_actual_skipped_reasons_must_match_despite_declared_context(self):
        splits = make_splits()
        target = replace(splits.validation, interactions=(Interaction(2, 1, 1.0),))
        first = Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_report(
            FixedScoreModel(splits.train), splits.train, target,
            score_metrics=(AUC(),), cohort_spec=CohortSpec(),
        )
        second = replace(first, ranking_result=replace(
            first.ranking_result,
            model_name='Other fixture',
            skipped_users=(replace(first.ranking_result.skipped_users[0], reason='empty_ground_truth'),),
        ))
        with self.assertRaisesRegex(DataValidationError, 'skipped users/reasons'):
            reporting.save_evaluation_reports(
                (first, second), self.destination, self.config(first, second)
            )
        self.assert_not_published()

    def test_historical_provenance_cannot_replace_recomputed_results(self):
        for scope in ('run_config', 'report'):
            for key, value in (('recomputed', False), ('source_kind', 'imported_historical')):
                with self.subTest(scope=scope, key=key):
                    report = self.report()
                    config = self.config(report)
                    if scope == 'run_config':
                        config[key] = value
                    else:
                        report = replace(report, metadata={**report.metadata, key: value})
                    with self.assertRaises(DataValidationError):
                        self.save(report, config=config)
                    self.assert_not_published()

    def test_payload_corruption_after_hashing_prevents_publication(self):
        original_verify = reporting._verify_payloads
        staging_paths = []

        def corrupt_then_verify(staging, files):
            staging_paths.append(staging)
            with (staging / 'score_per_user.csv').open('ab') as stream:
                stream.write(b'corrupted after checksums\n')
            return original_verify(staging, files)

        with patch.object(reporting, '_verify_payloads', side_effect=corrupt_then_verify):
            with self.assertRaisesRegex(DataValidationError, 'Payload verification failed'):
                self.save()
        self.assertEqual(len(staging_paths), 1)
        self.assertFalse(staging_paths[0].exists())
        self.assert_not_published()

    def test_invalid_public_arguments_are_rejected_before_writing(self):
        report = self.report()
        config = self.config(report)
        for reports in ([], (), None, 'report', {}, set()):
            with self.subTest(reports=reports):
                with self.assertRaises(InvalidParameterError):
                    reporting.save_evaluation_reports(reports, self.destination, config)
                self.assert_not_published()
        with self.assertRaises(DataValidationError):
            reporting.save_evaluation_reports([report.ranking_result], self.destination, config)
        with self.assertRaises(InvalidParameterError):
            reporting.save_evaluation_reports([report], '   ', config)
        with self.assertRaises(InvalidParameterError):
            reporting.save_evaluation_reports([report], self.destination, None)
        self.assert_not_published()

    def test_fit_provenance_and_pretrained_checksums_must_be_consistent(self):
        report = self.report()
        cases = (
            'missing_artifact_checksums', 'path_traversal', 'invalid_hash',
            'pretrained_fit_flag', 'pretrained_fit_duration',
            'trained_negative_duration', 'trained_boolean_duration', 'trained_without_fit_capability',
        )
        for case in cases:
            with self.subTest(case=case):
                config = self.config(report)
                model = config['models'][report.ranking_result.model_name]
                if case == 'missing_artifact_checksums':
                    model['artifact_checksums'] = {}
                elif case == 'path_traversal':
                    model['artifact_checksums'] = {'../model.npz': 'c' * 64}
                elif case == 'invalid_hash':
                    model['artifact_checksums'] = {'model.npz': 'not-a-checksum'}
                elif case == 'pretrained_fit_flag':
                    model['fit_performed'] = True
                elif case == 'pretrained_fit_duration':
                    model['fit_seconds'] = 0.0
                else:
                    model['model_spec'].update(mode='train', artifact_path=None)
                    model.update(fit_performed=True, fit_seconds=1.0, artifact_checksums={})
                    if case == 'trained_negative_duration':
                        model['fit_seconds'] = -1.0
                    elif case == 'trained_boolean_duration':
                        model['fit_seconds'] = True
                    else:
                        model['capabilities']['can_fit'] = False
                with self.assertRaises(DataValidationError):
                    self.save(report, config=config)
                self.assert_not_published()


if __name__ == '__main__':
    unittest.main()
