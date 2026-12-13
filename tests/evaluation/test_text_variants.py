"""Feature orchestration tests with explicit fake public Data/Model owners.

The owners below are small test doubles. They do not implement or certify the
production quality filter or encoder. Fixtures use canonical physical payloads
so the orchestration layer's own identity and file checks remain meaningful.
"""
from dataclasses import replace
from hashlib import sha256
import importlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks import feature_artifacts
from benchmarks.legacy_adapter import LegacyPrepared
from tests.evaluation.helpers import make_legacy_fixture, make_splits
from src.contracts.dto import ItemFeatures, ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, EmptyDatasetError
from src.contracts.extensions import (
    ArtifactRef, BenchmarkVariantSpec, DatasetBundle, DatasetManifest,
    FeatureBuildSpec, ItemFeatureBundle, ItemFeatureManifest, ModelSpec,
    ReviewCapSpec, ReviewDecision, ReviewEvidence, ReviewQualityConfig,
    ReviewQualityReport, ReviewSelection, SourceArtifact, canonical_sha256, to_jsonable,
)


BAD = (ConfigurationError, DataValidationError)


def json_bytes(value):
    return (json.dumps(to_jsonable(value), sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def jsonl_bytes(records):
    return b''.join(json_bytes(record) for record in records)


def array_bytes(values):
    stream = BytesIO()
    np.lib.format.write_array(stream, np.ascontiguousarray(values, dtype='<f8'),
                              version=(1, 0), allow_pickle=False)
    return stream.getvalue()


class FixtureEncoder:
    def __init__(self):
        self.calls = []
        self.closed = False

    def __call__(self, texts):
        self.calls.append(tuple(texts))
        return np.eye(len(texts), 2)

    def close(self):
        self.closed = True


class TextVariantTests(unittest.TestCase):
    def setUp(self):
        temporary_parent = Path(tempfile.gettempdir())
        if os.name == 'nt' and len(str(temporary_parent)) > 100:
            # Keep the full content hashes while shortening their ancestors.
            # Run unittest from the project root, as documented below.
            temporary_parent = Path.cwd()
        temporary = tempfile.TemporaryDirectory(prefix='tv_', dir=temporary_parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = self.root / 's'
        self.context = self.source_bundle()
        self.train = self.context.splits.train
        self.quality = ReviewQualityConfig(5, None, None, {}, None, 'keep')
        self.spec = FeatureBuildSpec(self.quality, ReviewCapSpec(1),
                                     'fixture-encoder', 'immutable-fixture-r1', {'normalize': True})
        self.variant = BenchmarkVariantSpec(
            'text_fixture', ModelSpec('text_bpr', 'Text fixture', '1', {}, 'train'), self.spec)
        self.encoder = FixtureEncoder()
        self.selection_files = {}
        self.feature_files = {}
        self.data_owner = SimpleNamespace(
            select_train_reviews=Mock(side_effect=self.select_reviews),
            save_review_selection=Mock(side_effect=self.save_selection),
            load_review_selection=Mock(side_effect=self.load_selection),
            validate_review_quality_config=Mock(return_value=None),
            load_train_review_evidence=Mock(return_value=()),
        )
        self.model_owner = SimpleNamespace(
            build_selected_item_features=Mock(side_effect=self.build_features),
            validate_item_feature_bundle=Mock(side_effect=self.validate_features),
            save_item_feature_bundle=Mock(side_effect=self.save_features),
            load_item_feature_bundle=Mock(side_effect=self.load_features),
            validate_feature_encoder_spec=Mock(return_value=None),
            load_frozen_feature_encoder=Mock(side_effect=self.load_encoder),
        )
        self.artifact_owner = SimpleNamespace(validate_dataset_bundle=Mock(return_value=None))
        self.owner_modules = {
            'src.data.artifacts': self.artifact_owner,
            'src.data.review_quality': self.data_owner,
            'src.models.text_features': self.model_owner,
        }
        real_import = importlib.import_module

        def owners(name, *args, **kwargs):
            return self.owner_modules[name] if name in self.owner_modules else real_import(name, *args, **kwargs)

        imported = patch.object(feature_artifacts, 'import_module', side_effect=owners)
        imported.start()
        self.addCleanup(imported.stop)

    def source_bundle(self):
        splits = make_splits()
        datasets = {name: getattr(splits, name) for name in ('train', 'validation', 'test')}
        counts, timestamps = {}, {}
        for name, dataset in datasets.items():
            rows = dataset.interactions
            counts[name] = {
                'interactions': len(rows), 'positive': sum(row.rating == 1. for row in rows),
                'negative': sum(row.rating == 0. for row in rows),
                'active_users': len({row.user_id for row in rows}),
                'reviews_with_text': len(tuple(dataset.iter_reviews())),
            }
            timestamps[name] = {'unit': 'unix_ms_utc', 'unknown_sentinel': 0,
                                'known_count': 0, 'unknown_count': len(rows),
                                'min_known_ms': None, 'max_known_ms': None}
        preprocessing = {name: 'explicit-synthetic-fixture' for name in (
            'label_policy', 'id_normalization', 'dedup_policy', 'input_order',
            'timestamp_conversion', 'review_alignment', 'mapping_filter')}
        preprocessing.update(timestamp_source=['fixture_timestamp'],
                             native_fingerprint_abi='numpy_i8_f8_little_endian_v1')
        split = {'strategy': 'random', 'scope': 'per_user', 'split_size_rule': 'fixture',
                 'val_ratio': .15, 'test_ratio': .15, 'split_seed': 42,
                 'min_interactions': 1, 'temporal': None}
        source_payload = jsonl_bytes(splits.train.interactions)
        (self.root / 'fixture_train_interactions.jsonl').write_bytes(source_payload)
        source_artifact = SourceArtifact('fixture-train', 'train_interactions',
                                         sha256(source_payload).hexdigest(), len(source_payload))
        manifest = DatasetManifest(
            'dataset_bundle/2.0', 'b' * 64, '1' * 40, (source_artifact,), preprocessing, split,
            splits.train.num_users, splits.train.num_items, splits.train.mapping_fingerprint,
            splits.train.fingerprint, {name: data.fingerprint for name, data in datasets.items()},
            {name: data.review_fingerprint for name, data in datasets.items()}, counts, timestamps,
            canonical_sha256(tuple(splits.train.item_mapper.raw_ids)), ())
        payload = to_jsonable(manifest)
        payload.pop('bundle_fingerprint')
        return DatasetBundle(splits, replace(manifest, bundle_fingerprint=canonical_sha256(payload)))

    def make_selection(self, quality=None, evidence=(), *, wrong_bundle=False, empty=False):
        quality = self.quality if quality is None else quality
        reviews = tuple(sorted(self.train.iter_reviews(), key=lambda row: (row.item_id, row.user_id)))
        evidence = tuple(sorted(evidence, key=lambda row: (row.item_id, row.user_id)))
        known = {(row.user_id, row.item_id) for row in evidence if row.playtime_minutes is not None}
        selected = () if empty else reviews
        decisions = tuple(ReviewDecision(
            row.user_id, row.item_id, row.timestamp, sha256(row.text.encode('utf-8')).hexdigest(),
            not empty, ('too_short',) if empty else (), (row.user_id, row.item_id) not in known,
        ) for row in reviews)
        availability = {'availability_verified': False, 'scope': 'synthetic-random-fixture'}
        quality_hash = canonical_sha256({'schema': 'review_quality/1', 'config': quality})
        evidence_hash = canonical_sha256({
            'schema': 'review_evidence/1', 'mapping_fingerprint': self.train.mapping_fingerprint,
            'train_fingerprint': self.train.fingerprint, 'source_review_fingerprint': self.train.review_fingerprint,
            'records': evidence,
        })
        bundle_hash = 'd' * 64 if wrong_bundle else self.context.manifest.bundle_fingerprint
        identity = {
            'schema': 'review_selection/2.1', 'source_bundle_fingerprint': bundle_hash,
            'mapping_fingerprint': self.train.mapping_fingerprint, 'train_fingerprint': self.train.fingerprint,
            'source_review_fingerprint': self.train.review_fingerprint,
            'quality_config_fingerprint': quality_hash, 'evidence_fingerprint': evidence_hash,
            'availability_validation': availability, 'records': selected,
        }
        items = len({row.item_id for row in selected})
        report = ReviewQualityReport(len(reviews), len(selected), len(reviews) - len(selected),
                                     {'too_short': len(reviews)} if empty else {},
                                     sum(row.missing_playtime for row in decisions),
                                     items, self.train.num_items - items)
        return ReviewSelection(
            selected, self.train.mapping_fingerprint, self.train.fingerprint, self.train.review_fingerprint,
            quality, quality_hash, evidence_hash, canonical_sha256(identity), report, decisions,
            evidence, bundle_hash, availability)

    def select_reviews(self, train, quality, *, evidence=(), dataset_manifest=None):
        self.assertIs(train, self.train)
        self.assertEqual(dataset_manifest, self.context.manifest)
        return self.make_selection(quality, evidence)

    def write_immutable(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self.assertEqual(path.read_bytes(), payload)
        else:
            path.write_bytes(payload)

    def save_selection(self, selection, *, artifact_store_root):
        folder = Path(artifact_store_root) / 'review_selections' / selection.selection_fingerprint
        payloads = []
        for name, filename, records, role in (
            ('selection', 'selection.jsonl', selection.records, 'selected_train_reviews'),
            ('evidence', 'evidence.jsonl', selection.evidence, 'review_evidence'),
            ('decisions', 'decisions.jsonl', selection.decisions, 'review_decisions'),
        ):
            payload = jsonl_bytes(records)
            self.write_immutable(folder / filename, payload)
            payloads.append(ArtifactRef(name, role, filename, sha256(payload).hexdigest(), len(payload), len(records)))
        manifest = {
            'schema_version': 'review_selection/2.1', 'identity_profile': 'native_dataset_v1',
            **{name: getattr(selection, name) for name in (
                'source_bundle_fingerprint', 'mapping_fingerprint', 'train_fingerprint',
                'source_review_fingerprint', 'quality_config', 'quality_config_fingerprint',
                'evidence_fingerprint', 'selection_fingerprint', 'availability_validation', 'report')},
            'payloads': tuple(payloads),
        }
        path = folder / 'selection_manifest.json'
        self.write_immutable(path, json_bytes(manifest))
        self.selection_files[path.resolve()] = selection
        return path

    def load_selection(self, path, train):
        self.assertIs(train, self.train)
        return self.selection_files[Path(path).resolve()]

    def selection_ref(self, path):
        payload = Path(path).read_bytes()
        return ArtifactRef('quality', 'review_selection_manifest',
                           Path(path).resolve().relative_to(self.store.resolve()).as_posix(),
                           sha256(payload).hexdigest(), len(payload))

    def make_features(self, selection, quality_ref, spec=None):
        spec = self.spec if spec is None else spec
        records = tuple(sorted(selection.records, key=lambda row: (row.item_id, row.user_id)))
        matrix = np.zeros((self.train.num_items, 2), dtype='<f8')
        for index, row in enumerate(records):
            matrix[row.item_id, index % 2] = 1.
        raw_hash = sha256(matrix.tobytes(order='C')).hexdigest()
        npy, reviews = array_bytes(matrix), jsonl_bytes(records)
        features = ItemFeatures(matrix, tuple(self.train.item_mapper.raw_ids), self.train.mapping_fingerprint,
                                self.train.fingerprint, self.train.review_fingerprint,
                                f'{spec.encoder_name}@{spec.encoder_revision}')
        manifest = ItemFeatureManifest(
            'f' * 64, self.train.mapping_fingerprint, self.train.fingerprint, self.train.review_fingerprint,
            selection.selection_fingerprint, canonical_sha256(records), spec, self.train.num_items, 2, '<f8', raw_hash,
            quality_ref, ArtifactRef('matrix', 'features', 'features.npy', sha256(npy).hexdigest(), len(npy), self.train.num_items),
            ArtifactRef('reviews', 'selected_reviews', 'selected_reviews.jsonl', sha256(reviews).hexdigest(), len(reviews), len(records)))
        payload = to_jsonable(manifest)
        payload.pop('feature_artifact_id')
        manifest = replace(manifest, feature_artifact_id=canonical_sha256(payload))
        return ItemFeatureBundle(features, manifest, records)

    def load_encoder(self, spec):
        return self.encoder, {'encoder_name': spec.encoder_name, 'encoder_revision': spec.encoder_revision,
                              'encoder_options': to_jsonable(spec.encoder_options)}

    def build_features(self, train, selection, encode_batch, *, cap_spec, artifact_store_root,
                       quality_selection_ref, encoder_name, encoder_revision, encoder_options, batch_size=32):
        self.assertIs(train, self.train)
        self.assertEqual(cap_spec, self.spec.cap)
        if not selection.records:
            raise EmptyDatasetError('Synthetic owner has no selected text to encode')
        encode_batch([row.text for row in selection.records])
        return self.make_features(selection, quality_selection_ref)

    def validate_features(self, bundle, train, selection, expected_spec):
        self.assertIs(train, self.train)
        if bundle.manifest.build_spec != expected_spec:
            raise DataValidationError('Synthetic owner expected-spec mismatch')
        self.assertEqual(selection.selection_fingerprint, bundle.manifest.quality_selection_fingerprint)

    def save_features(self, bundle, *, artifact_store_root):
        folder = Path(artifact_store_root) / 'item_features' / bundle.manifest.feature_artifact_id
        self.write_immutable(folder / 'features.npy', array_bytes(bundle.features.values))
        self.write_immutable(folder / 'selected_reviews.jsonl', jsonl_bytes(bundle.selected_reviews))
        path = folder / 'feature_manifest.json'
        self.write_immutable(path, json_bytes(bundle.manifest))
        self.feature_files[path.resolve()] = bundle
        return path

    def load_features(self, path, train, expected_spec, *, artifact_store_root):
        self.assertIs(train, self.train)
        self.assertEqual(Path(artifact_store_root).resolve(), self.store.resolve())
        return self.feature_files[Path(path).resolve()]

    def seed_artifacts(self):
        selection = self.make_selection()
        selection_path = self.save_selection(selection, artifact_store_root=self.store)
        bundle = self.make_features(selection, self.selection_ref(selection_path))
        return bundle, self.save_features(bundle, artifact_store_root=self.store)

    def prepare(self, variant=None, **kwargs):
        return feature_artifacts.prepare_variant_features(
            self.variant if variant is None else variant, self.context,
            artifact_store_root=self.store, **kwargs)

    def build_with_spec(self, spec, variant_id):
        self.spec = spec
        self.encoder = FixtureEncoder()
        return self.prepare(replace(self.variant, variant_id=variant_id, feature_build=spec))

    def source_snapshot(self):
        return tuple(
            (
                name, dataset.interactions, tuple(dataset.iter_reviews()),
                dataset.mapping_fingerprint, dataset.fingerprint, dataset.review_fingerprint,
            )
            for name in ('train', 'validation', 'test')
            for dataset in (getattr(self.context.splits, name),)
        )

    def review_evidence(self, **changes):
        values = dict(
            user_id=0, item_id=0, source_event_id='fixture-event-0-0',
            source_artifact_sha256=self.context.manifest.source_artifacts[0].sha256,
            review_timestamp_ms=0, playtime_minutes=10.0,
            playtime_source_field='playtime', playtime_source_unit='minutes',
            playtime_basis='at_review', playtime_available_at_ms=0,
        )
        values.update(changes)
        return ReviewEvidence(**values)

    def reidentify_selection(self, selection, **changes):
        # Attack fixtures may be locally valid and have self-consistent hashes;
        # the orchestrator must still bind every record to its original TRAIN row.
        selection = replace(selection, **changes)
        identity = {
            'schema': 'review_selection/2.1',
            'source_bundle_fingerprint': selection.source_bundle_fingerprint,
            'mapping_fingerprint': selection.mapping_fingerprint,
            'train_fingerprint': selection.train_fingerprint,
            'source_review_fingerprint': selection.source_review_fingerprint,
            'quality_config_fingerprint': selection.quality_config_fingerprint,
            'evidence_fingerprint': selection.evidence_fingerprint,
            'availability_validation': selection.availability_validation,
            'records': selection.records,
        }
        return replace(selection, selection_fingerprint=canonical_sha256(identity))

    def test_nontext_and_pretrained_without_feature_dependency_are_noops(self):
        legacy = LegacyPrepared.load(make_legacy_fixture(self.root / 'legacy')['prepared_dir'])
        for context in (self.context, legacy):
            for model in (ModelSpec('bpr', 'BPR', '1', {}, 'train'),
                          ModelSpec('text_bpr', 'Text', '1', {}, 'pretrained', 'fixture-model')):
                variant = BenchmarkVariantSpec('noop', model)
                self.assertIsNone(feature_artifacts.preflight_variant_features(
                    variant, context, artifact_store_root=self.store))
                self.assertEqual(feature_artifacts.prepare_variant_features(
                    variant, context, artifact_store_root=self.store), (None, {}))
        self.model_owner.load_frozen_feature_encoder.assert_not_called()
        self.artifact_owner.validate_dataset_bundle.assert_not_called()

    def test_build_preflight_validates_without_selecting_loading_encoder_or_writing(self):
        feature_artifacts.preflight_variant_features(self.variant, self.context, artifact_store_root=self.store)
        self.artifact_owner.validate_dataset_bundle.assert_called()
        self.data_owner.validate_review_quality_config.assert_called()
        self.model_owner.validate_feature_encoder_spec.assert_called()
        for name in ('select_train_reviews', 'save_review_selection'):
            getattr(self.data_owner, name).assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()
        self.model_owner.build_selected_item_features.assert_not_called()
        self.assertFalse(self.store.exists())

    def test_build_uses_public_owners_and_preserves_source_reviews_and_interactions(self):
        before = (self.train.interactions, tuple(self.train.iter_reviews()), self.train.review_fingerprint)
        bundle, metadata = self.prepare()
        self.assertIsInstance(bundle, ItemFeatureBundle)
        self.assertTrue(any(row.rating == 0. for row in bundle.selected_reviews))
        self.assertEqual(metadata['feature_source'], 'built')
        self.assertEqual(metadata['feature_artifact_id'], bundle.manifest.feature_artifact_id)
        self.assertEqual(metadata['post_cap_review_count'], 2)
        self.assertEqual((metadata['items_with_text'], metadata['items_without_text']), (2, 4))
        self.assertEqual(metadata['source_review_fingerprint'], self.train.review_fingerprint)
        self.assertEqual(bundle.features.text_fingerprint, self.train.review_fingerprint)
        self.assertTrue(self.encoder.closed)
        self.assertEqual((self.train.interactions, tuple(self.train.iter_reviews()), self.train.review_fingerprint), before)
        self.assertEqual(sha256(Path(metadata['feature_manifest_path']).read_bytes()).hexdigest(),
                         metadata['feature_manifest_sha256'])
        json.dumps(metadata, allow_nan=False)

    def test_wrong_quality_reference_is_rejected_before_feature_publication(self):
        def wrong_reference(*args, **kwargs):
            bundle = self.build_features(*args, **kwargs)
            reference = replace(bundle.manifest.quality_selection_ref, sha256='0' * 64)
            manifest = replace(bundle.manifest, quality_selection_ref=reference)
            payload = to_jsonable(manifest)
            payload.pop('feature_artifact_id')
            manifest = replace(manifest, feature_artifact_id=canonical_sha256(payload))
            return replace(bundle, manifest=manifest)
        self.model_owner.build_selected_item_features.side_effect = wrong_reference
        with self.assertRaises(DataValidationError):
            self.prepare()
        self.model_owner.save_item_feature_bundle.assert_not_called()
        self.assertTrue(self.encoder.closed)

    def test_malformed_encoder_info_still_closes_the_loaded_encoder(self):
        self.model_owner.load_frozen_feature_encoder.side_effect = lambda spec: (self.encoder, None)
        with self.assertRaises(ConfigurationError):
            self.prepare()
        self.assertTrue(self.encoder.closed)
        self.model_owner.build_selected_item_features.assert_not_called()
        self.model_owner.save_item_feature_bundle.assert_not_called()

    def test_encoder_provenance_uses_the_validated_snapshot(self):
        info = {'encoder_name': self.spec.encoder_name, 'encoder_revision': self.spec.encoder_revision,
                'encoder_options': to_jsonable(self.spec.encoder_options)}
        original_close = self.encoder.close
        def changed_info_on_close():
            info['encoder_revision'] = 'changed-after-validation'
            original_close()
        self.encoder.close = changed_info_on_close
        self.model_owner.load_frozen_feature_encoder.side_effect = lambda spec: (self.encoder, info)
        _, metadata = self.prepare()
        self.assertEqual(metadata['encoder_info']['encoder_revision'], self.spec.encoder_revision)
        self.assertEqual(info['encoder_revision'], 'changed-after-validation')

    def test_load_existing_bundle_uses_no_selector_builder_or_encoder_api(self):
        expected, path = self.seed_artifacts()
        variant = replace(self.variant, feature_artifact_path=str(path))
        for name in ('select_train_reviews', 'save_review_selection', 'validate_review_quality_config'):
            setattr(self.data_owner, name, None)
        for name in ('build_selected_item_features', 'validate_feature_encoder_spec', 'load_frozen_feature_encoder'):
            setattr(self.model_owner, name, None)
        actual, metadata = self.prepare(variant)
        self.assertEqual(actual.manifest, expected.manifest)
        self.assertEqual(metadata['feature_source'], 'loaded')
        self.assertNotIn('encoder_info', metadata)
        self.assertEqual(self.encoder.calls, [])
        self.data_owner.load_review_selection.assert_called()
        self.model_owner.validate_item_feature_bundle.assert_called()

    def test_explicit_evidence_is_forwarded_without_loading_other_evidence(self):
        evidence = (ReviewEvidence(
            user_id=0, item_id=0, source_event_id='fixture-event-0-0',
            source_artifact_sha256=self.context.manifest.source_artifacts[0].sha256,
            review_timestamp_ms=0, playtime_minutes=10., playtime_source_field='playtime',
            playtime_source_unit='minutes', playtime_basis='at_review', playtime_available_at_ms=0,
        ),)
        _, metadata = self.prepare(evidence=evidence)
        self.data_owner.load_train_review_evidence.assert_not_called()
        self.assertEqual(self.data_owner.select_train_reviews.call_args.kwargs['evidence'], evidence)
        self.assertEqual(metadata['evidence_count'], 1)

    def test_optional_evidence_loader_or_genuine_missing_evidence_is_supported(self):
        self.prepare()
        self.data_owner.load_train_review_evidence.assert_called()
        self.data_owner.load_train_review_evidence = None
        self.encoder = FixtureEncoder()
        _, metadata = self.prepare()
        self.assertEqual(metadata['evidence_count'], 0)
        self.assertEqual(self.data_owner.select_train_reviews.call_args.kwargs['evidence'], ())

    def test_missing_build_owner_api_is_a_clear_error_before_selection_or_writes(self):
        self.model_owner.validate_feature_encoder_spec = None
        with self.assertRaises(ConfigurationError):
            self.prepare()
        self.data_owner.select_train_reviews.assert_not_called()
        self.assertFalse(self.store.exists())

    def test_empty_quality_selection_does_not_fall_back_to_unfiltered_text(self):
        quality = replace(self.quality, min_text_chars=1000)
        variant = replace(self.variant, feature_build=replace(self.spec, quality=quality))
        self.data_owner.select_train_reviews.side_effect = lambda *args, **kwargs: self.make_selection(quality, empty=True)
        with self.assertRaises(EmptyDatasetError):
            self.prepare(variant)
        self.assertEqual(list(self.store.rglob('feature_manifest.json')) if self.store.exists() else [], [])

    def test_encoder_is_closed_when_the_public_builder_fails(self):
        self.model_owner.build_selected_item_features.side_effect = DataValidationError('Synthetic owner build error')
        with self.assertRaises(DataValidationError):
            self.prepare()
        self.assertTrue(self.encoder.closed)
        self.assertEqual(list(self.store.rglob('feature_manifest.json')), [])

    def test_selection_from_another_source_bundle_is_rejected_before_saving(self):
        self.data_owner.select_train_reviews.side_effect = lambda *args, **kwargs: self.make_selection(wrong_bundle=True)
        with self.assertRaises(BAD):
            self.prepare()
        self.data_owner.save_review_selection.assert_not_called()

    def test_loaded_features_must_match_the_requested_expected_build_spec(self):
        _, path = self.seed_artifacts()
        changed = replace(self.spec, cap=ReviewCapSpec(2))
        variant = replace(self.variant, feature_build=changed, feature_artifact_path=str(path))
        with self.assertRaises(BAD):
            self.prepare(variant)
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_modified_matrix_or_review_payload_is_rejected_even_if_owner_returns_a_dto(self):
        _, path = self.seed_artifacts()
        variant = replace(self.variant, feature_artifact_path=str(path))
        for filename in ('features.npy', 'selected_reviews.jsonl'):
            payload = path.parent / filename
            original = payload.read_bytes()
            try:
                payload.write_bytes(original + b'changed')
                with self.subTest(filename=filename), self.assertRaises(BAD):
                    self.prepare(variant)
            finally:
                payload.write_bytes(original)

    def test_explicit_feature_path_must_stay_inside_the_expected_store_layout(self):
        _, path = self.seed_artifacts()
        for target in (self.root / 'outside' / 'feature_manifest.json', self.store / 'wrong' / 'feature_manifest.json'):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            variant = replace(self.variant, feature_artifact_path=str(target))
            with self.subTest(target=target), self.assertRaises(BAD):
                self.prepare(variant)

    def test_pretrained_explicit_feature_audit_is_rejected_until_owner_loader_exists(self):
        _, path = self.seed_artifacts()
        variant = BenchmarkVariantSpec('pretrained', ModelSpec(
            'text_bpr', 'Saved text', '1', {}, 'pretrained', 'fixture-model'),
            feature_artifact_path=str(path))
        with self.assertRaises(ConfigurationError):
            self.prepare(variant)
        self.model_owner.load_item_feature_bundle.assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_duplicate_selection_payload_references_are_rejected(self):
        bundle, _ = self.seed_artifacts()
        quality_path = self.store / bundle.manifest.quality_selection_ref.relative_path
        manifest = json.loads(quality_path.read_text(encoding='utf-8'))
        manifest['payloads'].append(dict(manifest['payloads'][0]))
        payload = json_bytes(manifest)
        quality_path.write_bytes(payload)
        reference = replace(bundle.manifest.quality_selection_ref,
                            sha256=sha256(payload).hexdigest(), size_bytes=len(payload))
        changed = replace(bundle.manifest, quality_selection_ref=reference)
        data = to_jsonable(changed)
        data.pop('feature_artifact_id')
        changed = replace(changed, feature_artifact_id=canonical_sha256(data))
        corrupted = replace(bundle, manifest=changed)
        path = self.save_features(corrupted, artifact_store_root=self.store)
        with self.assertRaises(BAD):
            self.prepare(replace(self.variant, feature_artifact_path=str(path)))

    def test_forged_reference_traversal_is_revalidated_before_resolving_files(self):
        bundle, _ = self.seed_artifacts()
        reference = replace(bundle.manifest.quality_selection_ref)
        object.__setattr__(reference, 'relative_path', '../outside_selection_manifest.json')
        changed = replace(bundle.manifest, quality_selection_ref=reference)
        data = to_jsonable(changed)
        data.pop('feature_artifact_id')
        changed = replace(changed, feature_artifact_id=canonical_sha256(data))
        path = self.save_features(replace(bundle, manifest=changed), artifact_store_root=self.store)
        with self.assertRaises(BAD):
            self.prepare(replace(self.variant, feature_artifact_path=str(path)))

    def test_cap_only_change_reuses_quality_identity_but_changes_feature_identity(self):
        before = self.source_snapshot()
        original = self.spec
        first, first_meta = self.build_with_spec(original, 'cap_one')
        changed = replace(original, cap=ReviewCapSpec(2))
        second, second_meta = self.build_with_spec(changed, 'cap_two')
        self.assertEqual(
            first.manifest.quality_selection_fingerprint,
            second.manifest.quality_selection_fingerprint,
        )
        self.assertEqual(first.manifest.quality_selection_ref, second.manifest.quality_selection_ref)
        self.assertNotEqual(first.manifest.feature_artifact_id, second.manifest.feature_artifact_id)
        self.assertEqual(first_meta['quality_selection_manifest_path'], second_meta['quality_selection_manifest_path'])
        self.assertEqual(
            self.model_owner.build_selected_item_features.call_args.kwargs['cap_spec'], changed.cap
        )
        # This fixture has one review per item. Both caps legitimately retain
        # the same records; this tests configuration identity, not cap sampling.
        self.assertEqual(first.selected_reviews, second.selected_reviews)
        np.testing.assert_array_equal(first.features.values, second.features.values)
        self.assertEqual(self.source_snapshot(), before)

    def test_quality_only_change_changes_selection_and_feature_identity(self):
        before = self.source_snapshot()
        original = self.spec
        first, _ = self.build_with_spec(original, 'quality_five')
        changed = replace(original, quality=replace(original.quality, min_text_chars=6))
        second, metadata = self.build_with_spec(changed, 'quality_six')
        self.assertNotEqual(
            first.manifest.quality_selection_fingerprint,
            second.manifest.quality_selection_fingerprint,
        )
        self.assertNotEqual(first.manifest.feature_artifact_id, second.manifest.feature_artifact_id)
        self.assertEqual(self.data_owner.select_train_reviews.call_args.args[1], changed.quality)
        self.assertEqual(metadata['build_spec'], to_jsonable(changed))
        self.assertEqual(first.selected_reviews, second.selected_reviews)
        self.assertEqual(first.features.text_fingerprint, second.features.text_fingerprint)
        self.assertEqual(self.source_snapshot(), before)

    def test_variant_name_changes_do_not_change_feature_identity(self):
        first, first_meta = self.prepare()
        self.encoder = FixtureEncoder()
        renamed = replace(
            self.variant, variant_id='renamed_variant',
            model=replace(self.variant.model, display_name='Another TextBPR name'),
        )
        second, second_meta = self.prepare(renamed)
        self.assertEqual(first.manifest, second.manifest)
        self.assertEqual(first_meta['feature_manifest_path'], second_meta['feature_manifest_path'])
        self.assertEqual(first_meta['feature_manifest_sha256'], second_meta['feature_manifest_sha256'])
        self.assertTrue(self.encoder.closed)

    def test_pinned_encoder_revision_and_options_are_part_of_feature_identity(self):
        before = self.source_snapshot()
        original = self.spec
        baseline, _ = self.build_with_spec(original, 'baseline_encoder')
        changes = (
            replace(original, encoder_revision='immutable-fixture-r2'),
            replace(original, encoder_options={'normalize': False, 'batch_size': 7}),
        )
        identities = {baseline.manifest.feature_artifact_id}
        for index, spec in enumerate(changes):
            with self.subTest(spec=spec):
                bundle, metadata = self.build_with_spec(spec, f'encoder_variant_{index}')
                identities.add(bundle.manifest.feature_artifact_id)
                self.assertEqual(
                    bundle.manifest.quality_selection_fingerprint,
                    baseline.manifest.quality_selection_fingerprint,
                )
                forwarded = self.model_owner.build_selected_item_features.call_args.kwargs
                self.assertEqual(forwarded['encoder_name'], spec.encoder_name)
                self.assertEqual(forwarded['encoder_revision'], spec.encoder_revision)
                self.assertEqual(forwarded['encoder_options'], spec.encoder_options)
                self.assertEqual(forwarded['batch_size'], spec.encoder_options.get('batch_size', 32))
                self.assertEqual(metadata['encoder_info']['encoder_revision'], spec.encoder_revision)
        self.assertEqual(len(identities), 3)
        self.assertEqual(self.source_snapshot(), before)

    def test_loading_cache_with_different_explicit_evidence_is_rejected(self):
        _, path = self.seed_artifacts()
        before = path.read_bytes()
        variant = replace(self.variant, feature_artifact_path=str(path))
        with self.assertRaisesRegex(DataValidationError, 'supplied evidence records'):
            self.prepare(variant, evidence=(self.review_evidence(),))
        self.assertEqual(path.read_bytes(), before)
        self.data_owner.select_train_reviews.assert_not_called()
        self.model_owner.load_item_feature_bundle.assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_invalid_evidence_is_rejected_before_selection_or_encoding(self):
        valid = self.review_evidence()
        invalid = (
            (valid, valid),
            (self.review_evidence(user_id=self.train.num_users),),
            (self.review_evidence(item_id=self.train.num_items),),
            (self.review_evidence(source_artifact_sha256='f' * 64),),
            ({'user_id': 0, 'item_id': 0},),
            (record for record in (valid,)),
        )
        for evidence in invalid:
            with self.subTest(evidence=type(evidence).__name__):
                with self.assertRaises(DataValidationError):
                    self.prepare(evidence=evidence)
                self.data_owner.select_train_reviews.assert_not_called()
                self.model_owner.load_frozen_feature_encoder.assert_not_called()
                self.assertFalse(self.store.exists())

    def test_held_out_review_evidence_cannot_be_attached_to_train_selection(self):
        # (user 0, item 4) is a validation interaction, not a TRAIN review.
        evidence = (self.review_evidence(item_id=4, source_event_id='held-out-fixture-event'),)
        with self.assertRaisesRegex(DataValidationError, 'original TRAIN review event'):
            self.prepare(evidence=evidence)
        self.data_owner.save_review_selection.assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_selected_train_text_cannot_be_rewritten_even_with_new_hashes(self):
        selection = self.make_selection()
        original = selection.records[0]
        forged_record = replace(original, text='Text rewritten by a broken selector')
        records = (forged_record, *selection.records[1:])
        decisions = tuple(
            replace(decision, source_text_sha256=sha256(forged_record.text.encode('utf-8')).hexdigest())
            if (decision.user_id, decision.item_id) == (original.user_id, original.item_id)
            else decision
            for decision in selection.decisions
        )
        forged = self.reidentify_selection(selection, records=records, decisions=decisions)
        self.data_owner.select_train_reviews.side_effect = lambda *args, **kwargs: forged
        with self.assertRaisesRegex(DataValidationError, 'source review timestamp/text'):
            self.prepare()
        self.data_owner.save_review_selection.assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_held_out_review_cannot_replace_train_review_even_with_consistent_hashes(self):
        selection = self.make_selection()
        held_out = ReviewRecord(0, 4, 1.0, 0, 'Held-out validation text fixture')
        records = tuple(sorted((selection.records[1], held_out), key=lambda row: (row.item_id, row.user_id)))
        decisions = tuple(
            ReviewDecision(
                row.user_id, row.item_id, row.timestamp,
                sha256(row.text.encode('utf-8')).hexdigest(), True, (), True,
            )
            for row in records
        )
        forged = self.reidentify_selection(selection, records=records, decisions=decisions)
        self.data_owner.select_train_reviews.side_effect = lambda *args, **kwargs: forged
        with self.assertRaisesRegex(DataValidationError, 'exactly all original TRAIN reviews'):
            self.prepare()
        self.data_owner.save_review_selection.assert_not_called()
        self.model_owner.load_frozen_feature_encoder.assert_not_called()

    def test_owner_cannot_mutate_train_validation_or_test_during_feature_build(self):
        for split_name in ('train', 'validation', 'test'):
            with self.subTest(split=split_name):
                dataset = getattr(self.context.splits, split_name)
                original_rows = dataset.interactions
                self.encoder = FixtureEncoder()

                def broken_builder(*args, **kwargs):
                    bundle = self.build_features(*args, **kwargs)
                    row = replace(original_rows[0], rating=1.0 - original_rows[0].rating)
                    object.__setattr__(dataset, 'interactions', (row, *original_rows[1:]))
                    return bundle

                self.model_owner.build_selected_item_features.side_effect = broken_builder
                try:
                    with self.assertRaises(DataValidationError):
                        self.prepare()
                    self.model_owner.save_item_feature_bundle.assert_not_called()
                    self.assertTrue(self.encoder.closed)
                finally:
                    object.__setattr__(dataset, 'interactions', original_rows)
        self.assertEqual(list(self.store.rglob('feature_manifest.json')), [])

    def test_wrong_loaded_encoder_identity_is_rejected_and_encoder_is_closed(self):
        for case in ('name', 'revision', 'options', 'resolved_revision'):
            with self.subTest(case=case):
                self.encoder = FixtureEncoder()
                info = {
                    'encoder_name': self.spec.encoder_name,
                    'encoder_revision': self.spec.encoder_revision,
                    'encoder_options': to_jsonable(self.spec.encoder_options),
                }
                if case == 'name':
                    info['encoder_name'] = 'another-encoder'
                elif case == 'revision':
                    info['encoder_revision'] = 'another-pinned-revision'
                elif case == 'options':
                    info['encoder_options'] = {'normalize': False}
                else:
                    info['resolved_revision'] = 'another-pinned-revision'
                self.model_owner.load_frozen_feature_encoder.side_effect = lambda spec: (self.encoder, info)
                with self.assertRaises(DataValidationError):
                    self.prepare()
                self.model_owner.build_selected_item_features.assert_not_called()
                self.model_owner.save_item_feature_bundle.assert_not_called()
                self.assertTrue(self.encoder.closed)

    def test_invalid_encoder_batch_size_fails_during_preflight(self):
        for size in (True, 0, -1, '2', 2.5):
            with self.subTest(batch_size=size):
                spec = replace(self.spec, encoder_options={'batch_size': size})
                variant = replace(self.variant, feature_build=spec)
                with self.assertRaises(ConfigurationError):
                    feature_artifacts.preflight_variant_features(
                        variant, self.context, artifact_store_root=self.store
                    )
                self.data_owner.select_train_reviews.assert_not_called()
                self.model_owner.load_frozen_feature_encoder.assert_not_called()
                self.assertFalse(self.store.exists())

    def test_wrong_npy_header_is_rejected_even_after_updating_file_hashes(self):
        bundle, _ = self.seed_artifacts()
        for case in ('float32', 'fortran', 'version_two'):
            with self.subTest(case=case):
                stream = BytesIO()
                matrix = bundle.features.values
                version = (1, 0)
                if case == 'float32':
                    matrix = np.ascontiguousarray(matrix, dtype='<f4')
                elif case == 'fortran':
                    matrix = np.asfortranarray(matrix)
                else:
                    version = (2, 0)
                np.lib.format.write_array(stream, matrix, version=version, allow_pickle=False)
                payload = stream.getvalue()
                reference = replace(
                    bundle.manifest.feature_matrix_ref,
                    sha256=sha256(payload).hexdigest(), size_bytes=len(payload),
                )
                manifest = replace(bundle.manifest, feature_matrix_ref=reference)
                declared = to_jsonable(manifest)
                declared.pop('feature_artifact_id')
                manifest = replace(manifest, feature_artifact_id=canonical_sha256(declared))
                folder = self.store / 'item_features' / manifest.feature_artifact_id
                self.write_immutable(folder / 'features.npy', payload)
                self.write_immutable(folder / 'selected_reviews.jsonl', jsonl_bytes(bundle.selected_reviews))
                path = folder / 'feature_manifest.json'
                self.write_immutable(path, json_bytes(manifest))
                with self.assertRaises(DataValidationError):
                    self.prepare(replace(self.variant, feature_artifact_path=str(path)))
                self.model_owner.load_item_feature_bundle.assert_not_called()
                self.model_owner.load_frozen_feature_encoder.assert_not_called()


if __name__ == '__main__':
    unittest.main()
