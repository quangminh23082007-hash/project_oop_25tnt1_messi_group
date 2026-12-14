"""Exercise real Model v2.1 features against explicit test-only Data boundaries.

The Data selection fixture does not claim to implement production review quality.
Model APIs, canonical persistence and orchestration run without model downloads.
"""
from dataclasses import replace
from hashlib import sha256
import importlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import feature_artifacts
from src.contracts.dto import Interaction, ReviewRecord
from src.contracts.exceptions import ConfigurationError, DataValidationError, EmptyDatasetError
from src.contracts.extensions import (
    ArtifactRef, BenchmarkVariantSpec, FeatureBuildSpec, ModelSpec, ReviewCapSpec,
    canonical_sha256, to_jsonable,
)
from src.models import feature_bundles as model_features
from src.models import text_features as public_features
from src.models.text_bpr import TextBPRMatrixFactorization
from tests.evaluation.helpers import FixtureDataset, FixtureMapper, make_splits
from tests.evaluation import test_text_variants as data_fixtures


BAD = (ConfigurationError, DataValidationError)
REVISION = "a" * 40
VECTORS = {"review east": [3., 0.], "review north": [0., 4.],
           "review west": [-2., 0.], "cancel east": [1., 0.],
           "cancel west": [-1., 0.], "negative south": [0., -2.]}


def encode(texts):
    return np.asarray([VECTORS[text] for text in texts])


class BackendEncoder:
    instances = []

    def __init__(self, model_name, *, revision, **options):
        self.info = {"resolved_revision": revision, "fixture": True}
        self.dimension = options.get("embedding_dimension") or 32
        self.calls = []
        self.instances.append(self)

    def encode(self, texts):
        self.calls.append(tuple(texts))
        result = np.zeros((len(texts), self.dimension))
        result[:, :2] = encode(texts)
        return result


class FeatureBundleModelTests(unittest.TestCase):
    def setUp(self):
        splits = make_splits()
        reviews = (
            ReviewRecord(0, 0, 1., 0, "review east"),
            ReviewRecord(1, 0, 0., 0, "review north"),
            ReviewRecord(2, 0, 1., 0, "review west"),
            ReviewRecord(3, 1, 1., 0, "cancel east"),
            ReviewRecord(4, 1, 0., 0, "cancel west"),
            ReviewRecord(0, 2, 0., 0, "negative south"),
        )
        train = FixtureDataset("train", tuple(Interaction(r.user_id, r.item_id, r.rating, r.timestamp)
                                             for r in reviews) + (Interaction(4, 3, 1.),),
                               FixtureMapper(("z-user", "a-user", "m-user", "b-user", "x-user")),
                               FixtureMapper(("z-game", "a-game", "m-game", "b-game", "x-game", "c-game")),
                               reviews)
        occupied = {(r.user_id, r.item_id) for r in train.interactions}
        validation = replace(splits.validation, user_mapper=train.user_mapper, item_mapper=train.item_mapper,
                             interactions=tuple(r for r in splits.validation.interactions
                                                if (r.user_id, r.item_id) not in occupied))
        occupied.update((r.user_id, r.item_id) for r in validation.interactions)
        test = replace(splits.test, user_mapper=train.user_mapper, item_mapper=train.item_mapper,
                       interactions=tuple(r for r in splits.test.interactions
                                          if (r.user_id, r.item_id) not in occupied))
        splits = replace(splits, train=train, validation=validation, test=test)
        # Reuse the existing explicit Data test owner's canonical manifest writer.
        # Replace its Model owner with the real module, never a mock Model API.
        self.data = data_fixtures.TextVariantTests(methodName="runTest")
        with patch("tests.evaluation.test_text_variants.make_splits", return_value=splits):
            self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.data.owner_modules["src.models.text_features"] = public_features
        real_import = importlib.import_module

        def data_boundary(name):
            if name == "src.data.review_quality":
                return self.data.data_owner
            return real_import(name)

        loader_patch = patch.object(model_features, "import_module", side_effect=data_boundary)
        loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.train, self.root, self.store = train, self.data.root, self.data.store
        self.selection = self.data.make_selection()
        self.selection_path = self.data.save_selection(self.selection, artifact_store_root=self.store)
        self.ref = self.data.selection_ref(self.selection_path)
        self.spec = FeatureBuildSpec(self.data.quality, ReviewCapSpec(None),
                                     "Qwen/Qwen3-Embedding-0.6B", REVISION, {"batch_size": 2})

    def build(self, *, spec=None, selection=None, encoder=encode, ref=None, train=None, batch=2):
        spec = self.spec if spec is None else spec
        return public_features.build_selected_item_features(
            self.train if train is None else train,
            self.selection if selection is None else selection, encoder,
            cap_spec=spec.cap, artifact_store_root=self.store,
            quality_selection_ref=self.ref if ref is None else ref,
            encoder_name=spec.encoder_name, encoder_revision=spec.encoder_revision,
            encoder_options=spec.encoder_options, batch_size=batch)

    def test_normalized_review_mean_negative_reviews_and_zero_items(self):
        bundle = self.build()
        # Per-review normalization precedes averaging: east and west cancel.
        np.testing.assert_allclose(bundle.features.values[0], [0., 1.])
        np.testing.assert_array_equal(bundle.features.values[1], [0., 0.])
        np.testing.assert_array_equal(bundle.features.values[2], [0., -1.])
        np.testing.assert_array_equal(bundle.features.values[3:], np.zeros((3, 2)))
        self.assertEqual(bundle.selected_reviews, tuple(sorted(self.selection.records,
                                                               key=lambda r: (r.item_id, r.user_id))))
        self.assertTrue(any(r.rating == 0 for r in bundle.selected_reviews))
        self.assertEqual(bundle.features.item_ids, self.train.item_mapper.raw_ids)
        self.assertEqual(bundle.manifest.training_review_fingerprint,
                         canonical_sha256(bundle.selected_reviews))
        with self.assertRaises(ValueError):
            bundle.features.values[0, 0] = 5

    def test_cap_policies_are_nested_batch_independent_and_raw_id_ordered(self):
        for policy in ("canonical_pair_order_v1", "seeded_hash_v1"):
            with self.subTest(policy=policy):
                outputs = [self.build(spec=replace(self.spec, cap=ReviewCapSpec(n, policy, 7)))
                           for n in (1, 2, None)]
                pairs = [{(r.user_id, r.item_id) for r in b.selected_reviews} for b in outputs]
                self.assertLessEqual(pairs[0], pairs[1])
                self.assertLessEqual(pairs[1], pairs[2])
                small_spec = replace(outputs[1].manifest.build_spec, encoder_options={"batch_size": 1})
                small = self.build(spec=small_spec, batch=1)
                self.assertEqual(small.selected_reviews, outputs[1].selected_reviews)
                self.assertEqual(small.manifest.training_review_fingerprint,
                                 outputs[1].manifest.training_review_fingerprint)
                # Physical batching is declared provenance, although it must
                # never alter which reviews the cap selects.
                self.assertNotEqual(small.manifest.feature_artifact_id, outputs[1].manifest.feature_artifact_id)
                np.testing.assert_array_equal(small.features.values, outputs[1].features.values)
                if policy == "canonical_pair_order_v1":
                    self.assertEqual([r.user_id for r in outputs[0].selected_reviews if r.item_id == 0], [1])
                else:
                    expected = min((r for r in self.selection.records if r.item_id == 0), key=lambda r: (
                        canonical_sha256({"seed": 7, "raw_user_id": self.train.user_mapper.to_raw(r.user_id),
                                          "raw_item_id": self.train.item_mapper.to_raw(r.item_id),
                                          "timestamp": r.timestamp,
                                          "source_text_sha256": sha256(r.text.encode()).hexdigest()}),
                        self.train.user_mapper.to_raw(r.user_id)))
                    self.assertIn(expected, outputs[0].selected_reviews)

    def test_roundtrip_is_immutable_and_load_never_uses_encoder(self):
        bundle = self.build()
        path = public_features.save_item_feature_bundle(bundle, artifact_store_root=self.store)
        before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
        self.assertEqual(public_features.save_item_feature_bundle(bundle, artifact_store_root=self.store), path)
        with patch.object(public_features, "load_frozen_feature_encoder", side_effect=AssertionError("no encoder on load")):
            loaded = public_features.load_item_feature_bundle(path, self.train, self.spec,
                                                              artifact_store_root=self.store)
        self.assertEqual(loaded.manifest, bundle.manifest)
        self.assertEqual(loaded.selected_reviews, bundle.selected_reviews)
        np.testing.assert_array_equal(loaded.features.values, bundle.features.values)
        self.assertEqual(before, {p.name: p.read_bytes() for p in path.parent.iterdir()})
        matrix = path.parent / "features.npy"
        matrix.write_bytes(b"corrupt immutable destination")
        with self.assertRaises(DataValidationError):
            public_features.save_item_feature_bundle(bundle, artifact_store_root=self.store)
        self.assertEqual(matrix.read_bytes(), b"corrupt immutable destination")
        with self.assertRaises(DataValidationError):
            public_features.load_item_feature_bundle(path, self.train, self.spec, artifact_store_root=self.store)

    def test_interrupted_payload_write_cleans_staging_and_can_retry(self):
        for failure in (KeyboardInterrupt, RuntimeError):
            with self.subTest(failure=failure.__name__):
                folder = self.root / failure.__name__
                destination = folder / "payload.npy"

                def interrupted():
                    yield b"complete first block"
                    raise failure("fixture interrupted the payload stream")

                with self.assertRaises(failure):
                    model_features._immutable_write(destination, interrupted())
                self.assertFalse(destination.exists())
                self.assertEqual(list(folder.iterdir()), [])
                model_features._immutable_write(destination, (b"complete ", b"payload"))
                self.assertEqual(destination.read_bytes(), b"complete payload")
                self.assertEqual(list(folder.iterdir()), [destination])
                with self.assertRaises(DataValidationError):
                    model_features._immutable_write(destination, (b"different immutable payload",))
                self.assertEqual(destination.read_bytes(), b"complete payload")
                self.assertEqual(list(folder.iterdir()), [destination])

    def test_source_and_expected_spec_mismatches_are_rejected(self):
        bundle = self.build()
        changed = replace(self.train, interactions=(*self.train.interactions, Interaction(1, 5, 0.)))
        with self.assertRaises(DataValidationError):
            public_features.validate_item_feature_bundle(bundle, changed, self.selection, self.spec)
        with self.assertRaises(DataValidationError):
            public_features.validate_item_feature_bundle(bundle, self.train, self.selection,
                                                         replace(self.spec, cap=ReviewCapSpec(1)))
        with self.assertRaises(DataValidationError):
            self.build(train=changed)

    def test_quality_selection_cannot_authorize_reviews_outside_exact_train_events(self):
        original = self.train.reviews[0]
        for forged in (replace(original, rating=0.), replace(original, timestamp=1),
                       replace(original, item_id=5)):
            with self.subTest(review=forged):
                # Even a Data test owner publishing a self-consistent selection
                # for malformed source reviews cannot bypass TRAIN alignment.
                malformed = replace(self.train, reviews=(forged, *self.train.reviews[1:]))
                self.data.train = malformed
                selection = self.data.make_selection()
                path = self.data.save_selection(selection, artifact_store_root=self.store)
                with self.assertRaisesRegex(DataValidationError, "TRAIN|train"):
                    self.build(train=malformed, selection=selection,
                               ref=self.data.selection_ref(path))
        self.data.train = self.train

    def test_saved_manifest_cannot_bind_a_different_quality_selection(self):
        bundle = self.build()
        # A caller can recompute a content identity; that is not proof the
        # quality reference belongs to the declared source/selection.
        forged_manifest = replace(bundle.manifest, quality_selection_fingerprint="b" * 64)
        identity = to_jsonable(forged_manifest)
        identity.pop("feature_artifact_id")
        forged_manifest = replace(forged_manifest, feature_artifact_id=canonical_sha256(identity))
        forged = replace(bundle, manifest=forged_manifest)
        with self.assertRaises(DataValidationError):
            public_features.save_item_feature_bundle(forged, artifact_store_root=self.store)

    def test_direct_validator_recomputes_selection_identity_before_comparing_declared_ids(self):
        bundle = self.build()
        forged_selection = replace(self.selection, selection_fingerprint="b" * 64)
        manifest = replace(bundle.manifest, quality_selection_fingerprint="b" * 64)
        identity = to_jsonable(manifest)
        identity.pop("feature_artifact_id")
        manifest = replace(manifest, feature_artifact_id=canonical_sha256(identity))
        forged_bundle = replace(bundle, manifest=manifest)
        # Both declared selection IDs agree. Verification must derive identity
        # from records/provenance, rather than trusting their equality.
        with self.assertRaisesRegex(DataValidationError, "selection fingerprint"):
            public_features.validate_item_feature_bundle(forged_bundle, self.train,
                                                         forged_selection, self.spec)
        for field in ("quality_config_fingerprint", "evidence_fingerprint"):
            with self.subTest(field=field), self.assertRaises(DataValidationError):
                public_features.validate_item_feature_bundle(
                    bundle, self.train, replace(self.selection, **{field: "b" * 64}), self.spec)

    def test_quality_reference_requires_canonical_path_and_verified_bytes(self):
        alias = self.store / "alias.json"
        alias.write_bytes(self.selection_path.read_bytes())
        self.data.selection_files[alias.resolve()] = self.selection
        alias_ref = replace(self.ref, relative_path="alias.json")
        with self.assertRaises(DataValidationError):
            self.build(ref=alias_ref)
        self.selection_path.write_bytes(self.selection_path.read_bytes() + b" ")
        with self.assertRaises(DataValidationError):
            self.build()

    def test_evidence_must_belong_to_an_original_train_review_event(self):
        evidence = self.data.review_evidence(user_id=4, item_id=5)
        selection = self.data.make_selection(evidence=(evidence,))
        path = self.data.save_selection(selection, artifact_store_root=self.store)
        with self.assertRaisesRegex(DataValidationError, "evidence.*TRAIN review event"):
            self.build(selection=selection, ref=self.data.selection_ref(path))

    def test_path_escape_and_noncanonical_manifest_path_are_rejected(self):
        bundle = self.build()
        path = public_features.save_item_feature_bundle(bundle, artifact_store_root=self.store)
        outside = self.root / "outside.json"
        outside.write_bytes(path.read_bytes())
        for candidate in (outside, self.store / ".." / "outside.json"):
            with self.subTest(candidate=candidate), self.assertRaises(DataValidationError):
                public_features.load_item_feature_bundle(candidate, self.train, self.spec,
                                                         artifact_store_root=self.store)
        alias = self.store / "manifest_alias.json"
        alias.write_bytes(path.read_bytes())
        with self.assertRaises(DataValidationError):
            public_features.load_item_feature_bundle(alias, self.train, self.spec, artifact_store_root=self.store)

    def test_object_npy_is_rejected_even_with_matching_file_checksum(self):
        bundle = self.build()
        path = public_features.save_item_feature_bundle(bundle, artifact_store_root=self.store)
        stream = io.BytesIO()
        np.save(stream, np.array([["pickle forbidden"]], dtype=object), allow_pickle=True)
        payload = stream.getvalue()
        (path.parent / "features.npy").write_bytes(payload)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["feature_matrix_ref"]["sha256"] = sha256(payload).hexdigest()
        raw["feature_matrix_ref"]["size_bytes"] = len(payload)
        path.write_text(json.dumps(raw), encoding="utf-8")
        with patch.object(np, "load", side_effect=AssertionError("object NPY must fail before loading")):
            with self.assertRaises(DataValidationError):
                public_features.load_item_feature_bundle(path, self.train, self.spec, artifact_store_root=self.store)

    def test_encoder_batch_contract_and_empty_selection(self):
        for invalid in (lambda texts: np.zeros((len(texts), 2)),
                        lambda texts: np.full((len(texts), 2), np.nan),
                        lambda texts: np.ones((len(texts) + 1, 2)),
                        lambda texts: np.array([["not real"]] * len(texts))):
            with self.subTest(encoder=invalid), self.assertRaises(DataValidationError):
                self.build(encoder=invalid)
        empty = self.data.make_selection(empty=True)
        path = self.data.save_selection(empty, artifact_store_root=self.store)
        with self.assertRaises(EmptyDatasetError):
            self.build(selection=empty, ref=self.data.selection_ref(path))

    def test_actual_batch_size_must_match_explicit_encoder_options(self):
        calls = []

        def observed_encoder(texts):
            calls.append(tuple(texts))
            return encode(texts)

        with self.assertRaisesRegex(ConfigurationError, "batch_size"):
            self.build(batch=1, encoder=observed_encoder)
        self.assertEqual(calls, [])

    def test_encoder_spec_requires_pinned_supported_profile_without_backend_load(self):
        public_features.validate_feature_encoder_spec(self.spec)
        for kwargs in ({"encoder_revision": "v1"}, {"encoder_name": "other/model"},
                       {"encoder_options": {"pooling": "mean"}},
                       {"encoder_options": {"max_tokens": 0}},
                       {"encoder_options": {"local_files_only": "yes"}},
                       {"encoder_options": {"device": "tpu"}},
                       {"encoder_options": {"batch_size": True}},
                       {"encoder_options": {"unexpected": True}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ConfigurationError):
                public_features.validate_feature_encoder_spec(replace(self.spec, **kwargs))

    def test_frozen_encoder_close_and_resolved_revision_are_checked(self):
        with patch("src.models._array.text_features.QwenSentenceEncoder", BackendEncoder):
            encoder, info = public_features.load_frozen_feature_encoder(self.spec)
        np.testing.assert_array_equal(encoder(["review east"])[:, :2], [[3., 0.]])
        self.assertEqual(info["resolved_revision"], REVISION)
        encoder.close()
        with self.assertRaises(ConfigurationError):
            encoder(["review east"])
        with patch("src.models._array.text_features.QwenSentenceEncoder") as backend:
            backend.return_value.info = {"resolved_revision": "b" * 40}
            with self.assertRaises(DataValidationError):
                public_features.load_frozen_feature_encoder(self.spec)

    def test_real_feature_orchestration_build_load_and_text_bpr_fit(self):
        variant = BenchmarkVariantSpec("real-model-fixture", ModelSpec("text_bpr", "TextBPR", "1", {}, "train"), self.spec)
        with patch("src.models._array.text_features.QwenSentenceEncoder", BackendEncoder):
            bundle, meta = feature_artifacts.prepare_variant_features(variant, self.data.context,
                                                                      artifact_store_root=self.store)
        self.assertEqual(meta["feature_source"], "built")
        self.assertEqual(meta["post_cap_review_count"], len(self.selection.records))
        loaded_variant = replace(variant, feature_artifact_path=meta["feature_manifest_path"])
        with patch("src.models._array.text_features.QwenSentenceEncoder", side_effect=AssertionError("no downloads")):
            loaded, loaded_meta = feature_artifacts.prepare_variant_features(loaded_variant, self.data.context,
                                                                             artifact_store_root=self.store)
        self.assertEqual(loaded_meta["feature_source"], "loaded")
        self.assertEqual(loaded.manifest, bundle.manifest)
        model = TextBPRMatrixFactorization(factors=2, epochs=1, seed=5)
        self.assertIs(model.fit(self.train, item_features=loaded.features), model)
        self.assertTrue(np.isfinite(model.score_items(0, [0, 1, 2, 3])).all())


if __name__ == "__main__":
    unittest.main()
