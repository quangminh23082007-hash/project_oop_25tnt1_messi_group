"""Real native ModelSpec dispatch, configuration guards and provider integration."""
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch
import unittest

import numpy as np

from benchmarks.providers import prepare_benchmark_provider
from src.contracts.dto import ItemFeatures
from src.contracts.exceptions import ConfigurationError, ModelNotFittedError
from src.contracts.extensions import (
    DatasetBundle, DatasetManifest, ModelCapabilities, ModelSpec, SourceArtifact,
    canonical_sha256, to_jsonable,
)
from src.contracts.interfaces import BaseRecommender
from src.models.registry import build_model, get_model_capabilities
from tests.evaluation.helpers import make_splits


def native_bundle():
    splits = make_splits()
    data = {name: getattr(splits, name) for name in ("train", "validation", "test")}
    counts, timestamps = {}, {}
    for name, split in data.items():
        records = split.interactions
        counts[name] = dict(interactions=len(records), positive=sum(r.rating == 1 for r in records),
                            negative=sum(r.rating == 0 for r in records),
                            active_users=len({r.user_id for r in records}),
                            reviews_with_text=len(tuple(split.iter_reviews())))
        timestamps[name] = dict(unit="unix_ms_utc", unknown_sentinel=0, known_count=0,
                                unknown_count=len(records), min_known_ms=None, max_known_ms=None)
    preprocessing = {name: "synthetic-registry-test" for name in (
        "label_policy", "id_normalization", "dedup_policy", "input_order",
        "timestamp_conversion", "review_alignment", "mapping_filter")}
    preprocessing.update(timestamp_source=["fixture"], native_fingerprint_abi="numpy_i8_f8_little_endian_v1")
    split_spec = dict(strategy="random", scope="per_user", split_size_rule="fixture", val_ratio=.15,
                      test_ratio=.15, split_seed=42, min_interactions=1, temporal=None)
    manifest = DatasetManifest(
        "dataset_bundle/2.0", "b" * 64, "1" * 40,
        (SourceArtifact("fixture", "train_interactions", "c" * 64, 0),),
        preprocessing, split_spec, splits.train.num_users, splits.train.num_items,
        splits.train.mapping_fingerprint, splits.train.fingerprint,
        {name: split.fingerprint for name, split in data.items()},
        {name: split.review_fingerprint for name, split in data.items()}, counts, timestamps,
        canonical_sha256(tuple(splits.train.item_mapper.raw_ids)), ())
    payload = to_jsonable(manifest)
    payload.pop("bundle_fingerprint")
    return DatasetBundle(splits, replace(manifest, bundle_fingerprint=canonical_sha256(payload)))


class ModelRegistryTests(unittest.TestCase):
    def spec(self, model_id="bpr", parameters=None, **changes):
        version = "lightgcn/1" if model_id == "lightgcn" else "1"
        return ModelSpec(model_id, "custom experiment", changes.pop("config_version", version),
                         {} if parameters is None else parameters, changes.pop("mode", "train"),
                         **changes)

    def test_real_bpr_provider_fits_without_callback_and_preserves_name(self):
        context = native_bundle()
        spec = self.spec(parameters=dict(n_factors=3, n_epochs=2, random_seed=7))
        model = build_model(spec)
        self.assertIsInstance(model, BaseRecommender)
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score_items(0, [0])
        provider, metadata = prepare_benchmark_provider(spec, context)
        self.assertEqual(provider.name, spec.display_name)
        self.assertTrue(metadata["fit_performed"])
        self.assertFalse(metadata["source"]["validation_callback_used"])
        self.assertEqual(metadata["resolved_config"]["n_factors"], 3)
        self.assertEqual(provider.score_items(0, [5, 2, 5]).shape, (3,))
        self.assertTrue(np.isfinite(provider.score_items(0, range(6))).all())
        ranked = provider.rank_items(0, top_k=6, seen_items={0, 1})
        self.assertEqual({row.item_idx for row in ranked}, {2, 3, 4, 5})

    def test_popularity_native_provider_and_capabilities(self):
        spec = self.spec("popularity")
        model = build_model(spec)
        caps = get_model_capabilities("popularity", mode="train", boundary="native_benchmark")
        self.assertEqual(caps, ModelCapabilities(True, True, False, True, False))
        model.fit(make_splits().train)
        np.testing.assert_array_equal(model.score_global([5, 2, 0]), [1, 0, 2])
        provider, _ = prepare_benchmark_provider(spec, native_bundle())
        self.assertTrue(provider.capabilities.can_rank_items)

    def test_text_alias_builds_and_fits_real_features(self):
        train = make_splits().train
        features = ItemFeatures(np.eye(train.num_items), tuple(train.item_mapper.raw_ids),
                                train.mapping_fingerprint, train.fingerprint,
                                train.review_fingerprint, "fixture@fixed")
        for alias in ("text_bpr", "text-bpr"):
            with self.subTest(alias=alias):
                model = build_model(self.spec(alias, dict(n_factors=2, n_epochs=1)))
                self.assertTrue(get_model_capabilities(alias, mode="train", boundary="native_benchmark").requires_item_features)
                model.fit(train, item_features=features)
                self.assertTrue(np.isfinite(model.score_items(0, [4, 2, 4])).all())

    @unittest.skipUnless(find_spec("torch"), "Native LightGCN fit needs PyTorch")
    def test_lightgcn_native_provider_uses_explicit_profile(self):
        spec = self.spec("lightgcn", dict(n_factors=2, n_epochs=1, n_layers=0,
                                        graph_updates_per_epoch=1, batch_size=2))
        provider, metadata = prepare_benchmark_provider(spec, native_bundle())
        self.assertTrue(np.isfinite(provider.score_items(0, [5, 1])).all())
        config = metadata["resolved_config"]
        self.assertEqual(config["n_layers"], 0)
        self.assertEqual(config["negatives_per_positive"], 1)
        self.assertEqual(config["loss_profile"], "bpr_softplus_sampled_ego_l2/1")
        self.assertEqual(config["device"], "cpu")

    def test_boundary_capabilities_do_not_confuse_serving_and_scoring(self):
        for kind in ("bpr", "text-bpr", "lightgcn"):
            legacy = get_model_capabilities(kind, mode="pretrained", boundary="legacy_benchmark")
            serving = get_model_capabilities(kind, mode="pretrained", boundary="service")
            self.assertEqual(legacy, ModelCapabilities(False, True, True, False, False))
            self.assertEqual(serving, ModelCapabilities(False, False, True, False, False))
        for kind, mode, boundary in (("bpr", "pretrained", "native_benchmark"),
                                     ("bpr", "train", "service"), ("bpr", "train", "legacy_benchmark"),
                                     ("module.Class", "train", "native_benchmark"),
                                     ("popularity", "pretrained", "service"),
                                     ("bpr", "train", "unknown")):
            with self.subTest(kind=kind, mode=mode, boundary=boundary), self.assertRaises(ConfigurationError):
                get_model_capabilities(kind, mode=mode, boundary=boundary)

    def test_rejects_unsupported_versions_parameters_and_alias_conflicts(self):
        bad = [self.spec(config_version="999"), self.spec("lightgcn", config_version="1"),
               self.spec(parameters={"module": "os"}), self.spec("popularity", {"seed": 1}),
               self.spec(parameters={"factors": 3, "n_factors": 3}),
               self.spec(parameters={"epochs": True}), self.spec(parameters={"learning_rate": 0}),
               self.spec(parameters={"reg": -1}), self.spec("bpr", {"text_reg": .1}),
               self.spec("lightgcn", {"n_layers": True}),
               self.spec("lightgcn", {"negatives_per_positive": 2}),
               self.spec("lightgcn", {"negatives_per_positive": True}),
               self.spec("lightgcn", {"bias": True}), self.spec("lightgcn", {"bias": 0}),
               self.spec("lightgcn", {"graph_dropout": .1}), self.spec("lightgcn", {"graph_dropout": False}),
               self.spec(mode="pretrained", artifact_path="a-checkpoint")]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ConfigurationError):
                build_model(spec)
        with self.assertRaises(ConfigurationError):
            build_model({"model_id": "bpr"})

    def test_revalidates_forced_mutation_and_missing_torch_without_fitting(self):
        spec = self.spec()
        object.__setattr__(spec, "parameters", {"n_factors": float("inf")})
        with self.assertRaises(ConfigurationError):
            build_model(spec)
        with patch("src.models.registry.find_spec", return_value=None), self.assertRaises(ConfigurationError):
            build_model(self.spec("lightgcn"))


if __name__ == "__main__":
    unittest.main()
