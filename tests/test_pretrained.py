"""Verify portable serving and installation without GPUs, training data or service prototypes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import zipfile
import numpy as np
from src.contracts import GameItem
from src.contracts.exceptions import DataValidationError, InvalidParameterError, UnknownUserError
from src.models.pretrained import PretrainedRecommender

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('release_installer', ROOT / 'scripts/install_model.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class PretrainedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pretrained_test_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        assert self.root.parent == Path(tempfile.gettempdir()).resolve()
        self.bundle = self.root / 'bundle'
        self.bundle.mkdir()
        np.savez_compressed(self.bundle / 'weights.npz', P=np.array([[1., 0], [0, 1.]]),
                            R=np.array([[3., 0], [2, 0], [1, 4], [0, 3]]),
                            popularity=np.array([3., 2, 1, 0]),
                            train_seen=np.array([[0, 0], [0, 1], [1, 2]]))
        info = dict(format_version=3, representation='compact', model_type='BPRMatrixFactorization',
                    config={'factors': 2}, user_ids=['known', 'second'], item_ids=['g0', 'g1', 'g2', 'g3'],
                    catalog={f'g{i}': {'title': f'Game {i}', 'image_url': 'example.png'} for i in range(4)},
                    data_fingerprint='original-training', data_config={'train_fraction': .7},
                    best_epoch=2, history=[], weights_sha256=installer.sha256_file(self.bundle / 'weights.npz'))
        (self.bundle / 'model_info.json').write_text(json.dumps(info), encoding='utf-8')

    def archive(self, corrupt_metadata=False, corrupt_weights=False):
        path = self.root / 'model.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('bundle/bpr/cpu/weights.npz', b'bad' if corrupt_weights else (self.bundle / 'weights.npz').read_bytes())
            info = (self.bundle / 'model_info.json').read_bytes()
            archive.writestr('bundle/bpr/cpu/model_info.json', b'{}' if corrupt_metadata else info)
            archive.writestr('../../escaped.txt', b'must never extract')
        return path

    def test_personalized_scores_history_and_source_metadata(self):
        model = PretrainedRecommender.load(self.bundle)
        with self.assertRaises(ValueError):
            model._seen[0, 0] = 1
        with self.assertRaises(TypeError):
            model._users['known'] = 1
        rows = model.recommend_games('known', top_k=10)
        self.assertEqual([r.game_id for r in rows], ['g2', 'g3'])
        self.assertEqual([r.predicted_score for r in rows], [1., 0.])
        self.assertTrue(all(not r.is_fallback and r.model_name == 'bpr' for r in rows))
        self.assertEqual([r.game_id for r in model.recommend_games('known', extra_seen=['g2'])], ['g3'])
        self.assertEqual(model.recommend_games('known', top_k=1, exclude_played=False)[0].game_id, 'g0')
        self.assertEqual({r.item_id for r in model.get_user_played_games('known')}, {'g0', 'g1'})
        self.assertEqual(model.provenance['data_fingerprint'], 'original-training')
        self.assertEqual(model.get_catalog_metadata('g0')['image_url'], 'example.png')

    def test_global_fallback_is_automatic_and_filters_app_history(self):
        model = PretrainedRecommender.load(self.bundle)
        rows = model.recommend_games('new-account', top_k=2, extra_seen=['g0'])
        self.assertEqual([r.game_id for r in rows], ['g1', 'g2'])
        self.assertEqual([r.predicted_score for r in rows], [2., 1.])
        self.assertTrue(all(r.is_fallback and r.model_name == 'Popularity' for r in rows))

    def test_public_profile_query_uses_verified_mask_and_legacy_policy(self):
        legacy = PretrainedRecommender.load(self.bundle)
        self.assertTrue(legacy.has_personalized_profile('known'))
        self.assertTrue(legacy.has_personalized_profile('second'))
        self.assertFalse(legacy.has_personalized_profile('new-account'))
        with np.load(self.bundle / 'weights.npz', allow_pickle=False) as archive:
            weights = {name: archive[name] for name in archive.files}
        weights['personalized_users'] = np.array([True, False])
        np.savez_compressed(self.bundle / 'weights.npz', **weights)
        info_path = self.bundle / 'model_info.json'
        info = json.loads(info_path.read_text(encoding='utf-8'))
        info['weights_sha256'] = installer.sha256_file(self.bundle / 'weights.npz')
        info['data_config']['coverage_policy'] = 'all_users'
        info_path.write_text(json.dumps(info), encoding='utf-8')
        for allow_fallback in (True, False):
            with self.subTest(allow_fallback=allow_fallback):
                model = PretrainedRecommender.load(self.bundle, allow_cold_start_fallback=allow_fallback)
                self.assertTrue(model.has_personalized_profile('known'))
                self.assertFalse(model.has_personalized_profile('second'))
                self.assertFalse(model.has_personalized_profile('new-account'))
                for invalid in ('', '  ', 0, None):
                    with self.subTest(invalid=invalid), self.assertRaises(InvalidParameterError):
                        model.has_personalized_profile(invalid)

    def test_strict_mode_can_disable_fallback(self):
        with self.assertRaises(UnknownUserError):
            PretrainedRecommender.load(self.bundle, allow_cold_start_fallback=False).recommend_games('new-account')

    def test_cli_falls_back_without_a_flag_and_supports_strict_mode(self):
        command = [sys.executable, str(ROOT / 'scripts/recommend.py'), '--model-dir',
                   str(self.bundle), '--user', 'new-account', '--k', '2', '--extra-seen', 'g0']
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = json.loads(result.stdout)
        self.assertEqual([r['game_id'] for r in rows], ['g1', 'g2'])
        self.assertTrue(all(r['is_fallback'] and r['model_name'] == 'Popularity' for r in rows))
        strict = subprocess.run(command + ['--no-fallback'], capture_output=True, text=True)
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn('UnknownUserError', strict.stderr)

    def test_catalog_filters_use_original_game_ids_and_unknown_price_is_not_free(self):
        def catalog(gid):
            return GameItem(gid, gid, ('Action',), 5. if gid == 'g3' else 50.)
        model = PretrainedRecommender.load(self.bundle, catalog_lookup=catalog)
        self.assertEqual([r.game_id for r in model.recommend_games('known', max_price=10, genre_filter='action')], ['g3'])
        self.assertEqual(PretrainedRecommender.load(self.bundle).recommend_games('known', max_price=100), [])

    def test_integrity_verification_before_loading(self):
        with (self.bundle / 'weights.npz').open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaises(DataValidationError): PretrainedRecommender.load(self.bundle)

    def test_install_verifies_whole_archive_and_keeps_paths_contained(self):
        archive = self.archive()
        destination = self.root / 'installed'
        installer.install(archive, destination, 'bpr', installer.sha256_file(archive))
        model = PretrainedRecommender.load(destination / 'bpr/cpu')
        self.assertEqual(model.recommend_games('known')[0].game_id, 'g2')
        self.assertFalse((self.root / 'escaped.txt').exists())
        with self.assertRaises(FileExistsError): installer.install(archive, destination, 'bpr')

    def test_changed_metadata_fails_archive_digest_before_install(self):
        original = installer.sha256_file(self.archive())
        changed = self.archive(corrupt_metadata=True)
        with self.assertRaisesRegex(ValueError, 'Archive checksum'):
            installer.install(changed, self.root / 'installed', 'bpr', original)
        self.assertFalse((self.root / 'installed').exists())

    def test_bad_internal_weights_do_not_activate_a_model(self):
        archive = self.archive(corrupt_weights=True)
        with self.assertRaisesRegex(ValueError, 'corrupt weights'):
            installer.install(archive, self.root / 'installed', 'bpr', installer.sha256_file(archive))
        self.assertFalse((self.root / 'installed/bpr').exists())

    def test_invalid_catalog_is_rejected_during_load(self):
        path = self.bundle / "model_info.json"
        original = json.loads(path.read_text(encoding="utf-8"))

        cases = [
            ("missing", None),
            ("null", None),
            ("list", []),
            ("blank_id", {" ": {}}),
            ("null_entry", {"g0": None}),
            ("list_entry", {"g0": []}),
            ("numeric_title", {"g0": {"title": 123}}),
            ("blank_title", {"g0": {"title": "   "}}),
            ("numeric_image", {"g0": {"image_url": 123}}),
            ("string_categories", {"g0": {"categories": "Action"}}),
            ("invalid_category", {"g0": {"categories": [123]}}),
        ]

        for name, catalog in cases:
            with self.subTest(case=name):
                info = dict(original)
                if name == "missing":
                    info.pop("catalog")
                else:
                    info["catalog"] = catalog
                path.write_text(json.dumps(info), encoding="utf-8")

                with self.assertRaisesRegex(DataValidationError, "catalog"):
                    PretrainedRecommender.load(self.bundle)

    def test_missing_optional_catalog_fields_remain_supported(self):
        path = self.bundle / "model_info.json"
        original = json.loads(path.read_text(encoding="utf-8"))

        for catalog in (
            {},
            {"g0": {}},
            {"g0": {"title": None}},
            {"g0": {"title": ""}},
        ):
            with self.subTest(catalog=catalog):
                info = dict(original)
                info["catalog"] = catalog
                path.write_text(json.dumps(info), encoding="utf-8")

                model = PretrainedRecommender.load(self.bundle)
                self.assertEqual(model.get_game_details("g0").title, "g0")


if __name__ == '__main__':
    unittest.main()
