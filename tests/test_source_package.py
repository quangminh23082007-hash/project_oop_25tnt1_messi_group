"""Source-only uploads must exclude local datasets, weights and environments."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_hybrid_packager", ROOT / "scripts/package_review_hybrid.py")
packager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packager)


class SourcePackageTests(unittest.TestCase):
    def fixture(self, root):
        for name, contents in {"pyproject.toml": "[project]", "README.md": "source guide",
            "src/models/hybrid.py": "# model", "tools/kaggle/review_hybrid.ipynb": "{}",
            "artifacts/models/weights.npz": "secret weights", "data/raw/reviews.json": "raw data",
            ".git/config": "remote", ".venv/lib/python.py": "environment", ".env": "secret",
            "src/__pycache__/module.pyc": "cache", "src/nested/.venv/hidden.py": "environment",
            "src/models/weights.npz": "numeric weights"}.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)

    def test_allowlist_excludes_weights_data_environments_and_records_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            archive, manifest = packager.package(root)
            self.assertFalse(manifest["contains_weights"])
            self.assertFalse(manifest["contains_dataset"])
            self.assertEqual(set(manifest["files"]), {"pyproject.toml", "README.md", "src/models/hybrid.py", "tools/kaggle/review_hybrid.ipynb"})
            with zipfile.ZipFile(archive) as handle:
                self.assertEqual(set(handle.namelist()), {"game-recsys-oop/" + name for name in manifest["files"]} | {"game-recsys-oop/SOURCE_PACKAGE.json"})
                for name, info in manifest["files"].items():
                    contents = handle.read("game-recsys-oop/" + name)
                    self.assertEqual(hashlib.sha256(contents).hexdigest(), info["sha256"])
                self.assertEqual(json.loads(handle.read("game-recsys-oop/SOURCE_PACKAGE.json")), manifest)

    def test_rebuild_requires_explicit_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            archive, _ = packager.package(root)
            before = archive.read_bytes()
            (root / "README.md").write_text("updated source guide")
            with self.assertRaises(FileExistsError):
                packager.package(root)
            self.assertEqual(before, archive.read_bytes())
            _, manifest = packager.package(root, force=True)
            self.assertEqual(manifest["files"]["README.md"]["sha256"], hashlib.sha256(b"updated source guide").hexdigest())


if __name__ == "__main__":
    unittest.main()
