"""Validate the actual Kaggle notebook source loader without Kaggle or GPUs."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.package_review_hybrid import package

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "tools/kaggle/full_retrain_2gpu.ipynb"


def _cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _loader():
    source = next("".join(c["source"]) for c in _cells()
                  if c["cell_type"] == "code" and "def copy_verified_source" in "".join(c["source"]))
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    scope = {}
    exec(compile(tree, str(NOTEBOOK), "exec"), scope)
    return scope["copy_verified_source"]


def _package(tmp_path):
    root = tmp_path / "source"
    (root / "src").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    (root / "src/__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
    archive, manifest = package(root, tmp_path / "full_retrain_code.zip")
    return archive, manifest


def test_notebook_code_is_valid_and_clean():
    cells = _cells()
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"notebook-cell-{index}")
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
    all_source = "\n".join("".join(c["source"]) for c in cells)
    assert "'models/best_model.json'" in all_source
    assert "RUN_FINAL_TEST = False" in all_source
    assert "RUN.mkdir" not in all_source
    assert "'FULL_RETRAIN_SHA256.json'" in all_source


@pytest.mark.parametrize("expanded", [False, True])
def test_notebook_verifies_both_kaggle_source_layouts(tmp_path, expanded):
    archive, manifest = _package(tmp_path)
    loader = _loader()
    options = {"source_zip": archive}
    if expanded:
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(tmp_path / "expanded")
        options = {"source_dir": tmp_path / "expanded/game-recsys-oop"}
    destination = loader(tmp_path / "working", **options)
    for name, info in manifest["files"].items():
        assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == info["sha256"]
    assert loader(tmp_path / "working", **options) == destination
    (destination / "src/__init__.py").write_text("changed", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Existing source differs"):
        loader(tmp_path / "working", **options)


def test_notebook_rejects_tampered_source(tmp_path):
    archive, manifest = _package(tmp_path)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(bad, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"tampered" if name.endswith("src/__init__.py") else source.read(name))
    with pytest.raises(ValueError, match="checksum mismatch"):
        _loader()(tmp_path / "working", source_zip=bad)


def test_notebook_rejects_unsafe_manifest_path(tmp_path):
    payload = b"outside"
    manifest = {"format_version": 1, "kind": "source-code-only", "archive_root": "game-recsys-oop",
                "files": {"../escape.py": {"sha256": hashlib.sha256(payload).hexdigest()}}}
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("game-recsys-oop/SOURCE_PACKAGE.json", json.dumps(manifest))
        handle.writestr("game-recsys-oop/../escape.py", payload)
    with pytest.raises(ValueError, match="unsafe path"):
        _loader()(tmp_path / "working", source_zip=archive)
    assert not (tmp_path / "working/escape.py").exists()


def test_notebook_requires_unambiguous_code_input(tmp_path):
    archive, _ = _package(tmp_path)
    # Uploaded ZIP plus an expanded source input must be explicitly disambiguated.
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(tmp_path / "expanded")
    with pytest.raises(RuntimeError, match="Attach one current source package"):
        _loader()(tmp_path / "working", input_root=tmp_path)
