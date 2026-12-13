"""Create a source-only Kaggle upload archive, excluding datasets and weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {"README.md", "pyproject.toml", ".gitignore"}
SOURCE_DIRS = {"src", "scripts", "configs", "docs", "tests", "benchmarks", "tools"}
SOURCE_SUFFIXES = {".py", ".json", ".md", ".html", ".toml", ".txt", ".ipynb"}
EXCLUDED_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__",
                 ".pytest_cache", ".mypy_cache", "artifacts", "dist", "build", "results"}


def source_files(root):
    root = Path(root).resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "src").is_dir():
        raise ValueError("--root must be the source repository containing pyproject.toml and src/")
    result = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if not path.is_file() or path.is_symlink():
            continue
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in relative.parts[:-1]):
            continue
        if any(parent.is_symlink() for parent in path.parents if parent != root and root in parent.parents):
            continue
        if relative.parts[0] in SOURCE_DIRS:
            include = path.suffix.lower() in SOURCE_SUFFIXES
        else:
            include = len(relative.parts) == 1 and (path.name in ROOT_FILES or path.name.startswith("requirements") and path.suffix == ".txt")
        if include:
            result.append((relative, path))
    return sorted(result, key=lambda item: item[0].as_posix())


def package(root=ROOT, out=None, *, force=False):
    root = Path(root).resolve()
    destination = Path(out).resolve() if out is not None else root / "dist/review_hybrid_code.zip"
    if destination.suffix.lower() != ".zip":
        raise ValueError("--out must name a .zip archive")
    if destination.exists() and not force:
        raise FileExistsError(f"Archive already exists: {destination}; use --force to rebuild it")
    files = source_files(root)
    if not files:
        raise ValueError("No source files selected")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"format_version": 1, "kind": "source-code-only", "archive_root": "game-recsys-oop",
                "contains_weights": False, "contains_dataset": False, "files": {}}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix="review_hybrid_", suffix=".zip", dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative, path in files:
                contents = path.read_bytes()
                name = relative.as_posix()
                archive.writestr("game-recsys-oop/" + name, contents)
                manifest["files"][name] = {"sha256": hashlib.sha256(contents).hexdigest(), "bytes": len(contents)}
            archive.writestr("game-recsys-oop/SOURCE_PACKAGE.json", json.dumps(manifest, indent=2))
        if destination.exists() and not force:
            raise FileExistsError(f"Archive already exists: {destination}")
        temporary.replace(destination)
        return destination, manifest
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--force", action="store_true", help="Replace a previously generated source archive")
    args = parser.parse_args(argv)
    destination, manifest = package(args.root, args.out, force=args.force)
    print(f"Created source-only archive: {destination}")
    print(f"Source files: {len(manifest['files'])}; no trained weights or dataset are included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
