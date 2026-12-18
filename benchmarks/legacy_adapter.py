"""Verified original-format datasets and inference-only scoring providers.

Preflight validates each legacy core through the existing public load_bundle
function and releases it. Provider loading validates afresh and retains the
returned model for public score_all calls, without accessing private serving
fields or creating a complete catalog of RecommendationResult objects. No model
fitting or fallback occurs.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence, Set
from numbers import Integral
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from zipfile import BadZipFile

import numpy as np

from src.pretrained_catalog import PRETRAINED_MODEL_TYPES
from src.contracts.dto import ScoredItem
from src.contracts.exceptions import DataValidationError, InvalidParameterError
from src.contracts.extensions import ModelCapabilities, to_jsonable
from src.evaluation.protocol import RankingEvaluationData


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise InvalidParameterError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")
        json.dumps(value, allow_nan=False)
        return value
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError) as error:
        raise DataValidationError(f"Cannot read valid metadata from {path}.") from error


def _raw_ids(value, name):
    if not isinstance(value, list) or not value:
        raise DataValidationError(f"{name} must be a nonempty list.")
    if any(not isinstance(raw_id, str) or not raw_id.strip() for raw_id in value):
        raise DataValidationError(f"{name} must contain nonempty original ID strings.")
    if len(set(value)) != len(value):
        raise DataValidationError(f"{name} must not contain duplicate IDs.")
    return tuple(value)


def _pair_array(value, name, num_users, num_items):
    if value.ndim != 2 or value.shape[1] != 2 or value.dtype.kind not in "iu":
        raise DataValidationError(f"{name} must be an integer array with shape (N, 2).")
    if value.size and ((value < 0).any() or (value[:, 0] >= num_users).any()
                       or (value[:, 1] >= num_items).any()):
        raise DataValidationError(f"{name} contains an index outside the original mapping.")
    array = np.ascontiguousarray(value, dtype="<i8")
    codes = array[:, 0] * num_items + array[:, 1]
    order = None
    sorted_codes = codes
    if len(codes) > 1 and (codes[1:] < codes[:-1]).any():
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
    if len(sorted_codes) > 1 and (sorted_codes[1:] == sorted_codes[:-1]).any():
        raise DataValidationError(f"{name} contains duplicate user/item pairs.")
    return array, order, sorted_codes


def _subset(left, right, name):
    for start in range(0, len(left), 250_000):
        chunk = left[start:start + 250_000]
        positions = np.searchsorted(right, chunk)
        valid = positions < len(right)
        if not valid.all() or not np.array_equal(right[positions], chunk):
            raise DataValidationError(f"{name} is not a subset of its observed history.")


def _disjoint(left, right, name):
    for start in range(0, len(left), 250_000):
        chunk = left[start:start + 250_000]
        positions = np.searchsorted(right, chunk)
        valid = positions < len(right)
        if valid.any() and (right[positions[valid]] == chunk[valid]).any():
            raise DataValidationError(f"{name} contains overlapping train/holdout pairs.")


def _seen_indices(values, num_items):
    if isinstance(values, (str, bytes, Mapping)):
        raise InvalidParameterError("seen_items must contain internal item indices.")
    try:
        result = frozenset(_integer(value, "seen item") for value in values)
    except TypeError as error:
        raise InvalidParameterError("seen_items must be an iterable of item indices.") from error
    if any(value >= num_items for value in result):
        raise InvalidParameterError("seen_items contains an index outside the original mapping.")
    return result


def _item_indices(values, num_items):
    """Validate ordered internal IDs; retain their order and repetitions."""
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise InvalidParameterError("item_ids must not contain masked/missing IDs.")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise InvalidParameterError("item_ids must be one-dimensional.")
        if values.dtype.kind in "iu":
            if values.size and ((values < 0).any() or (values >= num_items).any()):
                raise InvalidParameterError("item_ids contains an index outside the original mapping.")
            return np.array(values, dtype=np.int64, copy=True, subok=False)
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        if values.dtype.kind != "O":
            raise InvalidParameterError("item_ids must contain integer indices excluding bool.")
        values = tuple(values)
    elif (isinstance(values, (str, bytes, bytearray, Mapping, Set))
          or not isinstance(values, Sequence)):
        raise InvalidParameterError("item_ids must be an ordered sequence of internal indices.")
    items = tuple(_integer(value, "item index") for value in values)
    if any(item >= num_items for item in items):
        raise InvalidParameterError("item_ids contains an index outside the original mapping.")
    return np.asarray(items, dtype=np.int64)


def _score_vector(raw, num_items):
    """Check the array backend contract without coercing scores to float64."""
    if np.ma.isMaskedArray(raw) and np.any(np.ma.getmaskarray(raw)):
        raise DataValidationError("Loaded model scores must not contain masked/missing values.")
    if (not isinstance(raw, np.ndarray) or raw.ndim != 1
            or raw.shape != (num_items,) or raw.dtype.kind not in "fiu"):
        raise DataValidationError(
            "Loaded model score_all must return one real numeric array value per mapped item."
        )
    scores = np.array(raw, copy=True, subok=False)
    if not np.isfinite(scores).all():
        raise DataValidationError("Loaded model scores must be finite.")
    return scores


def _top_positions(scores, top_k):
    # Candidates are supplied in ascending internal-ID order. Preserve that
    # order within equal-score groups while visiting score groups descending.
    # Negating uint64 or int64-min scores would overflow and corrupt ranking.
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.concatenate((np.array([0], dtype=np.intp),
                             np.flatnonzero(ordered[1:] != ordered[:-1]) + 1))
    ends = np.concatenate((starts[1:], np.array([len(scores)], dtype=np.intp)))
    wanted = min(top_k, len(scores))
    selected = []
    for lo, hi in zip(starts[::-1], ends[::-1]):
        selected.extend(order[lo:hi][:wanted - len(selected)].tolist())
        if len(selected) == wanted:
            break
    return selected


def _verify_model_identity(info, prepared):
    if not isinstance(info, Mapping) or info.get("data_fingerprint") != prepared.data_fingerprint:
        raise DataValidationError("Saved model and original prepared fingerprint do not match.")
    if (info.get("user_ids") != list(prepared.user_ids)
            or info.get("item_ids") != list(prepared.item_ids)):
        raise DataValidationError("Saved model and original prepared ID order do not match.")


def _verify_training_history(actual, expected):
    # Both loaders normalize to sorted unique (user,item) pairs. Compare all
    # TRAIN observations, including negatives, without constructing user sets
    # or a second catalog-wide history dictionary.
    if (not isinstance(actual, np.ndarray) or actual.dtype.kind not in "iu"
            or actual.shape != expected.shape):
        raise DataValidationError("Saved model training history does not match original prepared history.")
    for start in range(0, len(expected), 250_000):
        if not np.array_equal(actual[start:start + 250_000], expected[start:start + 250_000]):
            raise DataValidationError("Saved model training history does not match original prepared history.")


def _load_verified_legacy_model(folder, prepared):
    """Load and validate one core through Model's public loader, without scoring.

    Both global preflight and SavedModelRanker use this boundary. Preflight
    discards the returned core; preparation loads it afresh so no cached audit
    can authorize a checkpoint that changed after preflight.
    """
    if not isinstance(prepared, LegacyPrepared):
        raise DataValidationError("prepared must be a verified LegacyPrepared instance.")
    folder = Path(folder).expanduser().resolve()
    info = _read_json(folder / "model_info.json")
    _verify_model_identity(info, prepared)
    if (type(info.get("format_version")) is not int or info["format_version"] != 3
            or info.get("model_type") not in PRETRAINED_MODEL_TYPES.values()
            or info.get("representation") not in ("compact", "full")):
        raise DataValidationError("Unsupported saved legacy model format/type.")
    declared = info.get("weights_sha256")
    if (not isinstance(declared, str) or len(declared) != 64
            or any(char not in "0123456789abcdef" for char in declared)):
        raise DataValidationError("Saved artifact must declare a SHA256 weight checksum.")
    metadata_hash = _file_hash(folder / "model_info.json")
    from src.models._array.service import load_bundle

    # Model owns checkpoint parsing, required arrays, finite weights and factor
    # dimensions. Evaluation adds the original source identity/history checks.
    started = perf_counter()
    try:
        model, _, loaded_info, loaded_history = load_bundle(folder)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
        raise DataValidationError("Cannot load the trained legacy model bundle.") from error
    _verify_model_identity(loaded_info, prepared)
    if metadata_hash != _file_hash(folder / "model_info.json") or loaded_info != info:
        raise DataValidationError("Saved model metadata changed while loading.")
    if (not callable(getattr(model, "score_all", None))
            or _integer(getattr(model, "n_users", None), "loaded num_users", 1) != prepared.num_users
            or _integer(getattr(model, "n_items", None), "loaded num_items", 1) != prepared.num_items):
        raise DataValidationError("Loaded model scoring dimensions do not match the original mapping.")
    _verify_training_history(loaded_history, prepared.arrays["train_seen"])
    return model, info, metadata_hash, perf_counter() - started


class LegacyPrepared:
    @classmethod
    def load(cls, folder):
        folder = Path(folder).expanduser().resolve()
        mapping = _read_json(folder / "mappings.json")
        report = _read_json(folder / "report.json")
        catalog = _read_json(folder / "catalog.json")
        user_ids = _raw_ids(mapping.get("user_ids"), "user_ids")
        item_ids = _raw_ids(mapping.get("item_ids"), "item_ids")
        if set(mapping) != {"user_ids", "item_ids"}:
            raise DataValidationError("Original mappings must contain only user_ids and item_ids.")
        if len(user_ids) * len(item_ids) > np.iinfo(np.int64).max:
            raise DataValidationError("Original mapping dimensions exceed the supported index range.")
        try:
            with np.load(folder / "dataset.npz", allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
        except (OSError, ValueError, TypeError, EOFError, BadZipFile) as error:
            raise DataValidationError("Cannot read the original prepared dataset.npz.") from error
        required = {"train", "train_seen", "validation", "validation_seen", "test"}
        if not required.issubset(arrays):
            raise DataValidationError(f"Prepared arrays are missing: {sorted(required - set(arrays))}.")
        digest = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode())
        normalized = {}
        codes = {}
        for name in sorted(arrays):
            array, order, pair_codes = _pair_array(arrays.pop(name), name, len(user_ids), len(item_ids))
            digest.update(name.encode())
            digest.update(str(array.shape).encode())
            digest.update(memoryview(array))
            sorted_array = array if order is None else array[order]
            sorted_array.flags.writeable = False
            normalized[name] = sorted_array
            codes[name] = pair_codes
        fingerprint = digest.hexdigest()
        if report.get("fingerprint") != fingerprint:
            raise DataValidationError("Prepared data/mappings do not match their original fingerprint.")
        if not len(normalized["train"]) or not len(normalized["train_seen"]):
            raise DataValidationError("Prepared train positives and observed history must not be empty.")
        _subset(codes["train"], codes["train_seen"], "train positives")
        _subset(codes["train_seen"], codes["validation_seen"], "train_seen")
        _subset(codes["validation"], codes["validation_seen"], "validation positives")
        _disjoint(codes["validation"], codes["train_seen"], "validation")
        _disjoint(codes["test"], codes["validation_seen"], "test")
        obj = cls()
        obj.folder = folder
        obj.user_ids = user_ids
        obj.item_ids = item_ids
        obj.num_users = len(user_ids)
        obj.num_items = len(item_ids)
        obj.data_fingerprint = fingerprint
        obj.arrays = MappingProxyType(normalized)
        obj.train = normalized["train"]
        obj.report = report
        obj.catalog = catalog
        obj.source_files = {name: {"path": str(folder / name), "sha256": _file_hash(folder / name)}
                            for name in ("dataset.npz", "mappings.json", "report.json", "catalog.json")}
        return obj

    @staticmethod
    def _items(array, user_id):
        lo = np.searchsorted(array[:, 0], user_id, side="left")
        hi = np.searchsorted(array[:, 0], user_id, side="right")
        return frozenset(int(item) for item in array[lo:hi, 1])

    def get_positive_train_count(self, user_id):
        """Count unique positive TRAIN pairs, not all seen observations."""
        user_id = _integer(user_id, "user_id")
        if user_id >= self.num_users:
            raise InvalidParameterError("user_id is outside the original mapping.")
        lo = np.searchsorted(self.train[:, 0], user_id, side="left")
        hi = np.searchsorted(self.train[:, 0], user_id, side="right")
        return int(hi - lo)

    def context(self, split, *, max_users=0, seed=42):
        if split not in ("validation", "test"):
            raise InvalidParameterError("split must be validation or test.")
        max_users = _integer(max_users, "max_users")
        seed = _integer(seed, "seed")
        if seed > 2**32 - 1:
            raise InvalidParameterError("seed must not exceed 2**32 - 1.")
        targets = self.arrays[split]
        history = self.arrays["validation_seen" if split == "test" else "train_seen"]
        users = np.unique(targets[:, 0])
        if max_users and len(users) > max_users:
            users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
        return RankingEvaluationData(
            split_name=split,
            num_users=self.num_users,
            num_items=self.num_items,
            user_ids=tuple(int(user_id) for user_id in users),
            get_relevant_items=lambda user_id: self._items(targets, user_id),
            get_seen_items=lambda user_id: self._items(history, user_id),
            has_positive_train=lambda user_id: self.get_positive_train_count(user_id) > 0,
            data_fingerprint=self.data_fingerprint,
            get_positive_train_count=self.get_positive_train_count,
        )

    def metadata(self):
        return {"folder": str(self.folder), "data_fingerprint": self.data_fingerprint,
                "num_users": self.num_users, "num_items": self.num_items,
                "array_rows": {name: len(array) for name, array in self.arrays.items()},
                "target_users": {name: len(np.unique(self.arrays[name][:, 0]))
                                 for name in ("validation", "test")},
                "eligible_users": {name: len(np.intersect1d(np.unique(self.arrays[name][:, 0]),
                                                           np.unique(self.train[:, 0]), assume_unique=True))
                                   for name in ("validation", "test")},
                "source_files": self.source_files, "report": self.report}


class SavedModelRanker:
    @classmethod
    def load(cls, folder, prepared, *, name=None):
        if not isinstance(prepared, LegacyPrepared):
            raise DataValidationError("prepared must be a verified LegacyPrepared instance.")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise InvalidParameterError("name must be a nonempty string.")
        folder = Path(folder).expanduser().resolve()
        model, info, metadata_hash, elapsed = _load_verified_legacy_model(folder, prepared)
        obj = cls()
        obj._model = model
        obj._info = {key: value for key, value in info.items()
                     if key not in {"user_ids", "item_ids", "catalog", "history"}}
        obj._item_ids = prepared.item_ids
        obj._user_ids = prepared.user_ids
        obj._prepared = prepared
        obj.folder = folder
        obj.name = name.strip() if name is not None else model.source
        obj.model_type = info.get("model_type")
        obj.num_users = prepared.num_users
        obj.num_items = prepared.num_items
        obj.data_fingerprint = prepared.data_fingerprint
        obj.load_seconds = elapsed
        # Preserve the legacy numeric attribute; v2 provenance below records
        # a null fit duration because no fitting occurs during this load/run.
        obj.fit_seconds = 0.0
        obj.fit_performed = False
        obj.capabilities = ModelCapabilities(
            can_fit=False, can_score_items=True, can_rank_items=True,
            can_score_global=False, requires_item_features=False,
        )
        obj._metadata_hash = metadata_hash
        return obj

    def score_items(self, user_id: int, item_ids: Sequence[int]) -> np.ndarray:
        """Score the exact requested internal IDs, including order/repetitions.

        This method does not filter history, select top-K, fit, or fall back to
        popularity. The evaluator supplies the complete candidate set for AUC.
        """
        user_id = _integer(user_id, "user_id")
        if user_id >= self.num_users:
            raise InvalidParameterError("user_id is outside the original mapping.")
        items = _item_indices(item_ids, self.num_items)
        if not len(items):
            return np.empty(0, dtype=float)
        scores = _score_vector(self._model.score_all(user_id), self.num_items)
        return scores[items].copy()

    def rank_items(self, user_id, *, top_k, seen_items):
        user_id = _integer(user_id, "user_id")
        top_k = _integer(top_k, "top_k", 1)
        if user_id >= self.num_users:
            raise InvalidParameterError("user_id is outside the original mapping.")
        seen = _seen_indices(seen_items, self.num_items)
        training_seen = self._prepared._items(self._prepared.arrays["train_seen"], user_id)
        if not training_seen.issubset(seen):
            raise DataValidationError("Ranking history must include all original TRAIN observations.")
        mask = np.ones(self.num_items, dtype=bool)
        if seen:
            mask[np.fromiter(seen, dtype=np.int64, count=len(seen))] = False
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return ()
        scores = self.score_items(user_id, candidates)
        order = _top_positions(scores, top_k)
        return tuple(ScoredItem(int(candidates[index]), scores[index].item()) for index in order)

    def metadata(self):
        info = self._info
        return {"folder": str(self.folder), "name": self.name,
                "class": "benchmarks.legacy_adapter.SavedModelRanker",
                "loader": "src.models._array.service.load_bundle",
                "score_api": "score_items/internal_indices/1",
                "model_type": info.get("model_type"), "format_version": info.get("format_version"),
                "representation": info.get("representation"), "data_fingerprint": self.data_fingerprint,
                "weights_sha256": info.get("weights_sha256"), "model_info_sha256": self._metadata_hash,
                "num_users": self.num_users, "num_items": self.num_items,
                "best_epoch": info.get("best_epoch"), "config": info.get("config"),
                "data_config": info.get("data_config"), "training_info": info.get("training_info"),
                "feature_info": info.get("feature_info"), "limitations": info.get("data_limitations", []),
                "load_seconds": self.load_seconds, "fit_seconds": None,
                "legacy_fit_seconds": self.fit_seconds, "fit_performed": self.fit_performed,
                "capabilities": to_jsonable(self.capabilities),
                "training_history_verified": "all_original_train_observations_at_load",
                "retrained_this_run": False}


__all__ = ["LegacyPrepared", "SavedModelRanker"]
