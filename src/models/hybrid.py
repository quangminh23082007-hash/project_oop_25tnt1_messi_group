"""CPU-only BPR/content ranking with separate, verified train-only content assets.

The original BPR weights are never rewritten. Content profiles contain only the
positive TRAIN pairs stored in the sidecar, plus explicit request favourites.
Rank-percentile calibration uses the eligible catalog and gives equal scores
equal ranks. At weight zero, the exact original BPR scores are returned.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from src.contracts.exceptions import (
    ConfigurationError, DataValidationError, InvalidParameterError,
    UnknownItemError, UnknownUserError,
)
from ._array.data import file_sha256
from .pretrained import PretrainedRecommender


@dataclass(frozen=True)
class ContentBundle:
    features: np.ndarray
    item_ids: tuple[str, ...]
    data_fingerprint: str
    positive_pairs: np.ndarray
    n_users: int
    metadata: dict


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise DataValidationError(f"{name} must be a positive integer")
    return int(value)


def _checked_features(features, n_items):
    values = np.asarray(features)
    if values.dtype.kind not in "fiu":
        raise DataValidationError("Content features must contain real numbers")
    values = np.array(values, dtype=np.float32, copy=True)
    if (values.ndim != 2 or values.shape[0] != n_items
            or values.shape[1] == 0 or not np.isfinite(values).all()):
        raise DataValidationError("Invalid content feature shape or nonfinite values")
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    values = np.divide(values, norms, out=np.zeros_like(values),
                       where=norms > 1e-12)
    values.flags.writeable = False
    return values


def _checked_pairs(pairs, n_users, n_items):
    values = np.asarray(pairs)
    if values.size == 0:
        values = np.empty((0, 2), dtype=np.int64)
    if (values.ndim != 2 or values.shape[1] != 2
            or values.dtype.kind not in "iu"):
        raise DataValidationError("positive_pairs must be an integer (N, 2) matrix")
    if (values < 0).any() or (values[:, 0] >= n_users).any() or (values[:, 1] >= n_items).any():
        raise DataValidationError("Positive training pair is outside the mappings")
    values = np.array(values, dtype=np.int64, copy=True)
    if len(values):
        values = values[np.lexsort((values[:, 1], values[:, 0]))]
        if np.any(np.all(values[1:] == values[:-1], axis=1)):
            raise DataValidationError("Duplicate positive training pair")
    values.flags.writeable = False
    return values


def _checked_content(features, item_ids, data_fingerprint, positive_pairs, n_users, metadata):
    n_users = _positive_int(n_users, "n_users")
    if isinstance(item_ids, (str, bytes)):
        raise DataValidationError("Content item_ids must be unique raw strings")
    ids = tuple(item_ids)
    if (not ids or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)):
        raise DataValidationError("Content item_ids must be unique nonempty raw strings")
    if not isinstance(data_fingerprint, str) or not data_fingerprint.strip():
        raise DataValidationError("Content data_fingerprint is required")
    if metadata is not None and not isinstance(metadata, dict):
        raise DataValidationError("Content metadata must be a JSON object")
    try:
        copied_metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
    except (ValueError, TypeError) as exc:
        raise DataValidationError("Content metadata must be finite JSON data") from exc
    return ContentBundle(_checked_features(features, len(ids)), ids, data_fingerprint,
                         _checked_pairs(positive_pairs, n_users, len(ids)), n_users,
                         copied_metadata)


def save_content_bundle(folder, *, features, item_ids, data_fingerprint,
                        positive_pairs, n_users, metadata=None):
    """Save a new sidecar. The caller must pass only positive TRAIN pairs.

    Fingerprints, exact mapping order and training history are checked again when
    attaching the sidecar to a pretrained model. No encoder is needed to load it.
    """
    content = _checked_content(features, item_ids, data_fingerprint,
                               positive_pairs, n_users, metadata)
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise DataValidationError("Content output must be a new or empty folder")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "content.npz", features=content.features,
                        positive_pairs=content.positive_pairs)
    info = {
        "format_version": 1, "kind": "bpr-content-sidecar",
        "item_ids": list(content.item_ids),
        "data_fingerprint": content.data_fingerprint, "n_users": content.n_users,
        "dimension": content.features.shape[1],
        "profile_policy": "positive TRAIN pairs and explicit request favourites only",
        "content_sha256": file_sha256(folder / "content.npz"),
        "metadata": content.metadata,
    }
    (folder / "content_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return info


def load_content_bundle(folder):
    """Load checksummed numeric content; reject malformed metadata and arrays."""
    folder = Path(folder)
    try:
        info = json.loads((folder / "content_info.json").read_text(encoding="utf-8"))
        if (not isinstance(info, dict) or info.get("format_version") != 1
                or info.get("kind") != "bpr-content-sidecar"):
            raise DataValidationError("Unsupported content sidecar")
        if info.get("content_sha256") != file_sha256(folder / "content.npz"):
            raise DataValidationError("Content checksum mismatch")
        with np.load(folder / "content.npz", allow_pickle=False) as archive:
            content = _checked_content(
                archive["features"], info["item_ids"], info["data_fingerprint"],
                archive["positive_pairs"], info["n_users"], info.get("metadata"))
        if info.get("dimension") != content.features.shape[1]:
            raise DataValidationError("Content dimension does not match metadata")
        return content
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(f"Cannot load content sidecar: {exc}") from exc


def load_selected_weight(selection_path, base_folder, content_folder):
    """Load a validation-selected weight bound to these exact model assets.

    Explicit experimental weights may bypass selection, but the default UI and
    CLI deployment require a selection report for the actual sidecar and BPR.
    """
    selection_path, base_folder, content_folder = map(
        Path, (selection_path, base_folder, content_folder))
    try:
        report = json.loads(selection_path.read_text(encoding="utf-8"))
        base_info = json.loads((base_folder / "model_info.json").read_text(encoding="utf-8"))
        content_info = json.loads((content_folder / "content_info.json").read_text(encoding="utf-8"))
        if (not isinstance(report, dict) or report.get("format_version") != 1
                or isinstance(report.get("format_version"), bool)):
            raise DataValidationError("Unsupported hybrid selection report")
        if report.get("selection_split") != "validation":
            raise DataValidationError("Hybrid selection must originate from validation, never test")
        k = _positive_int(report.get("k"), "selection k")
        _positive_int(report.get("evaluated_users"), "selection evaluated_users")
        primary = f"ndcg@{k}"
        if report.get("primary_metric") != primary:
            raise DataValidationError("Hybrid selection primary_metric must match NDCG at the recorded k")
        trials = report.get("trials")
        if not isinstance(trials, list) or not trials:
            raise DataValidationError("Hybrid selection requires nonempty validation trials")
        for trial in trials:
            if not isinstance(trial, dict):
                raise DataValidationError("Hybrid validation trials must be JSON objects")
            for key in ("content_weight", primary, f"recall@{k}"):
                value = trial.get(key)
                if (isinstance(value, bool) or not isinstance(value, Real)
                        or not math.isfinite(value) or not 0 <= value <= 1):
                    raise DataValidationError(f"Invalid hybrid validation trial {key}")
        if len({trial["content_weight"] for trial in trials}) != len(trials):
            raise DataValidationError("Hybrid validation trials contain duplicate weights")
        weight = report.get("selected_content_weight")
        if (isinstance(weight, bool) or not isinstance(weight, Real)
                or not math.isfinite(weight) or not 0 <= weight <= 1):
            raise DataValidationError("Invalid selected_content_weight")
        if not any(trial["content_weight"] == weight for trial in trials):
            raise DataValidationError("Selected content weight is absent from the validation trials")
        fingerprint = report.get("data_fingerprint")
        if (not fingerprint or fingerprint != base_info.get("data_fingerprint")
                or fingerprint != content_info.get("data_fingerprint")):
            raise DataValidationError("Hybrid selection data fingerprint does not match the assets")
        for key, path in (
            ("base_weights_sha256", base_folder / "weights.npz"),
            ("content_sha256", content_folder / "content.npz"),
        ):
            if report.get(key) != file_sha256(path):
                raise DataValidationError(f"Hybrid selection {key} does not match the assets")
        return float(weight)
    except FileNotFoundError as exc:
        raise ConfigurationError(
            f"Hybrid selection or model assets are missing: {exc.filename}. "
            "Build content and run scripts/tune_hybrid.py on validation first; "
            "use --content-weight only for an explicit local experiment."
        ) from exc
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(f"Cannot load hybrid selection: {exc}") from exc


def rank_percentiles(scores, eligible):
    """Average rank for ties, scaled to [0,1]; constant eligible scores give zero."""
    scores = np.asarray(scores, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=np.int64)
    result = np.zeros(len(scores), dtype=np.float64)
    if eligible.size < 2:
        return result
    _, inverse, counts = np.unique(scores[eligible], return_inverse=True,
                                    return_counts=True)
    if len(counts) == 1:
        return result
    ends = np.cumsum(counts)
    starts = ends - counts
    average = (starts + ends - 1) * 0.5 / (len(eligible) - 1)
    result[eligible] = average[inverse]
    return result


class HybridRecommender(PretrainedRecommender):
    """Pretrained serving interface with an optional BPR/content score blend."""

    @classmethod
    def load(cls, base_folder, content_folder, *, content_weight=0.25,
             allow_cold_start_fallback=True, catalog_lookup=None):
        if (isinstance(content_weight, bool) or not isinstance(content_weight, Real)
                or not math.isfinite(content_weight) or not 0 <= content_weight <= 1):
            raise ConfigurationError("content_weight must be between 0 and 1")
        obj = super().load(base_folder, allow_cold_start_fallback=allow_cold_start_fallback,
                           catalog_lookup=catalog_lookup)
        content = load_content_bundle(content_folder)
        if (content.item_ids != obj._items or content.n_users != len(obj._users)
                or content.data_fingerprint != obj.provenance["data_fingerprint"]):
            raise DataValidationError("Content and base model mappings/fingerprint do not match")
        # A sidecar cannot introduce held-out interactions as profile history.
        if len(content.positive_pairs):
            n_items = len(obj._items)
            seen_codes = obj._seen[:, 0] * n_items + obj._seen[:, 1]
            positive_codes = content.positive_pairs[:, 0] * n_items + content.positive_pairs[:, 1]
            positions = np.searchsorted(seen_codes, positive_codes)
            if (positions >= len(seen_codes)).any() or not np.array_equal(
                    seen_codes[np.minimum(positions, len(seen_codes)-1)], positive_codes):
                raise DataValidationError("Content profile contains pairs outside base TRAIN history")
        obj._content = content
        obj.content_weight = float(content_weight)
        obj.provenance = dict(obj.provenance, content=content.metadata,
                              content_data_fingerprint=content.data_fingerprint,
                              hybrid_calibration="eligible-catalog average-rank percentiles")
        # Preserve the original source name at alpha=0 / absent content.
        obj._base_model_name = obj.model_name
        obj.model_name = "Hybrid"
        return obj

    @property
    def n_items(self):
        return len(self._items)

    @property
    def n_users(self):
        return len(self._users)

    def _profile(self, user, favorite_indices=()):
        item_indices = np.asarray(favorite_indices, dtype=np.int64)
        if user is not None:
            pairs = self._content.positive_pairs
            lo = np.searchsorted(pairs[:, 0], user, side="left")
            hi = np.searchsorted(pairs[:, 0], user, side="right")
            item_indices = np.union1d(item_indices, pairs[lo:hi, 1])
        if not len(item_indices):
            return None
        vector = self._content.features[item_indices].sum(axis=0, dtype=np.float64)
        norm = np.linalg.norm(vector)
        # Keep the small reduction in float64, then match the stored float32
        # matrix for BLAS. A float64 profile would promote/copy the entire
        # feature matrix for every request.
        return (vector / norm).astype(np.float32) if norm > 1e-12 else None

    def _request_scores(self, user, excluded, *, favorite_game_ids=()):
        favorite_indices = tuple(self._item_map[g] for g in favorite_game_ids)
        profile = self._profile(user, favorite_indices)
        if not self._has_profile(user):
            if profile is not None:
                return (self._content.features @ profile).astype(np.float64), "Content", True
            if not self.allow_cold_start_fallback:
                raise UnknownUserError("No trained or usable favourite profile; popularity fallback is disabled")
            return self._popularity.counts, "Popularity", True
        base = np.asarray(self._model.score_all(user), dtype=np.float64)
        if self.content_weight == 0 or profile is None:
            return base, self._base_model_name, False
        content_scores = (self._content.features @ profile).astype(np.float64)
        eligible = np.setdiff1d(np.arange(self.n_items), np.asarray(sorted(excluded), dtype=np.int64),
                                assume_unique=True)
        # If all eligible items have the same content score, blending provides no
        # new ranking signal. Preserve exact original scores and source metadata.
        if eligible.size < 2 or np.ptp(content_scores[eligible]) <= 1e-12:
            return base, self._base_model_name, False
        weight = self.content_weight
        mixed = ((1-weight) * rank_percentiles(base, eligible)
                 + weight * rank_percentiles(content_scores, eligible))
        return mixed, "Hybrid", False

    def _checked_user_exclusions(self, user_idx, excluded):
        if (isinstance(user_idx, bool) or not isinstance(user_idx, Integral)
                or not 0 <= user_idx < self.n_users):
            raise InvalidParameterError("user_idx is outside the trained mapping")
        try:
            checked = set(excluded)
        except TypeError as exc:
            raise InvalidParameterError("excluded must contain integer item indices") from exc
        if any(isinstance(i, bool) or not isinstance(i, Integral)
               or not 0 <= i < self.n_items for i in checked):
            raise InvalidParameterError("excluded item index is outside the mapping")
        return int(user_idx), checked

    def score_weight_grid_for_user(self, user_idx, weights, excluded=()):
        """Score candidate weights using one BPR and one content computation.

        Returns a score array per requested weight. Exclusions affect calibration
        only; callers must apply them when selecting their top K.
        """
        user_idx, excluded = self._checked_user_exclusions(user_idx, excluded)
        checked_weights = []
        for weight in weights:
            if (isinstance(weight, bool) or not isinstance(weight, Real)
                    or not math.isfinite(weight) or not 0 <= weight <= 1):
                raise ConfigurationError("content weights must be between 0 and 1")
            checked_weights.append(float(weight))
        base = np.asarray(self._model.score_all(user_idx) if self._has_profile(user_idx) else self._popularity.counts, dtype=np.float64)
        if not checked_weights:
            return []
        profile = self._profile(user_idx)
        if profile is None or not any(checked_weights):
            return [base.copy() for _ in checked_weights]
        content_scores = (self._content.features @ profile).astype(np.float64)
        eligible = np.setdiff1d(np.arange(self.n_items), np.asarray(sorted(excluded), dtype=np.int64),
                                assume_unique=True)
        if eligible.size < 2 or np.ptp(content_scores[eligible]) <= 1e-12:
            return [base.copy() for _ in checked_weights]
        base_rank = rank_percentiles(base, eligible)
        content_rank = rank_percentiles(content_scores, eligible)
        return [base.copy() if weight == 0 else
                (1-weight) * base_rank + weight * content_rank
                for weight in checked_weights]

    def score_all_for_user(self, user_idx, excluded=(), content_weight=None):
        """Score a known user, optionally with a request-local weight override."""
        weight = self.content_weight if content_weight is None else content_weight
        return self.score_weight_grid_for_user(user_idx, [weight], excluded)[0]

    def score_all(self, user_idx):
        """Legacy evaluator entry point, calibrated without TRAIN-seen items."""
        user_idx, _ = self._checked_user_exclusions(user_idx, ())
        return self.score_all_for_user(user_idx, self._history(user_idx))

    def recommend_games(self, raw_user_id, top_k=10, exclude_played=True,
                        genre_filter=None, max_price=None, *, extra_seen=(),
                        favorite_game_ids=()):
        if isinstance(favorite_game_ids, (str, bytes)):
            raise InvalidParameterError("favorite_game_ids must be a collection of raw game IDs")
        try:
            favorites = tuple(favorite_game_ids)
        except TypeError as exc:
            raise InvalidParameterError("favorite_game_ids must be a collection of raw game IDs") from exc
        for game_id in favorites:
            self._raw_id(game_id)
            if game_id not in self._item_map:
                raise UnknownItemError(f"Favourite game is absent from the content mapping: {game_id}")
        return super().recommend_games(
            raw_user_id, top_k, exclude_played, genre_filter, max_price,
            extra_seen=extra_seen, favorite_game_ids=tuple(dict.fromkeys(favorites)))


__all__ = ["ContentBundle", "save_content_bundle", "load_content_bundle",
           "rank_percentiles", "HybridRecommender", "load_selected_weight"]
