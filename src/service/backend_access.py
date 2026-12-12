"""Serving boundary for legacy native models and BaseRecommender lifecycle.

The legacy format has no public mapping/lifecycle API. Keep knowledge of that
format here until model owners provide one; inference policies use these views.
"""
from collections.abc import Mapping, Sequence
from typing import Any
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from src.contracts.interfaces import BaseRecommender
from src.contracts.exceptions import DataValidationError

@dataclass(frozen=True)
class NativeServingMetadata:
    users: Mapping[str, int]
    items: Sequence[str]
    item_map: Mapping[str, int]
    popularity: Any
    seen: np.ndarray

    def history(self, user):
        lo, hi = np.searchsorted(self.seen[:, 0], [user, user + 1])
        return self.seen[lo:hi, 1]


def legacy_serving_fields(model):
    fields = tuple(getattr(model, name, None) for name in ("_users", "_items", "_seen"))
    for name, value in zip(("user mapping", "item mapping", "train history"), fields):
        if value is None:
            raise DataValidationError(f"Native serving metadata is missing its {name}.")
    return fields


def native_metadata(model):
    public = getattr(model, "serving_metadata", None)
    if public is not None:
        if not isinstance(public, NativeServingMetadata):
            raise DataValidationError("Invalid public native serving metadata.")
        users, items, seen = public.users, public.items, public.seen
        item_map, popularity = public.item_map, public.popularity
    else:
        users, items, seen = legacy_serving_fields(model)
        item_map = getattr(model, "_item_map", None)
        popularity = getattr(model, "_popularity", None)
    if not isinstance(users, Mapping) or not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise DataValidationError("Native serving metadata requires user and item mappings.")
    if not isinstance(seen, np.ndarray) or seen.ndim != 2 or seen.shape[1] != 2 or seen.dtype.kind not in "iu":
        raise DataValidationError("Native serving history must be an integer (N, 2) array.")
    if not isinstance(item_map, Mapping):
        raise DataValidationError("Native serving metadata is missing its item index mapping.")
    seen = seen.view()
    seen.flags.writeable = False
    return NativeServingMetadata(
        MappingProxyType(users), tuple(items), MappingProxyType(item_map), popularity, seen,
    )


def invalidate_fitted_model(model):
    public = getattr(model, "invalidate", None)
    if callable(public):
        public()
        return
    # Compatibility with the BaseRecommender supplied by this repository.
    if isinstance(model, BaseRecommender):
        for attr, value in (("_is_fitted", False), ("_num_users", 0),
                ("_num_items", 0), ("_mapping_fingerprint", None), ("_train_fingerprint", None)):
            setattr(model, attr, value)
