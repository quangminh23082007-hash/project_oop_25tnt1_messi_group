"""Explicit adapter for the repository's compact dataset implementation.

Only this boundary knows its storage layout. Foreign protocols use public rows.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class CompactInteractions:
    users: np.ndarray
    items: np.ndarray
    ratings: np.ndarray
    offsets: np.ndarray
    keys: np.ndarray


def compact_interactions(dataset):
    # Foreign providers and demo fixtures do not require optional parquet dependencies.
    if type(dataset).__module__ != "src.data.dataset":
        return None
    from src.data.dataset import InteractionDataset
    if type(dataset) is not InteractionDataset:
        return None
    # Instance overrides must be checked through the generic public contract.
    if any(name in vars(dataset) for name in ("get_user_seen_items", "get_user_positive_items")):
        return None
    return CompactInteractions(dataset._users, dataset._items, dataset._ratings,
                               dataset._indptr, dataset._keys)


def pair_keys(dataset):
    compact = compact_interactions(dataset)
    if compact is not None:
        return compact.keys
    stride = max(dataset.num_items, 1)
    keys = np.fromiter((int(r.user_id) * stride + int(r.item_id)
                       for r in dataset.interactions), dtype=np.int64,
                       count=dataset.num_interactions)
    keys.sort()
    return keys


def overlaps(left, right):
    if not len(left) or not len(right):
        return False
    for start in range(0, len(right), 65536):
        chunk = right[start:start + 65536]
        positions = np.searchsorted(left, chunk)
        valid = positions < len(left)
        if np.any(left[positions[valid]] == chunk[valid]):
            return True
    return False
