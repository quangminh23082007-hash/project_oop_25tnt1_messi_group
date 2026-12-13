"""Look up binary train labels in the prepared dataset paired with a CPU bundle."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
import json
from pathlib import Path
from threading import Lock
from zipfile import BadZipFile

import numpy as np

from src.models._array.data import fingerprint


@dataclass
class _History:
    offsets: np.ndarray
    items: np.ndarray

    @classmethod
    def from_pairs(cls, pairs, n_users, n_items):
        users, items = pairs.T
        if (np.any(users[1:] < users[:-1]) or users.min() < 0 or users.max() >= n_users
                or items.min() < 0 or items.max() >= n_items):
            raise ValueError("Invalid prepared train history.")
        offsets = np.empty(n_users + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(np.bincount(users, minlength=n_users), out=offsets[1:])
        return cls(offsets, items.astype(np.min_scalar_type(n_items - 1)))

    def for_user(self, index):
        return self.items[self.offsets[index]:self.offsets[index + 1]]


_lock = Lock()


@lru_cache(maxsize=1)
def _load(folder, expected, signature):
    # The stat signature invalidates this cache when the prepared files change.
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    if report.get("format_version") != 3 or report.get("fingerprint") != expected:
        return None
    mapping = json.loads((folder / "mappings.json").read_text(encoding="utf8"))
    users, items = mapping["user_ids"], mapping["item_ids"]
    with np.load(folder / "dataset.npz", allow_pickle=False) as arrays:
        if fingerprint(mapping, arrays) != expected:
            return None
        if any(a >= b for a, b in pairwise(users)):
            raise ValueError("Expected ordered, unique prepared user IDs.")
        seen = _History.from_pairs(arrays["train_seen"], len(users), len(items))
        positive = _History.from_pairs(arrays["train"], len(users), len(items))
    return users, items, seen, positive


def prepared_feedback(folder: Path, expected: str | None, user_id: str) -> dict[str, bool]:
    if not expected:
        return {}
    try:
        stats = [(folder / name).stat() for name in ("report.json", "mappings.json", "dataset.npz")]
        signature = tuple((s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)
        with _lock:
            data = _load(folder, expected, signature)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        return {}
    if data is None:
        return {}
    users, items, seen, positive = data
    user_id = user_id.strip()
    index = bisect_left(users, user_id)
    if index == len(users) or users[index] != user_id:
        return {}
    liked = set(positive.for_user(index))
    return {items[i]: i in liked for i in seen.for_user(index)}
