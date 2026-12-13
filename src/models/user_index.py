"""Memory-conscious lookup for sorted prepared source user IDs."""
from bisect import bisect_left
from collections.abc import Mapping


class UserIndex(Mapping):
    def __init__(self, ids):
        self.ids = ids
        self.fallback = None if all(a < b for a, b in zip(ids, ids[1:])) else {u:i for i,u in enumerate(ids)}

    def __len__(self): return len(self.ids)
    def __iter__(self): return iter(self.ids)
    def __getitem__(self, key):
        if self.fallback is not None: return self.fallback[key]
        index = bisect_left(self.ids, key)
        if index == len(self.ids) or self.ids[index] != key: raise KeyError(key)
        return index
