# -*- coding: utf-8 -*-
from collections.abc import MutableMapping, Mapping


class FreqMapping(MutableMapping):
    """A dict-like view over the prefix dictionary stored in the Rust core."""

    def __init__(self, core):
        self._core = core

    def __getitem__(self, key):
        if not isinstance(key, str):
            raise KeyError(key)
        value = self._core.get_freq(key)
        if value is None:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value):
        self._core.set_freq(key, int(value))

    def __delitem__(self, key):
        if not isinstance(key, str) or not self._core.del_freq(key):
            raise KeyError(key)

    def __contains__(self, key):
        return isinstance(key, str) and self._core.contains(key)

    def __iter__(self):
        for key, _ in self._core.iter_items():
            yield key

    def __len__(self):
        return self._core.len()

    def get(self, key, default=None):
        if not isinstance(key, str):
            return default
        value = self._core.get_freq(key)
        if value is None:
            return default
        return value

    def items(self):
        return iter(self._core.iter_items())

    def keys(self):
        return iter(self)

    def values(self):
        return (value for _, value in self._core.iter_items())

    def copy(self):
        return dict(self._core.iter_items())


class IdfMapping(Mapping):
    """A read-only mapping over the inverse document frequency table."""

    def __init__(self, store):
        self._store = store

    def __getitem__(self, key):
        if not isinstance(key, str):
            raise KeyError(key)
        value = self._store.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __contains__(self, key):
        return isinstance(key, str) and self._store.get(key) is not None

    def __iter__(self):
        for key, _ in self._store.iter_items():
            yield key

    def __len__(self):
        return self._store.len()

    def get(self, key, default=None):
        if not isinstance(key, str):
            return default
        value = self._store.get(key)
        if value is None:
            return default
        return value

    def items(self):
        return iter(self._store.iter_items())

    def keys(self):
        return iter(self)

    def values(self):
        return (value for _, value in self._store.iter_items())
