"""A tiny case-insensitive registry used for datasets, backbones and models."""

from collections import OrderedDict


class Registry:
    """Map canonical names to constructors/classes with decorator support."""

    def __init__(self, name, allow_override=False):
        self.name = name
        self.allow_override = allow_override
        self._items = OrderedDict()
        self._lookup = {}

    def register(self, name, obj=None, *, override=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Registry name must be a non-empty string.")
        allow = self.allow_override if override is None else bool(override)

        def _register(target):
            if name in self._items and not allow:
                raise ValueError(f"{self.name} '{name}' is already registered.")
            self._items[name] = target
            self._lookup[name.lower()] = name
            return target

        return _register if obj is None else _register(obj)

    def _resolve(self, name):
        if not isinstance(name, str):
            raise TypeError(f"{self.name} name must be a string, got {name!r}")
        if name in self._items:
            return name
        canonical = self._lookup.get(name.lower())
        if canonical is None:
            raise KeyError(
                f"Unknown {self.name} '{name}'. Available: {list(self._items)}"
            )
        return canonical

    def get(self, name, default=None):
        try:
            return self._items[self._resolve(name)]
        except KeyError:
            if default is not None:
                return default
            raise

    def create(self, name, *args, **kwargs):
        target = self.get(name)
        return target(*args, **kwargs)

    def keys(self):
        return list(self._items.keys())

    def values(self):
        return list(self._items.values())

    def items(self):
        return list(self._items.items())

    def __contains__(self, name):
        try:
            self._resolve(name)
            return True
        except (KeyError, TypeError):
            return False

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return f"Registry({self.name!r}, keys={self.keys()!r})"
