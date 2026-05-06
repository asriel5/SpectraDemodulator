from collections import defaultdict


class Registry:
    """
    Simple registry for preprocessors, feature extractors, models, and metrics.
    """

    def __init__(self):
        self._items = defaultdict(dict)

    def register(self, group, name, func):
        self._items[group][name] = func

    def get(self, group, name):
        if name not in self._items[group]:
            raise KeyError(f"Unknown {group}: {name}")
        return self._items[group][name]

    def list(self, group):
        return sorted(self._items[group].keys())
