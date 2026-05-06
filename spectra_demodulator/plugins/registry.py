from __future__ import annotations

from typing import Dict, Type

from .base import CustomDemodulator


_REGISTRY: Dict[str, Type[CustomDemodulator]] = {}


def register_demodulator(name: str):
    """
    Decorator to register a custom demodulator class.
    """

    def wrapper(cls: Type[CustomDemodulator]):
        _REGISTRY[name] = cls
        return cls

    return wrapper


def get_demodulator(name: str) -> Type[CustomDemodulator]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown custom demodulator: {name}")
    return _REGISTRY[name]


def list_demodulators():
    return sorted(_REGISTRY.keys())

