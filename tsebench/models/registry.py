"""Name -> adapter-factory registry.

Adapters register lazily (import the module, call `register`) so that a model's
heavy deps are only imported inside its own Docker image, never in the scoring
image.
"""
from __future__ import annotations

from typing import Callable, Dict

from tsebench.models.base import TSEModel

_REGISTRY: Dict[str, Callable[..., TSEModel]] = {}


def register(name: str) -> Callable[[Callable[..., TSEModel]], Callable[..., TSEModel]]:
    def deco(factory: Callable[..., TSEModel]) -> Callable[..., TSEModel]:
        if name in _REGISTRY:
            raise ValueError(f"model already registered: {name}")
        _REGISTRY[name] = factory
        return factory

    return deco


def build(name: str, **kwargs) -> TSEModel:
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)
