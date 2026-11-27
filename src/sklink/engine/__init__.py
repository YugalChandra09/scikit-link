"""Evaluation of expressions on a database: the only layer that reads data.

This is a semi-public API, stable for backend authors. End users only pick a
backend by name with :func:`sklink.set_config`.
"""

from importlib.metadata import entry_points
from typing import Any

from sklink._config import get_config
from sklink.engine._cache import clear_cache
from sklink.engine._numpy import NumpyBackend
from sklink.engine._protocol import (
    Backend,
    ChildBlock,
    FeatureBlock,
    Population,
    ResolvedPopulation,
    Session,
    Visibility,
)
from sklink.exceptions import BackendError

__all__ = [
    "Backend",
    "ChildBlock",
    "FeatureBlock",
    "Population",
    "ResolvedPopulation",
    "Session",
    "Visibility",
    "clear_cache",
    "get_backend",
    "list_backends",
]

_BACKENDS: dict[str, Any] = {"numpy": NumpyBackend()}


def _discover() -> None:
    for entry in entry_points(group="sklink.backends"):
        if entry.name not in _BACKENDS:
            _BACKENDS[entry.name] = entry.load()()


def list_backends() -> list[str]:
    """Names of the available backends."""
    _discover()
    return sorted(_BACKENDS)


def get_backend(name: str | None = None) -> Backend:
    """Return a backend by name; ``None`` uses the configured one."""
    name = name or get_config()["backend"]
    if name not in _BACKENDS:
        _discover()
    try:
        return _BACKENDS[name]  # type: ignore[no-any-return]
    except KeyError:
        raise BackendError(
            f"Unknown backend {name!r}. Available backends: {list_backends()}."
        ) from None
