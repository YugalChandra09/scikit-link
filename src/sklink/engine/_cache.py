"""Process-local, thread-safe LRU cache of evaluated values.

Entries are keyed by the database fingerprint, so a new database never reuses
them. Only values computed from data are stored, never learned state.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

from sklink._config import get_config

__all__ = ["cached"]

T = TypeVar("T")
_LOCK = threading.Lock()
_ENTRIES: "OrderedDict[Hashable, tuple[Any, int]]" = OrderedDict()
_SIZE = 0


def _nbytes(value: Any) -> int:
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if isinstance(value, tuple | list):
        return sum(_nbytes(v) for v in value)
    return 64


def cached[T](key: Hashable, compute: Callable[[], T]) -> T:
    """Return the cached value for ``key`` or compute and store it."""
    global _SIZE
    limit = get_config()["cache_bytes"]
    if limit <= 0:
        return compute()
    with _LOCK:
        hit = _ENTRIES.get(key)
        if hit is not None:
            _ENTRIES.move_to_end(key)
            return hit[0]  # type: ignore[no-any-return]
    value = compute()
    size = _nbytes(value)
    if size > limit:
        return value
    with _LOCK:
        if key not in _ENTRIES:
            _ENTRIES[key] = (value, size)
            _SIZE += size
        while limit < _SIZE and _ENTRIES:
            _, (_, old) = _ENTRIES.popitem(last=False)
            _SIZE -= old
    return value


def clear_cache() -> None:
    """Drop every entry."""
    global _SIZE
    with _LOCK:
        _ENTRIES.clear()
        _SIZE = 0
