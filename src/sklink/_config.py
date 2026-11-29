"""Global configuration of resources and performance.

Configuration never changes numerical results: anything that affects a model is a
hyperparameter of the estimator. Values are thread-local, like scikit-learn's.
"""

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["config_context", "get_config", "set_config"]

_DEFAULTS: dict[str, Any] = {
    "backend": "numpy",
    "cache_bytes": 256 * 2**20,
    "engine_threads": None,
    "chunk_rows": 65_536,
    "warn_pickle_bytes": 100 * 2**20,
    "tree_kernels": "auto",
}
_TREE_KERNELS = ("auto", "numpy", "numba")
_ENV_PREFIX = "SKLINK_"
_local = threading.local()


def _validate(name: str, value: Any) -> Any:
    if name not in _DEFAULTS:
        raise TypeError(f"Unknown configuration option {name!r}.")
    if value is None and name == "engine_threads":
        return None
    if name == "backend":
        if not isinstance(value, str) or not value:
            raise ValueError("backend must be a non-empty string.")
        return value
    if name == "tree_kernels":
        if value not in _TREE_KERNELS:
            raise ValueError(
                f"tree_kernels must be one of {_TREE_KERNELS}, got {value!r}."
            )
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    minimum = 1 if name in {"engine_threads", "chunk_rows"} else 0
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _from_environment() -> dict[str, Any]:
    config = dict(_DEFAULTS)
    for name, default in _DEFAULTS.items():
        variable = _ENV_PREFIX + name.upper()
        raw = os.environ.get(variable)
        if raw is None:
            continue
        if isinstance(default, str):
            value: Any = raw
        else:
            try:
                value = int(raw)
            except ValueError:
                raise ValueError(
                    f"The environment variable {variable} must be an integer."
                ) from None
        config[name] = _validate(name, value)
    return config


_GLOBAL = _from_environment()


def _get_threadlocal_config() -> dict[str, Any]:
    if not hasattr(_local, "config"):
        _local.config = dict(_GLOBAL)
    config: dict[str, Any] = _local.config
    return config


def get_config() -> dict[str, Any]:
    """Return a copy of the current configuration.

    Returns
    -------
    config : dict
        Keys are the parameters of :func:`set_config`.

    Examples
    --------
    >>> import sklink
    >>> sklink.get_config()["backend"]
    'numpy'
    """
    return dict(_get_threadlocal_config())


def set_config(
    *,
    backend: str | None = None,
    cache_bytes: int | None = None,
    engine_threads: int | None = None,
    chunk_rows: int | None = None,
    warn_pickle_bytes: int | None = None,
    tree_kernels: str | None = None,
) -> None:
    """Set resource options for the current thread.

    Parameters left as ``None`` keep their current value. Environment variables
    with the ``SKLINK_`` prefix (``SKLINK_CACHE_BYTES``...) provide the initial
    values.

    Parameters
    ----------
    backend : str, default=None
        Name of the evaluation backend. ``"numpy"`` is the in-memory reference.
    cache_bytes : int, default=None
        Size of the expression cache in bytes. ``0`` disables it.
    engine_threads : int, default=None
        Threads used by the engine.
    chunk_rows : int, default=None
        Number of population rows evaluated at once by ``transform`` and
        ``predict``.
    warn_pickle_bytes : int, default=None
        Size above which pickling an in-memory database emits a
        :class:`~sklink.exceptions.PerformanceWarning`.
    tree_kernels : {"auto", "numpy", "numba"}, default=None
        Implementation of the inner loops of relational trees, forests and
        gradient boosting.
        ``"auto"`` (the initial value) compiles them with Numba when it is
        installed (a dependency where Numba has wheels) and supported, and
        uses NumPy otherwise; ``"numpy"`` always uses NumPy; ``"numba"``
        requires Numba. Both give exactly the same models and predictions.
        Forests read it when ``fit`` starts and pass it to their workers.

    Examples
    --------
    >>> import sklink
    >>> previous = sklink.get_config()["chunk_rows"]
    >>> sklink.set_config(chunk_rows=10_000)
    >>> sklink.get_config()["chunk_rows"]
    10000
    >>> sklink.set_config(chunk_rows=previous)
    """
    config = _get_threadlocal_config()
    new = {
        "backend": backend,
        "cache_bytes": cache_bytes,
        "engine_threads": engine_threads,
        "chunk_rows": chunk_rows,
        "warn_pickle_bytes": warn_pickle_bytes,
        "tree_kernels": tree_kernels,
    }
    validated = {k: _validate(k, v) for k, v in new.items() if v is not None}
    if "backend" in validated:
        # Imported here: the engine reads this module's configuration.
        from sklink.engine import list_backends

        available = list_backends()
        if validated["backend"] not in available:
            raise ValueError(
                f"Unknown backend {validated['backend']!r}. Available backends: "
                f"{available}."
            )
    config.update(validated)


@contextmanager
def config_context(**new_config: Any) -> Iterator[None]:
    """Temporarily change the configuration inside a ``with`` block.

    Parameters
    ----------
    **new_config
        Same keywords as :func:`set_config`.

    Examples
    --------
    >>> import sklink
    >>> with sklink.config_context(cache_bytes=0):
    ...     sklink.get_config()["cache_bytes"]
    0
    """
    old = get_config()
    set_config(**new_config)
    try:
        yield
    finally:
        _get_threadlocal_config().clear()
        _get_threadlocal_config().update(old)
