"""Registry of aggregation primitives and their implementations."""

import difflib
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Literal

import numpy as np

__all__ = [
    "KernelContext",
    "Primitive",
    "default_primitives",
    "get_kernel",
    "get_primitive",
    "list_primitives",
    "register_primitive",
]

InputType = Literal[
    "numeric", "categorical", "boolean", "datetime", "id", "rows", "any"
]


@dataclass(frozen=True)
class KernelContext:
    """Extra information a kernel may need besides the rows it aggregates."""

    all_group: np.ndarray
    """Group of every reached row before the ``where`` conditions."""
    cutoff_seconds: np.ndarray | None = None
    """Cutoff of every group in seconds since the epoch, in temporal mode."""
    row_seconds: np.ndarray | None = None
    """Time of every aggregated row in seconds since the epoch, aligned with
    ``group`` (and ``values``); given in temporal mode to primitives with
    ``requires_time`` on a table with a time column, ``None`` otherwise."""
    row_time_ns: np.ndarray | None = None
    """Exact UTC nanoseconds of the same rows when supplied by the backend.
    Use these for ordering events closer together than float seconds resolve."""


Kernel = Callable[
    [np.ndarray, np.ndarray | None, int, Mapping[str, Any], KernelContext],
    tuple[np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class Primitive:
    """Description of an aggregation primitive.

    Parameters
    ----------
    name : str
        Lowercase identifier used in canonical names.
    input_types : frozenset of str
        Semantic types of the aggregated column it accepts, or ``{"rows"}`` for
        primitives that work on rows without a column (``count``).
    output_type : str
        Semantic type of the result, or ``"same"`` for the input type.
    empty_value : {"zero", "false", "missing"}
        Result when no row is reached.
    decomposable : bool
        Whether it can be computed from cumulative sums; only those are combined
        with learned conditions by relational trees.
    requires_time : bool
        Whether it needs temporal mode.
    params : tuple of str
        Names of the parameters it takes, such as ``("q",)``.
    needs_where : bool
        Whether it is meaningless without conditions (``proportion``).
    """

    name: str
    input_types: frozenset[str]
    output_type: str
    empty_value: Literal["zero", "false", "missing"]
    decomposable: bool
    requires_time: bool = False
    params: tuple[str, ...] = ()
    needs_where: bool = False

    @property
    def takes_column(self) -> bool:
        """Whether the primitive aggregates a column rather than counting rows."""
        return "rows" not in self.input_types

    def result_type(self, input_type: str | None) -> str:
        """Semantic type of the output for a given input type."""
        if self.output_type == "same":
            return input_type or "numeric"
        return self.output_type


_NAME = re.compile(r"[a-z_][a-z0-9_]*")
_LOCK = threading.Lock()
_ENTRY_POINTS_LOCK = threading.RLock()
_PRIMITIVES: dict[str, Primitive] = {}
_KERNELS: dict[str, dict[str, Kernel]] = {}
_ENTRY_POINTS_LOADED = False
_ENTRY_POINTS_LOADING = False


def register_primitive(
    primitive: Primitive,
    *,
    backends: Mapping[str, Kernel],
    overwrite: bool = False,
) -> None:
    """Register a primitive and its implementation per backend.

    Parameters
    ----------
    primitive : Primitive
        The description.
    backends : mapping of str to callable
        Implementation for each backend. A ``"numpy"`` implementation is
        required: it is the reference every backend can fall back on.
    overwrite : bool, default=False
        Replace an existing primitive with the same name.
    """
    name = primitive.name
    # The canonical-name parser reads primitives as [a-z_][a-z0-9_]*.
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(
            "Primitive names are ASCII lowercase letters, digits and underscores, "
            f"not starting with a digit; got {name!r}."
        )
    if "numpy" not in backends:
        raise ValueError(f"Primitive {name!r} needs a 'numpy' implementation.")
    with _LOCK:
        if name in _PRIMITIVES and not overwrite:
            raise ValueError(
                f"Primitive {name!r} is already registered; pass overwrite=True."
            )
        _PRIMITIVES[name] = primitive
        _KERNELS[name] = dict(backends)


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED, _ENTRY_POINTS_LOADING
    if _ENTRY_POINTS_LOADED:
        return
    # Other threads wait until every hook has registered its primitives. A hook
    # that looks primitives up re-enters the lock in the same thread and
    # returns at once.
    with _ENTRY_POINTS_LOCK:
        if _ENTRY_POINTS_LOADED or _ENTRY_POINTS_LOADING:
            return
        _ENTRY_POINTS_LOADING = True
        try:
            for entry in entry_points(group="sklink.primitives"):
                hook = entry.load()
                hook()
        finally:
            _ENTRY_POINTS_LOADING = False
            _ENTRY_POINTS_LOADED = True


def get_primitive(name: str) -> Primitive:
    """Return a registered primitive by name."""
    _load_entry_points()
    try:
        return _PRIMITIVES[name]
    except KeyError:
        close = difflib.get_close_matches(name, list(_PRIMITIVES), n=3)
        hint = f" Did you mean {close}?" if close else ""
        raise ValueError(f"Unknown primitive {name!r}.{hint}") from None


def get_kernel(name: str, backend: str = "numpy") -> Kernel:
    """Return the implementation of a primitive for a backend (NumPy fallback)."""
    get_primitive(name)
    kernels = _KERNELS[name]
    return kernels.get(backend, kernels["numpy"])


def list_primitives() -> list[str]:
    """Names of the registered primitives, sorted."""
    _load_entry_points()
    return sorted(_PRIMITIVES)


_DEFAULTS: dict[str, tuple[str, ...]] = {
    "rows": ("count", "exists"),
    "numeric": ("sum", "mean", "min", "max", "std", "last", "trend"),
    "categorical": ("nunique", "mode"),
    "boolean": ("any", "all", "mean"),
    "id": ("nunique",),
    "datetime": ("time_since_last", "time_since_first"),
}


def default_primitives(input_type: str) -> tuple[str, ...]:
    """Primitives generated by default for a column of the given semantic type.

    ``"rows"`` gives the row primitives. Primitives that require time
    (``time_since_*``, ``last`` and ``trend``) are used only in temporal mode
    and on tables with a time column; the caller drops them otherwise.
    """
    return _DEFAULTS.get(input_type, ())
