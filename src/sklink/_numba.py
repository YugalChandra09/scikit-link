"""Numba acceleration of the tree kernels.

Numba is a dependency where it publishes wheels (not on Intel macOS, nor on
Python versions it does not support yet); without it the NumPy loops are
used. This module decides once per process whether it can be used, and reads the
``tree_kernels`` option of :func:`sklink.set_config` each time a fit or a
prediction asks for it. The kernels themselves live in
``sklink.tree._numba_kernels``, which is imported only when they are used,
so that ``import sklink`` never imports Numba.

Both implementations give exactly the same numbers: the compiled kernels
perform the same floating-point operations in the same order as the NumPy
code they replace (sums in input order, no fused multiply-add, no reordering
by ``fastmath``), and they are only used for the criteria and inputs where
that is guaranteed. The option therefore changes speed, never models.
"""

import functools
import importlib.util
import sys

from sklink._config import get_config

__all__ = ["numba_available", "use_numba"]


@functools.cache
def _unavailable_reason() -> str | None:
    """Why Numba cannot be used here, or ``None`` when it can."""
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if is_gil_enabled is not None and not is_gil_enabled():
        # Numba's support of these builds is recent and the kernels are not
        # tested on them (the free-threaded session installs no extras).
        return "this free-threaded Python build does not use Numba"
    if importlib.util.find_spec("numba") is None:
        return "Numba is not installed"
    try:
        import numba  # noqa: F401
    except Exception as exc:  # pragma: no cover - e.g. a NumPy too new for it
        return f"importing Numba failed ({type(exc).__name__}: {exc})"
    return None


def numba_available() -> bool:
    """Whether Numba is installed and usable by this interpreter.

    It is not used on free-threaded Python builds, nor when its import fails
    (for example with a NumPy version it does not support).
    """
    return _unavailable_reason() is None


def use_numba() -> bool:
    """Whether the tree kernels run compiled with Numba, per ``tree_kernels``.

    ``"auto"`` uses Numba when it is available; ``"numpy"`` never does;
    ``"numba"`` requires it.
    """
    choice = get_config()["tree_kernels"]
    if choice == "numpy":
        return False
    reason = _unavailable_reason()
    if choice == "numba" and reason is not None:
        raise ImportError(
            f"tree_kernels='numba' cannot be used: {reason}. Install Numba with "
            "`pip install numba` (on a Python build with the GIL), or use "
            "tree_kernels='auto'."
        )
    return reason is None
