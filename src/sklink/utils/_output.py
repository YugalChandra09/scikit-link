"""Output formats shared by :mod:`sklink.datasets` and ``Database.table``.

Only the standard library is imported: the table libraries are looked up, not
imported, so ``import sklink`` stays free of optional dependencies.
"""

import importlib.util
from typing import Literal

__all__ = ["OUTPUTS", "Output", "resolve_output"]

Output = Literal["auto", "pandas", "polars", "pyarrow", "numpy"]
OUTPUTS: tuple[str, ...] = ("auto", "pandas", "polars", "pyarrow", "numpy")


def resolve_output(output: str) -> str:
    """Validate ``output`` and turn ``"auto"`` into pandas, or NumPy without it.

    Raises
    ------
    ValueError
        If ``output`` is not one of :data:`OUTPUTS`.
    ImportError
        If ``output`` names a library that is not installed.
    """
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {list(OUTPUTS)}, got {output!r}.")
    if output == "auto":
        return "pandas" if importlib.util.find_spec("pandas") is not None else "numpy"
    if output != "numpy" and importlib.util.find_spec(output) is None:
        raise ImportError(
            f"output={output!r} requires {output}, which is not installed. "
            f"Install it with `pip install {output}` or choose another output."
        )
    return output
