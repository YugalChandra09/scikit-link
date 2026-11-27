"""Dates and durations shared by every reader of ``X`` and every time parameter.

:func:`sklink.utils.validation.check_relational_X` and
:class:`sklink.model_selection.TemporalCutoffSplit` must agree on which values are
cutoffs and on their instant, or a split would not match what the model sees.
Duration strings (``gap``, ``label_horizon``, featurizer ``windows``) follow one
grammar, read by :func:`parse_duration`.
"""

import datetime as dt
import re
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["objects_to_datetime", "parse_duration"]


def _is_missing(value: Any) -> bool:
    # ``None``, float ``NaN``, ``pandas.NaT`` and ``numpy.datetime64("NaT")``.
    if value is None:
        return True
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return bool(value != value)


def objects_to_datetime(values: NDArray[Any], column: str) -> NDArray[np.datetime64]:
    """Convert an object array of dates or datetimes to ``datetime64``.

    Strings are not parsed: a cutoff must already be a date. Timezone-aware
    values are converted to UTC; mixing them with naive values is an error.
    Missing values become ``NaT``, so the caller decides how to report them.

    Parameters
    ----------
    values : ndarray of object
        The column.
    column : str
        How messages name the column, such as ``"'cutoff'"`` or
        ``"at position 1"``.

    Returns
    -------
    values : ndarray of datetime64
    """
    present = [v for v in values.tolist() if not _is_missing(v)]
    types = {type(v) for v in present}
    if not all(issubclass(t, dt.date | np.datetime64) for t in types):
        raise ValueError(
            f"The time column {column} of X must hold dates or datetimes; "
            f"it holds {sorted(t.__name__ for t in types)}."
        )
    aware = [isinstance(v, dt.datetime) and v.tzinfo is not None for v in present]
    if any(aware) and not all(aware):
        raise ValueError(
            f"The time column {column} of X mixes timezone-aware and naive datetimes."
        )
    out = [
        None
        if _is_missing(v)
        else (
            v.astimezone(dt.UTC).replace(tzinfo=None)
            if isinstance(v, dt.datetime) and v.tzinfo is not None
            else v
        )
        for v in values.tolist()
    ]
    # The unit is inferred from the values; with none present, a generic unit
    # would be deprecated in NumPy.
    return np.array(out, dtype="datetime64" if present else "datetime64[ns]")


_Unit = Literal["W", "D", "h", "m", "s", "ms", "us", "ns"]
# Fixed-length units only: months and years have no fixed length.
_UNITS: dict[str, _Unit] = {
    "w": "W",
    "d": "D",
    "h": "h",
    "min": "m",
    "s": "s",
    "ms": "ms",
    "us": "us",
    "ns": "ns",
}
_DURATION_SYNTAX = re.compile(r"(?:\d+\s*[A-Za-z]+\s*)+")
_DURATION_PART = re.compile(r"(\d+)\s*([A-Za-z]+)")


def parse_duration(name: str, text: str) -> np.timedelta64:
    """Parse ``"30D"``, ``"12h"`` or ``"1D12h"`` into a ``numpy.timedelta64``.

    Integers followed by a unit, possibly several (``"1D12h"``) and with a
    leading ``-``. Units are ``W``, ``D``, ``h``, ``min``, ``s``, ``ms``, ``us``
    and ``ns``, case-insensitive except the last four. A bare ``m`` is refused
    with a hint, since it could mean minutes or months.

    Parameters
    ----------
    name : str
        Parameter name used in error messages.
    text : str
        The duration.

    Returns
    -------
    duration : numpy.timedelta64

    Raises
    ------
    ValueError
        If the text does not follow the grammar or uses an unknown unit.
    """
    body = text.strip()
    negative = body.startswith("-")
    if negative:
        body = body[1:].lstrip()
    if not _DURATION_SYNTAX.fullmatch(body):
        raise ValueError(
            f"{name}={text!r} is not a duration. Use an integer and a unit, such "
            "as '30D' or '12h', with units W, D, h, min, s, ms, us or ns."
        )
    total = np.timedelta64(0, "ns")
    for count, unit in _DURATION_PART.findall(body):
        key = unit if unit in ("ms", "us", "ns", "min") else unit.lower()
        if unit == "m":
            raise ValueError(
                f"{name}={text!r} uses the unit {unit!r}, which could mean minutes "
                "or months. Write 'min' for minutes; months have no fixed length."
            )
        if key not in _UNITS:
            raise ValueError(
                f"{name}={text!r} uses the unknown unit {unit!r}. Use W, D, h, min, "
                "s, ms, us or ns; months and years have no fixed length."
            )
        total = total + np.timedelta64(int(count), _UNITS[key])
    return -total if negative else total
