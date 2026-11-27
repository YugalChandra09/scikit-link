"""Cross-validation by cutoff time for models in temporal mode."""

from __future__ import annotations

import datetime as dt
import itertools
import re
import warnings
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils import check_consistent_length

__all__ = ["TemporalCutoffSplit"]

Duration = str | dt.timedelta | np.timedelta64

_PARAMS = ("time", "n_splits", "gap", "label_horizon", "test_size", "max_train_size")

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


def _parse_duration(name: str, text: str) -> np.timedelta64:
    """Parse ``"30D"``, ``"12h"`` or ``"1D12h"`` into a ``numpy.timedelta64``."""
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
        if key not in _UNITS:
            raise ValueError(
                f"{name}={text!r} uses the unknown unit {unit!r}. Use W, D, h, min, "
                "s, ms, us or ns; months and years have no fixed length."
            )
        total = total + np.timedelta64(int(count), _UNITS[key])
    return -total if negative else total


def _check_duration(name: str, value: Any) -> np.timedelta64:
    """Validate ``gap`` or ``label_horizon`` and return it as a timedelta64."""
    if value is None:
        return np.timedelta64(0, "ns")
    if isinstance(value, str):
        duration = _parse_duration(name, value)
    elif isinstance(value, np.timedelta64):
        if np.isnat(value):
            raise ValueError(f"{name} must be a duration, got NaT.")
        unit = np.datetime_data(value.dtype)[0]
        if unit in ("Y", "M", "generic"):
            raise ValueError(
                f"{name} must have a fixed-length unit; got a timedelta64 in "
                f"unit {unit!r}."
            )
        duration = value
    elif isinstance(value, dt.timedelta):
        duration = np.timedelta64(value)
    else:
        raise TypeError(
            f"{name} must be None, a string such as '30D', a datetime.timedelta "
            f"or a numpy.timedelta64, got {type(value).__name__}."
        )
    if duration < np.timedelta64(0, "ns"):
        raise ValueError(f"{name} must be non-negative.")
    return duration


def _objects_to_datetime(values: NDArray[Any], column: str) -> NDArray[np.datetime64]:
    """Convert an object array of dates or datetimes without parsing strings."""
    types = {type(v) for v in values}
    if not all(issubclass(t, dt.date | np.datetime64) for t in types):
        if type(None) in types or any(t.__name__ == "NaTType" for t in types):
            raise ValueError(f"The time column {column} of X has missing values.")
        raise ValueError(
            f"The time column {column} of X must hold dates or datetimes; "
            f"it holds {sorted(t.__name__ for t in types)}."
        )
    aware = [isinstance(v, dt.datetime) and v.tzinfo is not None for v in values]
    if any(aware):
        if not all(aware):
            raise ValueError(
                f"The time column {column} of X mixes timezone-aware and naive "
                "datetimes."
            )
        values = np.array(
            [v.astimezone(dt.UTC).replace(tzinfo=None) for v in values], dtype=object
        )
    return np.array(values.tolist(), dtype="datetime64")


def _as_datetime(values: NDArray[Any], column: str) -> NDArray[np.datetime64]:
    if values.dtype.kind == "M":
        result: NDArray[np.datetime64] = values
    elif values.dtype == object:
        result = _objects_to_datetime(values, column)
    else:
        raise ValueError(
            f"The time column {column} of X must hold dates or datetimes; "
            f"it has dtype {values.dtype}."
        )
    if np.isnat(result).any():
        raise ValueError(f"The time column {column} of X has missing values.")
    return result


def _read_cutoffs(X: Any, time: Any) -> NDArray[np.datetime64]:
    """Return the cutoff of each row of ``X`` as ``datetime64``."""
    import narwhals as nw

    if isinstance(time, bool) or not isinstance(time, str | int | np.integer):
        raise TypeError(
            f"time must be a column name or an integer position, got "
            f"{type(time).__name__}."
        )
    frame = nw.from_native(X, eager_only=True, pass_through=True)
    if isinstance(frame, nw.DataFrame):
        columns = frame.columns
        if isinstance(time, str):
            if time not in columns:
                raise ValueError(f"The time column {time!r} is not a column of X.")
            name = time
        else:
            if not -len(columns) <= time < len(columns):
                raise ValueError(
                    f"time={time} is out of range for X with {len(columns)} columns."
                )
            name = columns[int(time)]
        series = frame.get_column(name)
        label = repr(name)
        if series.null_count() > 0:
            raise ValueError(f"The time column {label} of X has missing values.")
        dtype = series.dtype
        if isinstance(dtype, nw.Datetime) and dtype.time_zone is not None:
            series = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        if not (
            isinstance(dtype, nw.Datetime) or dtype == nw.Date or dtype == nw.Object
        ):
            raise ValueError(
                f"The time column {label} of X must hold dates or datetimes; "
                f"it has type {dtype}."
            )
        return _as_datetime(np.asarray(series.to_numpy()), label)

    if isinstance(time, str):
        raise ValueError(
            f"time={time!r} is a column name, but X has no column names. Pass "
            "the integer position of the time column or a DataFrame."
        )
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError(f"X must be 2-D, got an array with {array.ndim} dimensions.")
    if not -array.shape[1] <= time < array.shape[1]:
        raise ValueError(
            f"time={time} is out of range for X with {array.shape[1]} columns."
        )
    return _as_datetime(array[:, int(time)], f"at position {int(time)}")


class TemporalCutoffSplit(BaseCrossValidator):  # type: ignore[misc]
    """Time-ordered cross-validation over the cutoff column of ``X``.

    Splits are defined by cutoff **values**, not by row positions: ``X`` does
    not have to be sorted, and all samples with the same cutoff fall on the
    same side of a split. In every split, each training cutoff is earlier than
    every test cutoff. Training windows grow with each split (an expanding
    window) unless ``max_train_size`` is set.

    Use it with a model in temporal mode (built with ``time=``). For static
    data, use the scikit-learn splitters unchanged:
    :class:`~sklearn.model_selection.KFold`,
    :class:`~sklearn.model_selection.StratifiedKFold` or
    :class:`~sklearn.model_selection.GroupKFold` with ``groups=X[key]``.

    The same entity can appear in training and in test with different cutoffs;
    that is expected in temporal prediction. As with
    :class:`~sklearn.model_selection.TimeSeriesSplit`, the test sets do not
    cover every sample, so it cannot be used with
    :func:`~sklearn.model_selection.cross_val_predict`.

    Parameters
    ----------
    time : str or int
        Column of ``X`` with the cutoff of each sample: a name, or an integer
        position. It must be a position when ``X`` is a NumPy array. The column
        must hold dates or datetimes without missing values; timezone-aware
        values are compared in UTC.
    n_splits : int, default=5
        Number of splits. Must be at least 2.
    gap : str, datetime.timedelta, numpy.timedelta64 or None, default=None
        Extra separation between training and test cutoffs: every training
        cutoff ``c`` satisfies ``c + label_horizon + gap <= min(test cutoffs)``.
        Strings are an integer and a unit, such as ``"30D"`` or ``"12h"``
        (units ``W``, ``D``, ``h``, ``min``, ``s``, ``ms``, ``us``, ``ns``;
        parts can be combined, as in ``"1D12h"``). ``None`` means no gap.
    label_horizon : str, datetime.timedelta, numpy.timedelta64 or None, \
default=None
        How far after its cutoff the label of a sample looks. A training
        sample is kept only if ``cutoff + label_horizon + gap`` does not pass
        the first test cutoff, so training labels never overlap the test
        period. Same formats as ``gap``.
    test_size : int, float or None, default=None
        Size of each test block. An integer is a number of distinct cutoffs;
        a float in (0, 1) is the approximate fraction of samples, rounded to
        whole cutoffs. ``None`` uses ``n_distinct_cutoffs // (n_splits + 1)``
        distinct cutoffs.
    max_train_size : int or None, default=None
        Maximum number of distinct cutoffs in a training set: the most recent
        ones are kept, which turns the expanding window into a sliding one.
        Unlike :class:`~sklearn.model_selection.TimeSeriesSplit`, it counts
        cutoffs and not samples, so that a cutoff is never split.

    See Also
    --------
    sklearn.model_selection.TimeSeriesSplit : Splits by row position.

    Notes
    -----
    ``groups`` is ignored, with a warning when given, as in
    :class:`~sklearn.model_selection.TimeSeriesSplit`. The splits are
    deterministic and the indices of each set are sorted.

    Examples
    --------
    >>> import numpy as np
    >>> from sklink.model_selection import TemporalCutoffSplit
    >>> cutoffs = np.array(
    ...     ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
    ...     dtype="datetime64[D]",
    ... )
    >>> X = np.empty((8, 2), dtype=object)
    >>> X[:, 0] = [1, 2, 1, 2, 1, 2, 1, 2]
    >>> X[:, 1] = np.repeat(cutoffs, 2)
    >>> cv = TemporalCutoffSplit(time=1, n_splits=3)
    >>> for train, test in cv.split(X):
    ...     print(train, test)
    [0 1] [2 3]
    [0 1 2 3] [4 5]
    [0 1 2 3 4 5] [6 7]

    A label that looks 40 days ahead excludes the training cutoffs whose label
    period reaches the test period:

    >>> cv = TemporalCutoffSplit(time=1, n_splits=2, label_horizon="40D")
    >>> for train, test in cv.split(X):
    ...     print(train, test)
    [0 1] [4 5]
    [0 1 2 3] [6 7]
    """

    def __init__(
        self,
        time: str | int,
        *,
        n_splits: int = 5,
        gap: Duration | None = None,
        label_horizon: Duration | None = None,
        test_size: int | float | None = None,
        max_train_size: int | None = None,
    ) -> None:
        self.time = time
        self.n_splits = n_splits
        self.gap = gap
        self.label_horizon = label_horizon
        self.test_size = test_size
        self.max_train_size = max_train_size

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get the parameters of this splitter.

        Parameters
        ----------
        deep : bool, default=True
            Ignored; the splitter holds no nested estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {name: getattr(self, name) for name in _PARAMS}

    def set_params(self, **params: Any) -> TemporalCutoffSplit:
        """Set the parameters of this splitter.

        Parameters
        ----------
        **params : dict
            Parameter names mapped to their new values.

        Returns
        -------
        self : TemporalCutoffSplit
            This splitter.
        """
        for name, value in params.items():
            if name not in _PARAMS:
                raise ValueError(
                    f"Invalid parameter {name!r} for TemporalCutoffSplit. Valid "
                    f"parameters are {list(_PARAMS)}."
                )
            setattr(self, name, value)
        return self

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splits.

        Parameters
        ----------
        X : object
            Always ignored, exists for compatibility.
        y : object
            Always ignored, exists for compatibility.
        groups : object
            Always ignored, exists for compatibility.

        Returns
        -------
        n_splits : int
            The ``n_splits`` parameter.
        """
        return int(self.n_splits)

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Generate indices to split data into training and test sets.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_features)
            Population table with the cutoff column named by ``time``.
        y : array-like of shape (n_samples,), default=None
            Target; only its length is checked.
        groups : array-like of shape (n_samples,), default=None
            Always ignored, exists for compatibility.

        Yields
        ------
        train : ndarray
            The training set indices for that split, sorted.
        test : ndarray
            The testing set indices for that split, sorted.

        Raises
        ------
        ValueError
            If the time column is missing, not temporal or has missing values;
            if a parameter is invalid; or if the data do not allow
            ``n_splits`` non-empty splits.
        """
        if groups is not None:
            warnings.warn(
                f"The groups parameter is ignored by {type(self).__name__}",
                UserWarning,
                stacklevel=2,
            )
        n_splits = self._check_params()
        offset = _check_duration("label_horizon", self.label_horizon) + _check_duration(
            "gap", self.gap
        )
        cutoffs = _read_cutoffs(X, self.time)
        if y is not None:
            check_consistent_length(cutoffs, y)
        unique, inverse = np.unique(cutoffs, return_inverse=True)
        inverse = inverse.reshape(-1)
        counts = np.bincount(inverse, minlength=unique.size)

        folds = self._folds(unique, counts, offset, n_splits)
        if folds is None:
            fit = next(
                (
                    k
                    for k in range(n_splits - 1, 0, -1)
                    if self._folds(unique, counts, offset, k) is not None
                ),
                0,
            )
            raise ValueError(
                f"Cannot make n_splits={n_splits} non-empty splits: X has "
                f"{unique.size} distinct cutoffs and at most {fit} splits fit with "
                f"test_size={self.test_size!r}, gap={self.gap!r} and "
                f"label_horizon={self.label_horizon!r}."
            )
        for train_start, train_end, test_start, test_end in folds:
            train = np.flatnonzero((inverse >= train_start) & (inverse < train_end))
            test = np.flatnonzero((inverse >= test_start) & (inverse < test_end))
            yield train, test

    def _check_params(self) -> int:
        n_splits = self.n_splits
        if isinstance(n_splits, bool) or not isinstance(n_splits, int | np.integer):
            raise TypeError(
                f"n_splits must be an integer, got {type(n_splits).__name__}."
            )
        if n_splits < 2:
            raise ValueError(f"n_splits must be at least 2, got {n_splits}.")
        size = self.test_size
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int | float | np.number):
                raise TypeError(
                    "test_size must be an int, a float or None, got "
                    f"{type(size).__name__}."
                )
            if isinstance(size, int | np.integer) and size < 1:
                raise ValueError(f"test_size must be at least 1, got {size}.")
            if isinstance(size, float | np.floating) and not 0.0 < size < 1.0:
                raise ValueError(f"A float test_size must be in (0, 1), got {size}.")
        limit = self.max_train_size
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int | np.integer):
                raise TypeError(
                    "max_train_size must be an integer or None, got "
                    f"{type(limit).__name__}."
                )
            if limit < 1:
                raise ValueError(f"max_train_size must be at least 1, got {limit}.")
        return int(n_splits)

    def _test_bounds(self, counts: NDArray[np.intp], n_splits: int) -> list[int] | None:
        """Boundaries ``b_0 < ... < b_n`` of the test blocks in cutoff order."""
        m = counts.shape[0]
        size = self.test_size
        if size is None or isinstance(size, int | np.integer):
            width = m // (n_splits + 1) if size is None else int(size)
            first = m - n_splits * width
            if width < 1 or first < 1:
                return None
            return [first + i * width for i in range(n_splits + 1)]
        below = np.concatenate([[0], np.cumsum(counts)[:-1]])
        n_samples = float(counts.sum())
        bounds = [m]
        for i in range(1, n_splits + 1):
            candidates = np.arange(1, bounds[-1])
            if candidates.size == 0:
                return None
            target = n_samples - i * float(size) * n_samples
            bounds.append(
                int(candidates[np.argmin(np.abs(below[candidates] - target))])
            )
        return bounds[::-1]

    def _folds(
        self,
        unique: NDArray[np.datetime64],
        counts: NDArray[np.intp],
        offset: np.timedelta64,
        n_splits: int,
    ) -> list[tuple[int, int, int, int]] | None:
        """Each split as ranges of cutoff ranks, or ``None`` if one is empty."""
        bounds = self._test_bounds(counts, n_splits)
        if bounds is None:
            return None
        folds = []
        for test_start, test_end in itertools.pairwise(bounds):
            latest = unique[test_start] - offset
            train_end = min(
                test_start, int(np.searchsorted(unique, latest, side="right"))
            )
            if train_end == 0:
                return None
            train_start = 0
            if self.max_train_size is not None:
                train_start = max(0, train_end - int(self.max_train_size))
            folds.append((train_start, train_end, test_start, test_end))
        return folds
