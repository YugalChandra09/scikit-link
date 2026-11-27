"""Validation of the population table ``X`` and of the ``database`` parameter.

:func:`check_relational_X` is the single place where ``X`` is interpreted: it
resolves the key and cutoff columns (names or positions), separates the sample
feature columns and records ``n_features_in_`` and ``feature_names_in_``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.utils.validation import validate_data

from sklink.database import Database, DetachedDatabase
from sklink.database._columns import RawColumn, _raw_from_array, normalize_key_values
from sklink.exceptions import DetachedDatabaseError, SchemaError

__all__ = ["ValidatedX", "check_database", "check_relational_X"]


@dataclass(frozen=True, eq=False)
class ValidatedX:
    """``X`` split into entity keys, cutoffs and sample feature columns.

    Attributes
    ----------
    n_samples : int
        Number of rows.
    keys : list of ndarray or None
        Key columns in the order of the entity's primary key (relational mode).
    key_missing : ndarray of bool or None
        Rows whose key has a missing component.
    cutoff : ndarray of int64 or None
        Cutoff of every row in nanoseconds since the epoch (temporal mode).
    feature_names : list of str
        Names of the sample feature columns.
    feature_positions : list of int
        Positions of the sample feature columns in ``X``.
    features : list of RawColumn
        Sample feature columns.
    """

    n_samples: int
    keys: list[np.ndarray] | None
    key_missing: np.ndarray | None
    cutoff: np.ndarray | None
    feature_names: list[str]
    feature_positions: list[int]
    features: list[RawColumn]


def check_database(database: Any, *, entity: str | None = None) -> Database:
    """Check that ``database`` is a usable :class:`~sklink.Database`.

    Parameters
    ----------
    database : object
        Value of an estimator's ``database`` parameter.
    entity : str, default=None
        Table that must exist in the database.

    Returns
    -------
    database : Database

    Raises
    ------
    DetachedDatabaseError
        If the estimator was detached with :func:`sklink.detach`.
    TypeError
        If ``database`` is not a ``Database``.
    SchemaError
        If ``entity`` is not a table of the database.
    """
    if isinstance(database, DetachedDatabase):
        raise DetachedDatabaseError(
            "This model was detached from its database. Call "
            "sklink.rebind(model, database) before using it."
        )
    if not isinstance(database, Database):
        raise TypeError(
            "database must be a sklink.Database or None, got "
            f"{type(database).__name__}."
        )
    if entity is not None:
        if not isinstance(entity, str):
            raise TypeError(
                f"entity must be a table name, got {type(entity).__name__}."
            )
        database.schema.table(entity)
    return database


def _is_frame(X: Any) -> bool:
    module = type(X).__module__.split(".")[0]
    return module in {"pandas", "polars", "pyarrow", "modin", "cudf", "dask"}


def _read_columns(X: Any) -> tuple[list[str] | None, list[RawColumn], int]:
    if hasattr(X, "toarray") or type(X).__module__.startswith("scipy.sparse"):
        raise TypeError(
            "Sparse data is not supported: X is a population table with one row per "
            "sample. Pass a dense array or a DataFrame."
        )
    if _is_frame(X):
        import narwhals as nw

        from sklink.database._columns import _read_frame

        frame = nw.from_native(X, eager_only=True)
        names = [str(c) for c in frame.columns]
        columns = _read_frame(X, "X")
        return names, list(columns.values()), int(frame.shape[0])
    array = np.asarray(X)
    if array.ndim == 0:
        raise ValueError(
            "Expected 2D array, got scalar array instead. Reshape your data, or "
            "pass a DataFrame or a 2D array."
        )
    if array.ndim == 1:
        raise ValueError(
            "Expected 2D array, got 1D array instead. Reshape your data either using "
            "array.reshape(-1, 1) if your data has a single feature or "
            "array.reshape(1, -1) if it contains a single sample."
        )
    if array.ndim > 2:
        raise ValueError(f"Found array with dim {array.ndim}. Expected <= 2.")
    if array.dtype.kind == "c":
        raise ValueError("Complex data not supported.")
    return (
        None,
        [_raw_from_array(f"x{i}", array[:, i]) for i in range(array.shape[1])],
        array.shape[0],
    )


def _resolve(
    spec: str | int | Sequence[str | int],
    names: list[str] | None,
    fitted_names: Sequence[str] | None,
    n_columns: int,
    what: str,
) -> list[int]:
    items = [spec] if isinstance(spec, str | int) else list(spec)
    lookup = (
        names
        if names is not None
        else (list(fitted_names) if fitted_names is not None else None)
    )
    positions: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, str | int | np.integer):
            raise TypeError(
                f"{what} must be column names or integer positions, got {item!r}."
            )
        if isinstance(item, str):
            if lookup is None:
                raise ValueError(
                    f"{what}={item!r} is a column name but X has no column names. Pass "
                    "a DataFrame or give the column position as an integer."
                )
            if item not in lookup:
                raise ValueError(
                    f"{what} column {item!r} not found in X. Available columns: "
                    f"{lookup}."
                )
            positions.append(lookup.index(item))
        else:
            position = int(item)
            if not -n_columns <= position < n_columns:
                raise ValueError(
                    f"{what} position {position} is out of range for X with "
                    f"{n_columns} columns."
                )
            positions.append(position % n_columns)
    return positions


def _cutoff_ns(raw: RawColumn) -> np.ndarray:
    values = raw.values
    if raw.hint == "object":
        try:
            values = np.asarray(values, dtype="datetime64[ns]")
        except (TypeError, ValueError):
            raise ValueError(
                "The time column of X must hold dates or datetimes."
            ) from None
    if values.dtype.kind != "M":
        raise ValueError("The time column of X must hold dates or datetimes.")
    values = values.astype("datetime64[ns]")
    if np.any(np.isnat(values)) or np.any(raw.missing):
        n = int(np.count_nonzero(np.isnat(values) | raw.missing))
        raise ValueError(f"The time column of X has {n} missing values.")
    return values.view(np.int64)


def check_relational_X(
    estimator: Any,
    X: Any,
    *,
    reset: bool,
    database: Database | None = None,
    entity: str | None = None,
    key: Any = None,
    time: Any = None,
) -> ValidatedX:
    """Validate the population table ``X`` of a relational estimator.

    Parameters
    ----------
    estimator : estimator
        The estimator; ``n_features_in_`` and ``feature_names_in_`` are recorded
        on it when ``reset`` is true and checked otherwise.
    X : DataFrame or array-like of shape (n_samples, n_columns)
        Population table.
    reset : bool
        True in ``fit``, false in ``transform`` and ``predict``.
    database : Database or None
        ``None`` means flat mode: every column is a feature.
    entity, key, time
        The estimator's parameters of the same names.

    Returns
    -------
    validated : ValidatedX
    """
    names, columns, n_samples = _read_columns(X)
    validate_data(estimator, X, skip_check_array=True, reset=reset)
    if n_samples < 1:
        raise ValueError(
            f"Found array with 0 sample(s) (shape=({n_samples}, {len(columns)})) "
            "while a minimum of 1 is required."
        )
    n_columns = len(columns)
    if n_columns < 1:
        raise ValueError(
            f"Found array with 0 feature(s) (shape=({n_samples}, 0)) while a "
            "minimum of 1 is required."
        )
    fitted_names = getattr(estimator, "feature_names_in_", None)
    key_positions: list[int] = []
    time_position: int | None = None
    keys: list[np.ndarray] | None = None
    key_missing: np.ndarray | None = None
    cutoff: np.ndarray | None = None
    if database is None:
        if entity is not None or key is not None or time is not None:
            raise ValueError(
                "entity, key and time need a database; with database=None the "
                "estimator works on X as a single table."
            )
    else:
        assert entity is not None
        table = database.schema.table(entity)
        if table.primary_key is None:
            raise SchemaError(f"Entity table {entity!r} has no primary key.")
        spec = list(table.primary_key) if key is None else key
        key_positions = _resolve(spec, names, fitted_names, n_columns, "key")
        if len(key_positions) != len(table.primary_key):
            raise ValueError(
                f"key names {len(key_positions)} columns but the primary key of "
                f"{entity!r} has {len(table.primary_key)}."
            )
        keys = []
        key_missing = np.zeros(n_samples, dtype=bool)
        for position in key_positions:
            raw = columns[position]
            key_missing |= raw.missing
            keys.append(normalize_key_values(f"key column {position}", raw))
        if key_missing.any():
            raise ValueError(
                f"The key columns of X have {int(key_missing.sum())} rows with "
                "missing values."
            )
        if time is not None:
            time_position = _resolve(time, names, fitted_names, n_columns, "time")[0]
            if time_position in key_positions:
                raise ValueError("time and key cannot be the same column.")
            cutoff = _cutoff_ns(columns[time_position])
    used = set(key_positions) | (
        {time_position} if time_position is not None else set()
    )
    positions = [i for i in range(n_columns) if i not in used]
    if names is not None:
        feature_names = [names[i] for i in positions]
    elif fitted_names is not None and len(fitted_names) == n_columns:
        feature_names = [str(fitted_names[i]) for i in positions]
    else:
        feature_names = [f"x{i}" for i in positions]
    features = [columns[i] for i in positions]
    for name, raw in zip(feature_names, features, strict=True):
        is_float = raw.hint == "numeric" and raw.values.dtype.kind == "f"
        if is_float and np.isinf(raw.values).any():
            raise ValueError(
                "Input X contains infinity or a value too large for "
                f"dtype('float64') in column {name!r}."
            )
    return ValidatedX(
        n_samples, keys, key_missing, cutoff, feature_names, positions, features
    )
