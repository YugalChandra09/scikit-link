"""Validation of the population table ``X`` and of the ``database`` parameter.

:func:`check_relational_X` is the single place where ``X`` is interpreted: it
resolves the key and cutoff columns (names or positions), separates the sample
feature columns and records ``n_features_in_`` and ``feature_names_in_``.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from sklearn.utils.validation import validate_data

from sklink.database import Database, DetachedDatabase
from sklink.database._columns import RawColumn, _raw_from_array, normalize_key_values
from sklink.exceptions import (
    DetachedDatabaseError,
    SchemaError,
    SklinkWarning,
    _warn,
)
from sklink.model_selection import TemporalCutoffSplit
from sklink.utils._dates import objects_to_datetime, to_nanoseconds

__all__ = [
    "ValidatedX",
    "check_database",
    "check_relational_X",
    "check_temporal_setup",
]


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

    def take(self, rows: slice) -> "ValidatedX":
        """Return the rows ``rows`` of ``X``, validated like the whole."""
        n = len(range(*rows.indices(self.n_samples)))
        return replace(
            self,
            n_samples=n,
            keys=None if self.keys is None else [k[rows] for k in self.keys],
            key_missing=None if self.key_missing is None else self.key_missing[rows],
            cutoff=None if self.cutoff is None else self.cutoff[rows],
            features=[
                replace(f, values=f.values[rows], missing=f.missing[rows])
                for f in self.features
            ],
        )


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
    items = [spec] if isinstance(spec, str | int | np.integer) else list(spec)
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
                    "a DataFrame or give the column position as an integer. Some "
                    "scikit-learn steps pass X on as an array: a ColumnTransformer "
                    "or other transformer before this estimator keeps the names "
                    "with set_output(transform='pandas'), and a meta-estimator "
                    "such as BaggingClassifier needs the position."
                )
            if item not in lookup:
                raise ValueError(
                    f"{what} column {item!r} not found in X. Available columns: "
                    f"{lookup}.{_prefixed_hint(item, lookup, what)}"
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


def _prefixed_hint(name: str, columns: Sequence[str], what: str) -> str:
    """Hint for ``name`` renamed by a ColumnTransformer, such as ``remainder__id``."""
    renamed = [c for c in columns if c.endswith(f"__{name}")]
    if len(renamed) != 1:
        return ""
    return (
        f" Column {renamed[0]!r} looks like {name!r} renamed by a "
        "ColumnTransformer: build it with verbose_feature_names_out=False to keep "
        f"the original names, or pass {what}={renamed[0]!r}."
    )


def _cutoff_ns(raw: RawColumn, column: str) -> np.ndarray:
    values = raw.values
    if raw.hint == "object":
        values = objects_to_datetime(values, column)
    if values.dtype.kind != "M":
        raise ValueError(f"The time column {column} of X must hold dates or datetimes.")
    values = to_nanoseconds(values)
    missing = np.isnat(values) | raw.missing
    if missing.any():
        raise ValueError(
            f"The time column {column} of X has {int(np.count_nonzero(missing))} "
            "missing values."
        )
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
    database : Database or None, default=None
        ``None`` means flat mode: every column is a feature.
    entity : str or None, default=None
        The estimator's ``entity`` parameter.
    key : str, int, sequence or None, default=None
        The estimator's ``key`` parameter.
    time : str, int or None, default=None
        The estimator's ``time`` parameter.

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
            if isinstance(X, list | tuple) and raw.values.dtype.kind == "f":
                # A float in another position can promote the whole 2D input.
                # Recover the key column from the original Python scalars.
                raw = _raw_from_array(
                    f"key column {position}", [row[position] for row in X]
                )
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
            label = (
                repr(names[time_position])
                if names is not None
                else f"at position {time_position}"
            )
            cutoff = _cutoff_ns(columns[time_position], label)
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


def _relational_steps(estimator: Any) -> list[tuple[str, Any]]:
    """``(name, time)`` of every step of ``estimator`` that reads a database.

    Nested estimators (pipelines, column transformers, searches) are found
    through ``get_params(deep=True)``, as scikit-learn exposes them.
    """
    params = estimator.get_params(deep=True)
    steps = []
    for name, value in params.items():
        if not (name == "database" or name.endswith("__database")):
            continue
        if not isinstance(value, Database | DetachedDatabase):
            continue
        prefix = name[: -len("database")]
        steps.append(
            (prefix.removesuffix("__") or "the estimator", params.get(prefix + "time"))
        )
    return steps


def check_temporal_setup(estimator: Any, cv: Any = None) -> None:
    """Warn when a validation set-up does not match the time mode of a model.

    :class:`~sklink.model_selection.TemporalCutoffSplit` never checks the
    estimator it validates. Call this function before a cross-validation or a
    search to catch the combinations that make its scores meaningless:

    - a temporal split of a relational model in static mode (``time=None``),
      which reads the rows after each cutoff and so scores optimistically;
    - a temporal model and a split that read different cutoff columns.

    Parameters
    ----------
    estimator : estimator
        A relational estimator, or a pipeline or meta-estimator that holds
        some. Every nested estimator with a ``database`` is inspected.
    cv : cross-validation generator, default=None
        The splitter that will validate ``estimator``. ``None`` checks nothing.

    Warns
    -----
    SklinkWarning
        For each combination listed above.

    Examples
    --------
    >>> import warnings
    >>> from sklink.datasets import load_shop
    >>> from sklink.feature_extraction import RelationalFeaturizer
    >>> from sklink.model_selection import TemporalCutoffSplit
    >>> from sklink.utils.validation import check_temporal_setup
    >>> static = RelationalFeaturizer(load_shop().database, entity="customers")
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     check_temporal_setup(static, TemporalCutoffSplit(time="cutoff"))
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    TemporalCutoffSplit validates a static model: the estimator has time=None,
    so it reads the rows after each cutoff and the scores are optimistic. Set
    time='cutoff' on it.
    """
    if not isinstance(cv, TemporalCutoffSplit):
        return
    split_time = cv.time
    for name, time in _relational_steps(estimator):
        if time is None:
            _warn(
                f"TemporalCutoffSplit validates a static model: {name} has "
                "time=None, so it reads the rows after each cutoff and the scores "
                f"are optimistic. Set time={split_time!r} on it.",
                SklinkWarning,
            )
        elif (
            isinstance(time, str) == isinstance(split_time, str) and time != split_time
        ):
            _warn(
                f"{name} reads its cutoffs from column {time!r} of X but "
                f"TemporalCutoffSplit splits by column {split_time!r}.",
                SklinkWarning,
            )
