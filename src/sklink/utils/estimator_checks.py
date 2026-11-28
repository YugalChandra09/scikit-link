"""Checks that every relational estimator must pass.

These checks complement scikit-learn's
:func:`~sklearn.utils.estimator_checks.check_estimator` (which covers flat mode,
``database=None``) with the contracts that only exist
when an estimator reads a :class:`~sklink.Database`: one output row per input
row, no dependence on the batch or on the physical order of the tables, no
leakage from unreachable or future rows, persistence with
:func:`~sklink.detach` / :func:`~sklink.rebind`, thread safety and error
messages without data values.

How the checks build their data
-------------------------------
The estimator passed in must be configured for relational mode: ``database``
is a :class:`~sklink.Database` and ``entity`` names one of its tables. Every
check works on a clone and builds its own inputs from that configuration:

- ``X`` holds only the key columns (and the cutoff column when ``time`` is
  set), one row per row of the entity table, in key order. With column names
  (``key=None`` or names) ``X`` is a pandas DataFrame, or a Polars one if
  pandas is missing; with integer positions it is a NumPy array, and the
  positions of ``key`` and ``time`` must cover ``0 .. n_columns - 1``.
- Cutoffs, in temporal mode, alternate between the 50th and 80th percentiles
  of all the values of the declared time columns.
- ``y`` is a deterministic function of the entity row (its position modulo 2
  for classifiers, modulo 3 for regressors); transformers are fitted without
  ``y``.
- Modified databases (shuffled rows, extra unreachable entities, rows after
  every cutoff, no time columns) are new :class:`~sklink.Database` objects with
  the same declarations as ``estimator.database``.

The outputs compared are those of ``transform``, ``predict``,
``predict_proba`` and ``decision_function``, whichever the estimator has.

Each check is a function of the estimator with a stable name, so that
``expected_failed_checks`` can refer to it.
"""

import copy
import pickle
import unittest
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone, is_classifier, is_regressor

from sklink.database import Database, detach, rebind
from sklink.exceptions import DetachedDatabaseError, SchemaError, UnknownEntityError
from sklink.utils._testing import (
    add_future_rows,
    add_unreachable_entities,
    assert_features_equal,
    assert_no_table_copies,
    entity_keys,
    export_tables,
    fresh_key,
    rebuild,
    shuffle_tables,
    time_values,
    without_time_columns,
)

__all__ = [
    "check_batch_independence",
    "check_clone_shares_database",
    "check_flat_mode",
    "check_future_rows_ignored",
    "check_input_equivalence",
    "check_no_data_in_errors",
    "check_one_prediction_per_row",
    "check_pickle_detach_rebind",
    "check_refit_resets_state",
    "check_relational_estimator",
    "check_row_order_invariance",
    "check_static_database",
    "check_threadsafe_predict",
    "check_unknown_entity",
    "check_unreachable_rows_ignored",
    "parametrize_with_relational_checks",
    "relational_checks",
]

_OUTPUT_METHODS = ("transform", "predict", "predict_proba", "decision_function")
# Fitting on a DataFrame and predicting on an ndarray (or the reverse) is part of
# the contract (DATA-08); scikit-learn warns about it and the checks expect it.
_FEATURE_NAMES_WARNING = r"X (does not have valid|has) feature names"


# ---------------------------------------------------------------- data setup
@dataclass(frozen=True)
class _Layout:
    """Where the key and cutoff columns of ``X`` are, by name or position."""

    keys: tuple[Any, ...]
    time: Any
    positional: bool

    @property
    def n_columns(self) -> int:
        return len(self.keys) + (self.time is not None)

    def column_order(self) -> list[tuple[str, int]]:
        """``("key", i)`` or ``("time", 0)`` for each column of ``X`` in order."""
        items: list[tuple[Any, tuple[str, int]]] = [
            (k, ("key", i)) for i, k in enumerate(self.keys)
        ]
        if self.time is not None:
            items.append((self.time, ("time", 0)))
        if self.positional:
            items.sort(key=lambda item: int(item[0]) % self.n_columns)
        return [what for _, what in items]

    def names(self) -> list[str]:
        if self.positional:
            return [f"c{i}" for i in range(self.n_columns)]
        names = [str(k) for k in self.keys]
        if self.time is not None:
            names.append(str(self.time))
        return names


@dataclass(frozen=True, eq=False)
class _Samples:
    """A population: entity row of every sample, its key values and cutoff."""

    rows: np.ndarray
    keys: list[np.ndarray]
    cutoff: np.ndarray | None

    def take(self, index: Any) -> "_Samples":
        index = np.asarray(index)
        return _Samples(
            self.rows[index],
            [k[index] for k in self.keys],
            None if self.cutoff is None else self.cutoff[index],
        )

    def __len__(self) -> int:
        return len(self.rows)


def _database(estimator: Any) -> Database:
    database = getattr(estimator, "database", None)
    entity = getattr(estimator, "entity", None)
    if not isinstance(database, Database) or not isinstance(entity, str):
        raise ValueError(
            "Relational checks need an estimator configured with a sklink.Database "
            "as `database` and a table name as `entity`; got "
            f"{type(estimator).__name__} with database={type(database).__name__}."
        )
    return database


def _layout(estimator: Any, database: Database) -> _Layout:
    table = database.schema.table(estimator.entity)
    if table.primary_key is None:
        raise ValueError(f"Entity table {estimator.entity!r} has no primary key.")
    key = estimator.key
    if key is None:
        keys: tuple[Any, ...] = tuple(table.primary_key)
    elif isinstance(key, str | int | np.integer):
        keys = (key,)
    else:
        keys = tuple(key)
    time = getattr(estimator, "time", None)
    specs = [*keys, *([time] if time is not None else [])]
    if all(isinstance(s, int | np.integer) and not isinstance(s, bool) for s in specs):
        n = len(specs)
        if sorted(int(s) % n for s in specs) != list(range(n)):
            raise ValueError(
                "Relational checks build X with only the key and time columns; "
                f"integer positions {specs} must cover 0..{n - 1}."
            )
        return _Layout(keys, time, positional=True)
    if all(isinstance(s, str) for s in specs):
        return _Layout(keys, time, positional=False)
    raise ValueError("key and time must be all names or all integer positions.")


def _samples(estimator: Any, database: Database) -> _Samples:
    keys = entity_keys(database, estimator.entity)
    n = len(keys[0])
    rows = np.arange(n)
    cutoff = None
    if getattr(estimator, "time", None) is not None:
        times = time_values(database)
        if times.size == 0:
            raise ValueError(
                "The estimator has time=... but the database declares no time "
                "column with values."
            )
        ns = times.view(np.int64)
        low, high = np.quantile(ns, [0.5, 0.8]).astype(np.int64)
        cutoff = np.where(rows % 2 == 0, low, high).astype("datetime64[ns]")
    return _Samples(rows, keys, cutoff)


def _frame_library(kind: str) -> Any:
    if kind == "pandas":
        import pandas

        return pandas
    import polars

    return polars


def _available(kind: str) -> bool:
    try:
        _frame_library(kind)
    except ImportError:
        return False
    return True


def _columns(layout: _Layout, samples: _Samples) -> list[np.ndarray]:
    out = []
    for what, i in layout.column_order():
        if what == "key":
            out.append(samples.keys[i])
        else:
            assert samples.cutoff is not None
            out.append(samples.cutoff)
    return out


def _make_X(layout: _Layout, samples: _Samples, kind: str = "auto") -> Any:
    """Build ``X`` as ``"numpy"``, ``"pandas"`` or ``"polars"``."""
    columns = _columns(layout, samples)
    if kind == "auto":
        if layout.positional:
            kind = "numpy"
        else:
            kind = "pandas" if _available("pandas") else "polars"
            if not _available(kind):
                raise ImportError(
                    "The estimator names its key columns; relational checks need "
                    "pandas or Polars to build a DataFrame. Use integer positions "
                    "or install one of them."
                )
    if kind == "numpy":
        kinds = {c.dtype.kind for c in columns}
        if len(kinds) == 1 and kinds <= set("iuf"):
            return np.column_stack(columns)
        X = np.empty((len(samples), len(columns)), dtype=object)
        for j, column in enumerate(columns):
            X[:, j] = list(column)
        return X
    library = _frame_library(kind)
    data = {
        name: (column.tolist() if column.dtype.kind == "O" else column)
        for name, column in zip(layout.names(), columns, strict=True)
    }
    return library.DataFrame(data)


def _make_y(estimator: Any, samples: _Samples) -> np.ndarray | None:
    if is_classifier(estimator):
        return samples.rows % 2
    if is_regressor(estimator):
        return (samples.rows % 3).astype(np.float64)
    return None


def _fit(estimator: Any, X: Any, y: np.ndarray | None) -> Any:
    if y is None:
        return estimator.fit(X)
    return estimator.fit(X, y)


def _outputs(estimator: Any, X: Any) -> dict[str, np.ndarray]:
    out = {}
    for method in _OUTPUT_METHODS:
        if hasattr(estimator, method):
            out[method] = np.asarray(getattr(estimator, method)(X))
    if not out:
        raise ValueError(
            f"{type(estimator).__name__} has none of the methods {_OUTPUT_METHODS}."
        )
    return out


def _assert_outputs_equal(
    actual: Mapping[str, np.ndarray], expected: Mapping[str, np.ndarray], what: str
) -> None:
    if set(actual) != set(expected):
        raise AssertionError(f"{what}: different methods {sorted(actual)}.")
    for method in expected:
        assert_features_equal(
            actual[method], expected[method], err_msg=f"{what}: {method}"
        )


@contextmanager
def _allow_feature_name_warnings() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=_FEATURE_NAMES_WARNING, category=UserWarning
        )
        yield


@dataclass
class _Setup:
    estimator: Any
    database: Database
    layout: _Layout
    samples: _Samples

    def X(self, samples: _Samples | None = None, kind: str = "auto") -> Any:
        return _make_X(self.layout, self.samples if samples is None else samples, kind)

    def y(self, samples: _Samples | None = None) -> np.ndarray | None:
        return _make_y(self.estimator, self.samples if samples is None else samples)

    def fitted(self, **params: Any) -> Any:
        """Return a clone with ``params``, fitted on every entity."""
        estimator = clone(self.estimator).set_params(**params)
        return _fit(estimator, self.X(), self.y())


def _setup(estimator: Any) -> _Setup:
    database = _database(estimator)
    return _Setup(
        estimator, database, _layout(estimator, database), _samples(estimator, database)
    )


def _require_samples(setup: _Setup, n: int) -> None:
    if len(setup.samples) < n:
        raise ValueError(
            f"Relational checks need at least {n} rows in table "
            f"{setup.estimator.entity!r}."
        )


# ------------------------------------------------------------------- checks
def check_clone_shares_database(estimator: Any) -> None:
    """``clone``, ``copy`` and ``deepcopy`` keep the same ``Database`` (DB-14).

    Also checks that no table is copied while cloning, fitted or not.
    """
    setup = _setup(estimator)
    database = setup.database
    with assert_no_table_copies():
        copies = {
            "clone": clone(estimator),
            "copy": copy.copy(estimator),
            "deepcopy": copy.deepcopy(estimator),
            "get_params": clone(estimator).set_params(**estimator.get_params()),
        }
    fitted = setup.fitted()
    with assert_no_table_copies():
        copies["clone of a fitted estimator"] = clone(fitted)
        copies["deepcopy of a fitted estimator"] = copy.deepcopy(fitted)
    for what, other in copies.items():
        if other.database is not database:
            raise AssertionError(f"{what} does not share the Database by identity.")


def _check_duplicates(setup: _Setup, estimator: Any) -> None:
    _require_samples(setup, 3)
    n = len(setup.samples)
    base = setup.samples
    _fit(estimator, setup.X(), setup.y())
    expected = _outputs(estimator, setup.X())
    index = np.array([0, 1, 0, 2, 2, 1, 0, n - 1, n - 1])
    actual = _outputs(estimator, setup.X(base.take(index)))
    for method, values in actual.items():
        if values.shape[0] != len(index):
            raise AssertionError(
                f"{method} returned {values.shape[0]} rows for {len(index)} samples "
                "with duplicates; duplicated samples must give duplicated rows."
            )
    _assert_outputs_equal(
        actual,
        {m: v[index] for m, v in expected.items()},
        "duplicated samples, in the order of X",
    )


def check_one_prediction_per_row(estimator: Any) -> None:
    """One output row per row of ``X``, in order, duplicates kept (DATA-04)."""
    setup = _setup(estimator)
    _check_duplicates(setup, clone(estimator))


def _check_batch(setup: _Setup, estimator: Any) -> None:
    _require_samples(setup, 3)
    n = len(setup.samples)
    _fit(estimator, setup.X(), setup.y())
    expected = _outputs(estimator, setup.X())
    for i in sorted({0, n // 2, n - 1}):
        alone = _outputs(estimator, setup.X(setup.samples.take([i])))
        _assert_outputs_equal(
            alone, {m: v[[i]] for m, v in expected.items()}, f"sample {i} alone"
        )
    half = np.arange(0, n, 2)
    _assert_outputs_equal(
        _outputs(estimator, setup.X(setup.samples.take(half))),
        {m: v[half] for m, v in expected.items()},
        "half of the samples",
    )
    reverse = np.arange(n)[::-1]
    _assert_outputs_equal(
        _outputs(estimator, setup.X(setup.samples.take(reverse))),
        {m: v[reverse] for m, v in expected.items()},
        "samples in reverse order",
    )


def check_batch_independence(estimator: Any) -> None:
    """Check that an output is the same alone, in a subset or reordered (LEAK-03)."""
    setup = _setup(estimator)
    _check_batch(setup, clone(estimator))


def check_row_order_invariance(estimator: Any) -> None:
    """Shuffling the rows of every table changes nothing (DET-02)."""
    setup = _setup(estimator)
    expected = _outputs(setup.fitted(), setup.X())
    for seed in (0, 1):
        shuffled = shuffle_tables(setup.database, seed=seed)
        actual = _outputs(setup.fitted(database=shuffled), setup.X())
        _assert_outputs_equal(actual, expected, f"tables shuffled with seed {seed}")


def check_input_equivalence(estimator: Any) -> None:
    """pandas, Polars and positional ``ndarray`` inputs give the same (DATA-08).

    Every available input kind is fitted and evaluated on its own; then an
    estimator fitted on a DataFrame evaluates a NumPy array with the same
    columns, resolved by position.
    """
    setup = _setup(estimator)
    kinds = [k for k in ("pandas", "polars") if _available(k)]
    if setup.layout.positional:
        kinds.insert(0, "numpy")
    if not kinds:
        raise unittest.SkipTest("Neither pandas nor Polars is installed.")
    results = {}
    for kind in kinds:
        X = setup.X(kind=kind)
        fitted = _fit(clone(estimator), X, setup.y())
        results[kind] = _outputs(fitted, X)
        with _allow_feature_name_warnings():
            results[f"{kind} fit, numpy evaluate"] = _outputs(
                fitted, setup.X(kind="numpy")
            )
    reference = results[kinds[0]]
    for kind, actual in results.items():
        _assert_outputs_equal(actual, reference, f"X as {kind}")


def check_unreachable_rows_ignored(estimator: Any) -> None:
    """Rows unreachable from the training samples change nothing (LEAK-01).

    New entities, with child rows that carry unseen categories and numbers,
    are added to the database. They are not in ``X``, so the fitted model
    (catalog, vocabularies, thresholds) and its outputs must not change.
    """
    setup = _setup(estimator)
    extended, _ = add_unreachable_entities(setup.database, setup.estimator.entity)
    reference = setup.fitted()
    other = setup.fitted(database=extended)
    _assert_outputs_equal(
        _outputs(other, setup.X()),
        _outputs(reference, setup.X()),
        "database with extra unreachable entities",
    )
    if hasattr(reference, "get_feature_names_out"):
        np.testing.assert_array_equal(
            other.get_feature_names_out(), reference.get_feature_names_out()
        )


def check_future_rows_ignored(estimator: Any) -> None:
    """Rows after every cutoff change nothing in temporal mode (VIS-03).

    Only for estimators with ``time`` set; otherwise ``unittest.SkipTest``.
    """
    if getattr(estimator, "time", None) is None:
        raise unittest.SkipTest("The estimator is static (time=None).")
    setup = _setup(estimator)
    assert setup.samples.cutoff is not None
    after = np.max(setup.samples.cutoff) + np.timedelta64(1, "D")
    future = add_future_rows(setup.database, setup.estimator.entity, after=after)
    reference = setup.fitted()
    other = setup.fitted(database=future)
    _assert_outputs_equal(
        _outputs(other, setup.X()),
        _outputs(reference, setup.X()),
        "database with rows after every cutoff",
    )
    if hasattr(reference, "get_feature_names_out"):
        np.testing.assert_array_equal(
            other.get_feature_names_out(), reference.get_feature_names_out()
        )


def _static_params(estimator: Any, **params: Any) -> dict[str, Any]:
    """Parameters that switch an estimator to static mode.

    ``time`` becomes ``None`` and so does ``windows``, which only exists in
    temporal mode, when the estimator has it.
    """
    names = estimator.get_params(deep=False)
    out = dict(params)
    for name in ("time", "windows"):
        # A meta-estimator can expose the time of the estimator it wraps as a
        # property and set it through set_params.
        exposed = isinstance(getattr(type(estimator), name, None), property)
        if name in names or exposed:
            out[name] = None
    return out


def check_static_database(estimator: Any) -> None:
    """Without any date column the estimator works and warns nothing (TIME-02).

    The database is rebuilt without time and datetime columns and the
    estimator is set to static mode (``time=None``); fitting, evaluating and
    batch independence are checked there with every warning turned into an
    error. (Duplicated samples have their own check.)
    """
    setup = _setup(estimator)
    static = without_time_columns(setup.database)
    params = _static_params(estimator, database=static)
    layout = setup.layout
    if layout.time is not None:
        keys = layout.keys
        if layout.positional:
            n = layout.n_columns
            time_position = int(layout.time) % n
            keys = tuple(int(k) % n - (int(k) % n > time_position) for k in layout.keys)
            single = estimator.key is not None and isinstance(
                estimator.key, int | np.integer
            )
            params["key"] = keys[0] if single else list(keys)
        layout = _Layout(keys, None, layout.positional)
    static_estimator = clone(estimator).set_params(**params)
    static_setup = _Setup(
        static_estimator,
        static,
        layout,
        _Samples(setup.samples.rows, setup.samples.keys, None),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_batch(static_setup, clone(static_estimator))


def _unknown_samples(setup: _Setup) -> tuple[_Samples, Any]:
    """Return the samples plus one whose key is not in the entity table."""
    samples = setup.samples
    unknown_first = fresh_key(samples.keys[0], 1)
    keys = [
        np.concatenate(
            [k.astype(object), (unknown_first if i == 0 else k[:1]).astype(object)]
        )
        for i, k in enumerate(samples.keys)
    ]
    if all(k.dtype.kind in "iuf" for k in samples.keys):
        keys = [k.astype(np.int64) for k in keys]
    cutoff = (
        None
        if samples.cutoff is None
        else np.concatenate([samples.cutoff, samples.cutoff[:1]])
    )
    rows = np.concatenate([samples.rows, samples.rows[:1]])
    return _Samples(rows, keys, cutoff), unknown_first[0]


def check_unknown_entity(estimator: Any) -> None:
    """Keys missing from the entity table follow ``handle_unknown_entity`` (ENG-03).

    ``"error"`` raises :class:`~sklink.exceptions.UnknownEntityError` in
    ``fit`` and when evaluating, without the key value in the message;
    ``"empty"`` returns one row per sample and leaves the other samples
    unchanged.
    """
    setup = _setup(estimator)
    samples, unknown = _unknown_samples(setup)
    X_unknown = setup.X(samples)
    strict = setup.fitted(handle_unknown_entity="error")
    for method in _outputs(strict, setup.X()):
        try:
            getattr(strict, method)(X_unknown)
        except UnknownEntityError as err:
            if str(unknown) in str(err):
                raise AssertionError(
                    f"The UnknownEntityError of {method} shows the key value."
                ) from err
        else:
            raise AssertionError(
                f"{method} accepted an unknown key with handle_unknown_entity='error'."
            )
    try:
        _fit(clone(strict), X_unknown, setup.y(samples))
    except UnknownEntityError:
        pass
    else:
        raise AssertionError(
            "fit accepted an unknown key with handle_unknown_entity='error'."
        )
    lenient = setup.fitted(handle_unknown_entity="empty")
    n = len(setup.samples)
    actual = _outputs(lenient, X_unknown)
    for method, values in actual.items():
        if values.shape[0] != n + 1:
            raise AssertionError(
                f"{method} returned {values.shape[0]} rows for {n + 1} samples."
            )
    _assert_outputs_equal(
        {m: v[:n] for m, v in actual.items()},
        _outputs(lenient, setup.X()),
        "known samples next to an unknown one",
    )
    _fit(clone(lenient), X_unknown, setup.y(samples))


def check_flat_mode(estimator: Any) -> None:
    """With ``database=None`` the estimator is a plain tabular one (DATA-07).

    The full scikit-learn suite runs in the contract tests; this check makes
    sure the relational configuration can be switched off.
    """
    _database(estimator)
    flat = clone(estimator).set_params(**_static_params(estimator, database=None))
    flat.set_params(entity=None, key=None)
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(12, 3))
    y: np.ndarray | None = None
    if is_classifier(flat):
        y = np.arange(12) % 2
    elif is_regressor(flat):
        y = rng.uniform(size=12)
    _fit(flat, X, y)
    if flat.n_features_in_ != 3:
        raise AssertionError(f"n_features_in_ is {flat.n_features_in_}, expected 3.")
    if hasattr(flat, "feature_names_in_"):
        raise AssertionError("feature_names_in_ is set for an ndarray without names.")
    for method, values in _outputs(flat, X).items():
        if values.shape[0] != 12:
            raise AssertionError(f"{method} returned {values.shape[0]} rows for 12.")


def _public_state(estimator: Any) -> set[str]:
    return {k for k in vars(estimator) if k.endswith("_") and not k.startswith("_")}


def check_refit_resets_state(estimator: Any) -> None:
    """Check that a second ``fit`` discards what the first one learned (SK-03).

    The first ``fit`` uses a larger database with more entities and unseen
    categories; after the second ``fit`` the estimator must equal a fresh one.
    """
    setup = _setup(estimator)
    _require_samples(setup, 2)
    extended, new_keys = add_unreachable_entities(
        setup.database, setup.estimator.entity
    )
    bigger = _Samples(
        np.concatenate([setup.samples.rows, np.arange(len(new_keys[0]))]),
        [
            np.concatenate([k.astype(object), n.astype(object)])
            if k.dtype != n.dtype
            else np.concatenate([k, n])
            for k, n in zip(setup.samples.keys, new_keys, strict=True)
        ],
        None
        if setup.samples.cutoff is None
        else np.resize(setup.samples.cutoff, len(setup.samples) + len(new_keys[0])),
    )
    half = setup.samples.take(np.arange(len(setup.samples) // 2 + 1))
    refitted = clone(estimator).set_params(database=extended)
    _fit(refitted, setup.X(bigger), setup.y(bigger))
    refitted.set_params(database=setup.database)
    _fit(refitted, setup.X(half), setup.y(half))
    fresh = _fit(clone(estimator), setup.X(half), setup.y(half))
    if _public_state(refitted) != _public_state(fresh):
        raise AssertionError(
            "Attributes left over from the first fit: "
            f"{sorted(_public_state(refitted) - _public_state(fresh))}."
        )
    _assert_outputs_equal(
        _outputs(refitted, setup.X()), _outputs(fresh, setup.X()), "after refit"
    )


def check_pickle_detach_rebind(estimator: Any) -> None:
    """Pickle, ``detach`` and ``rebind`` keep outputs identical (DB-18 to DB-20)."""
    setup = _setup(estimator)
    fitted = setup.fitted()
    X = setup.X()
    expected = _outputs(fitted, X)
    _assert_outputs_equal(
        _outputs(pickle.loads(pickle.dumps(fitted)), X), expected, "after pickle"
    )
    original = fitted.database
    detached = detach(fitted)
    if fitted.database is not original:
        raise AssertionError("detach modified the original estimator.")
    if isinstance(detached.database, Database):
        raise AssertionError("detach left a Database in the estimator.")
    for method in expected:
        try:
            getattr(detached, method)(X)
        except DetachedDatabaseError:
            pass
        else:
            raise AssertionError(f"{method} works on a detached estimator.")
    loaded = pickle.loads(pickle.dumps(detached))
    fresh = rebuild(setup.database, export_tables(setup.database))
    rebound = rebind(loaded, fresh)
    if rebound.database is not fresh:
        raise AssertionError("rebind did not bind the new database.")
    _assert_outputs_equal(
        _outputs(rebound, X), expected, "after detach, pickle and rebind"
    )


def check_threadsafe_predict(estimator: Any) -> None:
    """Check that a fitted estimator evaluates concurrently from 8 threads (PAR-02)."""
    setup = _setup(estimator)
    fitted = setup.fitted()
    n = len(setup.samples)
    subsets = [np.arange(n), np.arange(0, n, 2), np.arange(n)[::-1]]
    inputs = [setup.X(setup.samples.take(s)) for s in subsets]
    expected = [_outputs(fitted, X) for X in inputs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            (i % len(inputs), pool.submit(_outputs, fitted, inputs[i % len(inputs)]))
            for i in range(24)
        ]
        results = [(i, f.result()) for i, f in futures]
    for i, actual in results:
        _assert_outputs_equal(actual, expected[i], "concurrent evaluation")


def _secret_database(database: Database) -> tuple[Database, list[str]]:
    """Copy the database with every category label replaced by a secret."""
    tables = export_tables(database)
    secrets: list[str] = []
    for name, columns in tables.items():
        table = database.schema.table(name)
        for column in table.columns:
            if column.semantic_type != "categorical":
                continue
            values = columns[column.name]
            labels: dict[Any, str] = {}
            out = np.empty(len(values), dtype=object)
            for i, value in enumerate(values.tolist()):
                if value is None:
                    out[i] = None
                    continue
                if value not in labels:
                    labels[value] = f"sklinksecret{len(secrets)}x"
                    secrets.append(labels[value])
                out[i] = labels[value]
            columns[column.name] = out
    types = {
        t: {c: s for c, s in cols.items() if s != "categorical"}
        for t, cols in database._options["column_types"].items()
    }
    return rebuild(database, tables, column_types=types), secrets


def _entity_only(database: Database, entity: str) -> Database:
    """Return the entity table alone, with the declarations that concern it."""
    options = database._options
    relationships = [
        r
        for r in database.schema.relationships
        if r.child_table == entity and r.parent_table == entity
    ]
    return Database(
        {entity: database._export_table(entity)},
        primary_keys={entity: options["primary_keys"][entity]},
        relationships=relationships,
        time_columns={t: c for t, c in options["time_columns"].items() if t == entity},
        column_types={t: c for t, c in options["column_types"].items() if t == entity},
        exclude={t: c for t, c in options["exclude"].items() if t == entity},
    )


def check_no_data_in_errors(estimator: Any) -> None:
    """Error messages name tables and columns, never data values (API-07).

    Errors are provoked on a database whose category labels are recognizable
    secrets: an unknown key, a missing key, a detached model and a rebind to a
    database that lacks the tables the model reads.
    """
    setup = _setup(estimator)
    secret_db, secrets = _secret_database(setup.database)
    secret_setup = _Setup(
        clone(estimator).set_params(database=secret_db, handle_unknown_entity="error"),
        secret_db,
        setup.layout,
        setup.samples,
    )
    fitted = secret_setup.fitted()
    method = next(iter(_outputs(fitted, secret_setup.X())))
    errors: list[tuple[str, BaseException]] = []

    def provoke(
        what: str, action: Callable[[], Any], expected: type[BaseException]
    ) -> None:
        try:
            action()
        except expected as err:
            errors.append((what, err))
        else:
            raise AssertionError(f"{what} did not raise {expected.__name__}.")

    samples, unknown = _unknown_samples(secret_setup)
    provoke(
        "unknown key",
        lambda: getattr(fitted, method)(secret_setup.X(samples)),
        UnknownEntityError,
    )
    missing_key = _Samples(
        samples.rows,
        [
            np.concatenate([k[:-1].astype(object), np.array([None], dtype=object)])
            for k in samples.keys
        ],
        samples.cutoff,
    )
    provoke(
        "missing key",
        lambda: getattr(fitted, method)(secret_setup.X(missing_key)),
        ValueError,
    )
    provoke(
        "detached model",
        lambda: getattr(detach(fitted), method)(secret_setup.X()),
        DetachedDatabaseError,
    )
    smaller = _entity_only(secret_db, setup.estimator.entity)
    try:
        rebind(fitted, smaller)
    except SchemaError as rebind_error:
        errors.append(("rebind to a smaller database", rebind_error))
    leaked = [str(unknown), *secrets]
    for what, error in errors:
        message = str(error)
        shown = [value for value in leaked if value in message]
        if shown:
            raise AssertionError(
                f"The error for {what} ({type(error).__name__}) shows data values: "
                f"{message!r}."
            )


_CHECKS: tuple[Callable[[Any], None], ...] = (
    check_clone_shares_database,
    check_one_prediction_per_row,
    check_batch_independence,
    check_row_order_invariance,
    check_input_equivalence,
    check_unreachable_rows_ignored,
    check_future_rows_ignored,
    check_static_database,
    check_unknown_entity,
    check_flat_mode,
    check_refit_resets_state,
    check_pickle_detach_rebind,
    check_threadsafe_predict,
    check_no_data_in_errors,
)


def relational_checks(estimator: Any = None) -> list[Callable[[Any], None]]:
    """List the relational checks, in a stable order.

    Parameters
    ----------
    estimator : estimator, default=None
        If given, only the checks that apply to it: ``check_future_rows_ignored``
        is left out when ``estimator.time`` is ``None``.

    Returns
    -------
    checks : list of callable
        Each takes the configured estimator and raises ``AssertionError`` when
        the contract is broken. Its ``__name__`` is stable.
    """
    checks = list(_CHECKS)
    if estimator is not None and getattr(estimator, "time", None) is None:
        checks.remove(check_future_rows_ignored)
    return checks


def _check_names(expected_failed_checks: Mapping[str, str] | None) -> dict[str, str]:
    expected = dict(expected_failed_checks or {})
    known = {check.__name__ for check in _CHECKS}
    unknown = sorted(set(expected) - known)
    if unknown:
        raise ValueError(
            f"expected_failed_checks names unknown checks {unknown}; known checks: "
            f"{sorted(known)}."
        )
    return expected


def check_relational_estimator(
    estimator: Any, *, expected_failed_checks: Mapping[str, str] | None = None
) -> None:
    """Run every relational check on a configured estimator.

    Parameters
    ----------
    estimator : estimator
        Configured for relational mode: ``database`` is a
        :class:`~sklink.Database` and ``entity`` one of its tables. See the
        module documentation for how ``X`` and ``y`` are built.
    expected_failed_checks : dict of str to str, default=None
        Checks that are known not to apply, by name, with the reason. They are
        not run.

    Raises
    ------
    AssertionError
        From the first check that fails; the note names the check.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.feature_extraction import RelationalFeaturizer
    >>> from sklink.utils.estimator_checks import check_relational_estimator
    >>> database = load_shop().database
    >>> check_relational_estimator(
    ...     RelationalFeaturizer(database, entity="customers", key=0)
    ... )
    """
    expected = _check_names(expected_failed_checks)
    for check in relational_checks(estimator):
        name = check.__name__
        if name in expected:
            continue
        try:
            check(estimator)
        except unittest.SkipTest:
            continue
        except Exception as err:
            err.add_note(
                f"Relational check {name} failed for {_estimator_id(estimator)}."
            )
            raise


def _estimator_id(estimator: Any) -> str:
    """Deterministic id: class and non-default parameters, no database content."""
    cls = type(estimator)
    try:
        defaults = cls().get_params(deep=False)
    except TypeError:  # required parameters: show every parameter
        defaults = {}
    parts = []
    for name, value in sorted(estimator.get_params(deep=False).items()):
        if name == "database" or (name in defaults and _same(defaults[name], value)):
            continue
        # A wrapped estimator is named the same way, so that its database's
        # random fingerprint stays out of the id.
        wrapped = hasattr(value, "get_params") and not isinstance(value, type)
        parts.append(f"{name}={_estimator_id(value) if wrapped else repr(value)}")
    return f"{cls.__name__}({', '.join(parts)})"


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b) and type(a) is type(b)
    except Exception:
        return False


def parametrize_with_relational_checks(
    estimators: Iterable[Any],
    *,
    expected_failed_checks: Callable[[Any], Mapping[str, str]] | None = None,
) -> Any:
    """Pytest decorator that parametrizes a test over estimators and checks.

    The decorated test receives ``estimator`` and ``check`` and calls
    ``check(estimator)``. Ids are deterministic (class, non-default parameters
    and check name), so the suite can run with pytest-xdist.

    Parameters
    ----------
    estimators : iterable of estimators
        Configured relational estimators.
    expected_failed_checks : callable, default=None
        Called with each estimator, returns ``{check_name: reason}``; those
        checks are marked ``xfail(strict=True)``.

    Returns
    -------
    decorator : pytest.mark.parametrize

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.feature_extraction import RelationalFeaturizer
    >>> from sklink.utils.estimator_checks import parametrize_with_relational_checks
    >>> database = load_shop().database
    >>> @parametrize_with_relational_checks(
    ...     [RelationalFeaturizer(database, entity="customers", key=0)]
    ... )
    ... def test_relational(estimator, check):
    ...     check(estimator)
    """
    import pytest

    params = []
    for estimator in estimators:
        expected = _check_names(
            expected_failed_checks(estimator) if expected_failed_checks else None
        )
        prefix = _estimator_id(estimator)
        for check in relational_checks(estimator):
            name = check.__name__
            marks: Sequence[Any] = ()
            if name in expected:
                marks = (pytest.mark.xfail(reason=expected[name], strict=True),)
            params.append(
                pytest.param(estimator, check, id=f"{prefix}-{name}", marks=marks)
            )
    return pytest.mark.parametrize(("estimator", "check"), params)
