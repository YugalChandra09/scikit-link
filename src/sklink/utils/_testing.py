"""Small databases and assertions shared by the test suite and the relational checks.

Private: the content may change without notice. Everything here builds data with
NumPy only, so it works without pandas, Polars or PyArrow.

Database builders
    :func:`make_shop_tables` and :func:`make_shop_db` (static by default),
    :func:`make_temporal_db`.
Mutations, all through a new :class:`~sklink.Database` with the same declarations
    :func:`shuffle_tables`, :func:`add_unreachable_entities`,
    :func:`add_future_rows`, :func:`without_time_columns`.
Assertions
    :func:`assert_no_table_copies`, :func:`assert_features_equal`.
"""

import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sklink.database import Database

__all__ = [
    "SHOP_ENTITY",
    "TableData",
    "add_future_rows",
    "add_unreachable_entities",
    "assert_features_equal",
    "assert_no_table_copies",
    "entity_keys",
    "export_tables",
    "fresh_key",
    "make_shop_db",
    "make_shop_tables",
    "make_temporal_db",
    "public_estimators",
    "rebuild",
    "shuffle_tables",
    "time_values",
    "without_time_columns",
]

TableData = dict[str, np.ndarray]
SHOP_ENTITY = "customers"
UNSEEN_LABEL = "__sklink_unseen__"
_NUMERIC_SHIFT = 1.0e6


def _dates(values: Sequence[str | None]) -> np.ndarray:
    return np.array(["NaT" if v is None else v for v in values], dtype="datetime64[ns]")


def make_shop_tables(*, with_time: bool = False) -> dict[str, TableData]:
    """Tables of a small shop: customers, orders, order_items and products.

    The data holds the edge cases the engine must handle: customers without
    orders (7 and 8), an order without items, a customer whose amounts are all
    missing (4), a mode tie (customer 3 has one ``web`` and one ``store``
    order), a single order (customer 2, so ``std`` is missing), an all-missing
    column (``orders.discount``), nullable booleans and missing categories.

    Parameters
    ----------
    with_time : bool, default=False
        Add ``signup_at`` to customers, ``ordered_at`` to orders and
        ``added_at`` to order_items. Customer 8 signs up in 2021, after the
        cutoffs used by the tests; one order has no date.
    """
    customers: TableData = {
        "customer_id": np.arange(1, 9),
        "segment": np.array(
            ["retail", "retail", "pro", None, "pro", "retail", "vip", "pro"],
            dtype=object,
        ),
        "age": np.array([34.0, 51.0, np.nan, 29.0, 42.0, 38.0, 60.0, 25.0]),
        "vip": np.array([True, False, False, True, False, False, True, False]),
    }
    orders: TableData = {
        "order_id": np.arange(101, 113),
        "customer_id": np.array([1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6]),
        "channel": np.array(
            [
                "web",
                "store",
                "web",
                "phone",
                "web",
                "store",
                None,
                "web",
                "web",
                "phone",
                "store",
                "store",
            ],
            dtype=object,
        ),
        "amount": np.array(
            [10.0, 20.0, np.nan, 5.0, 7.5, 7.5, np.nan, 3.0, 4.0, 100.0, 1.0, 2.0]
        ),
        "express": np.array(
            [
                True,
                False,
                True,
                False,
                None,
                False,
                True,
                True,
                False,
                True,
                False,
                True,
            ],
            dtype=object,
        ),
        "discount": np.full(12, np.nan),
    }
    order_items: TableData = {
        "item_id": np.arange(1, 14),
        "order_id": np.array(
            [101, 101, 102, 103, 104, 105, 105, 106, 108, 109, 110, 110, 111]
        ),
        "product_id": np.array([1, 2, 3, 1, 4, 2, 5, 5, 1, 3, 3, 4, 2]),
        "quantity": np.array([1, 3, 1, 2, 1, 1, 4, 1, 1, 2, 1, 5, 1]),
    }
    products: TableData = {
        "product_id": np.arange(1, 6),
        "category": np.array(["toys", "books", "toys", "food", "books"], dtype=object),
        "price": np.array([9.99, 15.0, 4.5, 2.25, np.nan]),
    }
    if with_time:
        customers["signup_at"] = _dates(
            [
                "2019-01-05",
                "2019-02-10",
                "2019-03-15",
                "2019-04-20",
                "2019-05-25",
                "2019-06-30",
                "2019-08-04",
                "2021-01-01",
            ]
        )
        ordered = [
            "2020-01-10",
            "2020-03-05",
            "2020-08-20",
            "2020-02-14",
            "2020-04-01",
            "2020-09-09",
            "2020-05-05",
            "2020-01-20",
            "2020-06-15",
            None,
            "2020-07-07",
            "2020-10-10",
        ]
        orders["ordered_at"] = _dates(ordered)
        by_order = dict(zip(orders["order_id"].tolist(), ordered, strict=True))
        order_items["added_at"] = _dates(
            [by_order[o] for o in order_items["order_id"].tolist()]
        )
    return {
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "products": products,
    }


SHOP_OPTIONS: dict[str, Any] = {
    "primary_keys": {
        "customers": "customer_id",
        "orders": "order_id",
        "order_items": "item_id",
        "products": "product_id",
    },
    "relationships": [
        ("orders.customer_id", "customers.customer_id"),
        ("order_items.order_id", "orders.order_id"),
        ("order_items.product_id", "products.product_id"),
    ],
}
SHOP_TIME_COLUMNS = {
    "customers": "signup_at",
    "orders": "ordered_at",
    "order_items": "added_at",
}


def make_shop_db(*, with_time: bool = False) -> Database:
    """Build the shop of :func:`make_shop_tables` as a :class:`~sklink.Database`.

    Static by default: no column is declared as a time column. With
    ``with_time=True`` every table reached through a one-to-many relationship
    declares its time column, so temporal estimators emit no warning.
    """
    options = dict(SHOP_OPTIONS)
    if with_time:
        options["time_columns"] = dict(SHOP_TIME_COLUMNS)
    return Database(make_shop_tables(with_time=with_time), **options)


def make_temporal_db() -> Database:
    """Shop database with declared time columns (see :func:`make_shop_tables`)."""
    return make_shop_db(with_time=True)


# ---------------------------------------------------------------- inspection
def export_tables(database: Database) -> dict[str, TableData]:
    """Every table as a mapping of column name to array, in storage order."""
    return {name: database._export_table(name) for name in database.table_names}


def rebuild(
    database: Database, tables: Mapping[str, TableData], **options: Any
) -> Database:
    """Build a database with the declarations of ``database`` and other data."""
    merged = {**database._options, **options}
    return Database(dict(tables), **merged)


def entity_keys(database: Database, entity: str) -> list[np.ndarray]:
    """Primary key columns of ``entity``, one array per component."""
    table = database.schema.table(entity)
    if table.primary_key is None:
        raise ValueError(f"Entity table {entity!r} has no primary key.")
    data = database._export_table(entity)
    return [data[c] for c in table.primary_key]


def time_values(database: Database) -> np.ndarray:
    """Sorted non-missing values of every declared time column (``datetime64``)."""
    parts = []
    for name in database.table_names:
        column = database.schema.table(name).time_column
        if column is None:
            continue
        values = database._export_table(name)[column].astype("datetime64[ns]")
        parts.append(values[~np.isnat(values)])
    if not parts:
        return np.empty(0, dtype="datetime64[ns]")
    return np.sort(np.concatenate(parts))


def fresh_key(values: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    """``n`` key values that do not occur in ``values`` (same family)."""
    present = values[np.array([v is not None for v in values.tolist()], dtype=bool)]
    if present.dtype.kind in "iuf" or (
        present.dtype.kind == "O"
        and all(isinstance(v, int | float | np.number) for v in present.tolist())
    ):
        start = int(np.max(present.astype(np.float64))) if present.size else 0
        return np.arange(start + 1_000_001 + offset, start + 1_000_001 + offset + n)
    return np.array([f"__sklink_new_{offset + i}__" for i in range(n)], dtype=object)


# ----------------------------------------------------------------- mutations
def _concat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.dtype == b.dtype:
        return np.concatenate([a, b])
    if a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
        return np.concatenate([a.astype(np.float64), b.astype(np.float64)])
    if a.dtype.kind in "US" and b.dtype.kind in "US":
        return np.concatenate([a.astype(object), b.astype(object)])
    return np.concatenate([a.astype(object), b.astype(object)])


def _nulls(n: int) -> np.ndarray:
    return np.full(n, None, dtype=object)


def _unseen(database: Database, table: str, column: str, values: np.ndarray) -> Any:
    """Replace a feature column by values never seen in the original data."""
    semantic = database.schema.table(table).column(column).semantic_type
    if semantic == "categorical":
        categories = database._column(table, column).categories
        if categories is not None and categories.dtype.kind in "biuf":
            top = int(np.max(categories)) if categories.size else 0
            return np.full(len(values), top + 1000)
        return np.full(len(values), UNSEEN_LABEL, dtype=object)
    if semantic == "numeric":
        values = np.asarray(values)
        if values.dtype.kind in "iu":
            return values + int(_NUMERIC_SHIFT)
        return np.asarray(values, dtype=np.float64) + _NUMERIC_SHIFT
    return values


def _foreign_columns(database: Database, table: str) -> set[str]:
    return {c for rel in database.schema.parents_of(table) for c in rel.child_columns}


@dataclass
class _Copies:
    """Rows appended to one table: their source rows and their new values."""

    table: str
    source: np.ndarray
    columns: TableData = field(default_factory=dict)


def _copy_rows(
    database: Database,
    tables: dict[str, TableData],
    table: str,
    source: np.ndarray,
    overrides: Mapping[str, np.ndarray],
    *,
    offset: int,
    null_links: bool,
    change_features: bool,
) -> _Copies | None:
    """Copy rows of ``table`` with a fresh primary key; ``None`` if impossible."""
    schema = database.schema.table(table)
    data = tables[table]
    foreign = _foreign_columns(database, table)
    new = {c: data[c][source] for c in data}
    new.update({c: np.asarray(v) for c, v in overrides.items()})
    pk = schema.primary_key
    if pk is not None and not set(pk) & set(overrides):
        free = [c for c in pk if c not in foreign]
        if not free:
            return None
        new[free[0]] = fresh_key(data[free[0]], len(source), offset)
    if null_links:
        for column in foreign - set(overrides) - set(pk or ()):
            new[column] = _nulls(len(source))
    if change_features:
        for feature in schema.feature_columns():
            if feature.name in overrides or feature.name == schema.time_column:
                continue
            new[feature.name] = _unseen(
                database, table, feature.name, new[feature.name]
            )
    return _Copies(table, source, new)


def _append(tables: dict[str, TableData], copies: _Copies) -> None:
    data = tables[copies.table]
    for column in data:
        data[column] = _concat(data[column], copies.columns[column])


def add_unreachable_entities(
    database: Database, entity: str, *, copies: int = 2, max_depth: int = 4
) -> tuple[Database, list[np.ndarray]]:
    """Add entities, and rows only reachable from them, with unseen values.

    Every entity row is copied ``copies`` times with a fresh primary key, and
    the rows reached from it through one-to-many relationships (up to
    ``max_depth`` hops) are copied with them and re-linked to the copies.
    Copied rows take category labels and numbers that the original data does
    not contain, often enough to be the most frequent ones, so anything
    learned from them changes. Foreign keys of copied rows that point
    elsewhere (shared dimensions, self-relationships) become missing, so the
    new rows are unreachable from the original entities through any path.

    Returns
    -------
    database : Database
        New database with the same declarations.
    keys : list of ndarray
        Primary key columns of the new entities.
    """
    tables = export_tables(database)
    schema = database.schema
    pk = schema.table(entity).primary_key
    if pk is None:
        raise ValueError(f"Entity table {entity!r} has no primary key.")
    n_entities = database.n_rows(entity)
    pending: list[_Copies] = []
    frontier: list[tuple[_Copies, int]] = []
    for round_ in range(copies):
        made = _copy_rows(
            database,
            tables,
            entity,
            np.arange(n_entities),
            {},
            offset=round_ * n_entities,
            null_links=True,
            change_features=True,
        )
        if made is None:
            raise ValueError(
                f"Cannot add entities to {entity!r}: every primary key column is "
                "also a foreign key."
            )
        pending.append(made)
        frontier.append((made, 0))
    counter = copies * n_entities
    while frontier:
        parent, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        for rel in schema.children_of(parent.table):
            if rel.child_table == parent.table:
                continue
            links = database._parent_index(rel.key)
            position = {int(p): i for i, p in enumerate(parent.source)}
            child_rows = np.flatnonzero(np.isin(links, parent.source))
            if child_rows.size == 0:
                continue
            owner = np.array([position[int(links[r])] for r in child_rows])
            overrides = {
                child_col: parent.columns[parent_col][owner]
                for child_col, parent_col in zip(
                    rel.child_columns, rel.parent_columns, strict=True
                )
            }
            made = _copy_rows(
                database,
                tables,
                rel.child_table,
                child_rows,
                overrides,
                offset=counter,
                null_links=True,
                change_features=True,
            )
            counter += child_rows.size
            if made is None:
                continue
            pending.append(made)
            frontier.append((made, depth + 1))
    for made in pending:
        _append(tables, made)
    new_keys = [
        np.concatenate([p.columns[c] for p in pending if p.table == entity]) for c in pk
    ]
    return rebuild(database, tables), new_keys


def add_future_rows(
    database: Database, entity: str, *, after: np.datetime64
) -> Database:
    """Copy the rows of every timed table except ``entity`` into the future.

    The copies keep their foreign keys, so they hang from existing entities,
    get times strictly after ``after`` and unseen labels and numbers. In
    temporal mode with cutoffs before ``after`` they must change nothing.
    """
    tables = export_tables(database)
    start = np.datetime64(after, "ns")
    counter = 0
    for name in database.table_names:
        table = database.schema.table(name)
        if name == entity or table.time_column is None:
            continue
        n = database.n_rows(name)
        times = start + np.arange(1, n + 1) * np.timedelta64(3600, "s")
        made = _copy_rows(
            database,
            tables,
            name,
            np.arange(n),
            {table.time_column: times.astype("datetime64[ns]")},
            offset=counter,
            null_links=False,
            change_features=True,
        )
        counter += n
        if made is not None:
            _append(tables, made)
    return rebuild(database, tables)


def shuffle_tables(database: Database, *, seed: int = 0) -> Database:
    """Copy ``database`` with every table in another physical row order."""
    rng = np.random.default_rng(seed)
    tables = export_tables(database)
    shuffled = {}
    for name, columns in tables.items():
        order = rng.permutation(database.n_rows(name))
        shuffled[name] = {c: v[order] for c, v in columns.items()}
    return rebuild(database, shuffled)


def without_time_columns(database: Database) -> Database:
    """Copy ``database`` without time columns and without datetime columns."""
    tables = export_tables(database)
    static = {}
    for name, columns in tables.items():
        table = database.schema.table(name)
        static[name] = {
            c: v
            for c, v in columns.items()
            if table.column(c).semantic_type != "datetime"
        }
    column_types = {
        t: {c: s for c, s in types.items() if c in static[t]}
        for t, types in database._options["column_types"].items()
    }
    exclude = {
        t: [c for c in cols if c in static[t]]
        for t, cols in database._options["exclude"].items()
    }
    return rebuild(
        database,
        static,
        time_columns={},
        column_types=column_types,
        exclude=exclude,
    )


# ---------------------------------------------------------------- discovery
def public_estimators() -> list[type]:
    """Every estimator class exported by a public subpackage of ``sklink``.

    Used by the contract suites to make sure each one is registered.
    """
    import importlib
    import inspect
    import pkgutil

    from sklearn.base import BaseEstimator

    import sklink

    found: set[type] = set()
    for module in pkgutil.iter_modules(sklink.__path__):
        if module.name.startswith("_"):
            continue
        package = importlib.import_module(f"sklink.{module.name}")
        for name in getattr(package, "__all__", ()):
            obj = getattr(package, name)
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseEstimator)
                and not inspect.isabstract(obj)
                and not name.startswith("Base")
            ):
                found.add(obj)
    return sorted(found, key=lambda c: c.__name__)


# ---------------------------------------------------------------- assertions
_PATCH_LOCK = threading.Lock()


@dataclass
class TableCopyCounter:
    """Number of :class:`~sklink.Database` objects built or unpickled."""

    created: int = 0
    unpickled: int = 0

    @property
    def total(self) -> int:
        """All copies."""
        return self.created + self.unpickled


@contextmanager
def assert_no_table_copies() -> Iterator[TableCopyCounter]:
    """Fail if a :class:`~sklink.Database` is built or unpickled inside the block.

    Building a database (``Database(...)``, ``with_tables``) and unpickling one
    are the only ways to copy its tables; ``clone``, ``copy`` and ``deepcopy``
    must return the same object. The counter wraps both entry points and
    delegates to them, for every thread, while the block runs.

    Yields
    ------
    counter : TableCopyCounter
        Counts so far, for assertions inside the block.
    """
    counter = TableCopyCounter()
    lock = threading.Lock()
    original_init = Database.__init__
    original_setstate = Database.__setstate__

    def counting_init(self: Database, *args: Any, **kwargs: Any) -> None:
        with lock:
            counter.created += 1
        original_init(self, *args, **kwargs)

    def counting_setstate(self: Database, state: dict[str, Any]) -> None:
        with lock:
            counter.unpickled += 1
        original_setstate(self, state)

    with _PATCH_LOCK:
        Database.__init__ = counting_init  # type: ignore[method-assign]
        Database.__setstate__ = counting_setstate  # type: ignore[method-assign]
    try:
        yield counter
    finally:
        with _PATCH_LOCK:
            Database.__init__ = original_init  # type: ignore[method-assign]
            Database.__setstate__ = original_setstate  # type: ignore[method-assign]
    if counter.total:
        raise AssertionError(
            f"Tables were copied: {counter.created} Database objects built and "
            f"{counter.unpickled} unpickled; clone, copy and deepcopy must share "
            "the same Database."
        )


def assert_features_equal(
    actual: Any, expected: Any, *, rtol: float = 1e-9, err_msg: str = ""
) -> None:
    """Assert two outputs are equal: same shape, same ``NaN`` and close floats.

    The tolerance is the one every backend must meet (``rtol=1e-9``).
    """
    a = np.asarray(actual)
    b = np.asarray(expected)
    if a.shape != b.shape:
        raise AssertionError(f"Shapes differ: {a.shape} != {b.shape}. {err_msg}")
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        np.testing.assert_allclose(
            a.astype(np.float64),
            b.astype(np.float64),
            rtol=rtol,
            atol=0,
            equal_nan=True,
            err_msg=err_msg,
        )
    else:
        np.testing.assert_array_equal(a, b, err_msg=err_msg)
