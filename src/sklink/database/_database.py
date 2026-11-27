"""The immutable relational database handle passed to estimators."""

import os
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from sklink._config import get_config
from sklink.database._columns import (
    ColumnData,
    RawColumn,
    _raw_from_array,
    encode_column,
    read_table,
)
from sklink.database._keys import KeyIndex, key_kind
from sklink.database._schema import (
    SEMANTIC_TYPES,
    ColumnSchema,
    Relationship,
    Schema,
    SemanticType,
    TableSchema,
)
from sklink.exceptions import (
    IntegrityError,
    PerformanceWarning,
    SchemaError,
    SklinkWarning,
    _warn,
)

__all__ = ["Database"]

RelationshipLike = Relationship | tuple[str | Sequence[str], str | Sequence[str]]


def _check_unique_names(names: Sequence[str], what: str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        if not isinstance(name, str) or not name:
            raise SchemaError(f"{what} names must be non-empty strings, got {name!r}.")
        folded = name.casefold()
        if folded in seen:
            raise SchemaError(
                f"{what} names {seen[folded]!r} and {name!r} differ only in case."
            )
        seen[folded] = name


def _rel_side(value: str | Sequence[str]) -> str | tuple[str, ...]:
    return value if isinstance(value, str) else tuple(value)


def _as_tuple(value: str | Sequence[str]) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(value)


class Database:
    """Immutable, validated relational database used by scikit-link estimators.

    A ``Database`` holds several tables linked by primary and foreign keys. It is
    passed to estimators as the ``database`` hyperparameter, while ``X`` holds one
    row per sample with the key of the entity to predict for. The object is never
    copied: :func:`sklearn.base.clone`, :func:`copy.copy` and
    :func:`copy.deepcopy` return the same instance.

    Time is optional. Declare ``time_columns`` only when rows become available at
    a given time and the estimator receives a cutoff (``time=``).

    Parameters
    ----------
    tables : mapping of str to table
        Each table is a pandas, Polars or PyArrow table, a mapping of column name
        to one-dimensional array, or the path of a Parquet file.
    primary_keys : mapping of str to str, sequence of str or None
        Primary key column(s) of every table. ``None`` declares a table without a
        key, which cannot be the parent of a relationship.
    relationships : sequence of Relationship or (child, parent) tuples, default=()
        Foreign keys, written child first: ``("orders.customer_id", "customers.id")``.
    time_columns : mapping of str to str, default=None
        Datetime column that tells when each row of a table becomes available.
    column_types : mapping of str to mapping of str to str, default=None
        Override inferred semantic types (``"numeric"``, ``"categorical"``,
        ``"boolean"``, ``"datetime"``, ``"text"`` or ``"id"``) per table and column.
    exclude : mapping of str to sequence of str, default=None
        Columns that must never feed a feature.
    orphans : {"error", "warn", "ignore"}, default="error"
        What to do with non-null foreign keys that have no parent row:
        raise :class:`~sklink.exceptions.IntegrityError`, emit a
        :class:`~sklink.exceptions.SklinkWarning` with the number of rows, or
        keep them silently.
    validate : {"full", "schema", "none"}, default="full"
        ``"full"`` checks keys and orphans. ``"schema"`` and ``"none"`` skip the
        checks that scan data; with them, unique and non-null keys are the
        caller's responsibility. The declarations themselves (tables, columns,
        keys and relationships that exist and have compatible types) are always
        checked, because every later step relies on them, so ``"none"``
        currently behaves like ``"schema"``.

    Attributes
    ----------
    schema : Schema
        Data-free description of tables, keys and relationships.
    table_names : tuple of str
        Names of the tables.
    fingerprint : str
        Identity of this object and its content, used as cache key.

    Notes
    -----
    The tables are read into canonical storage when the object is built.
    Changing the original data frames or files afterwards is undefined
    behaviour: build a new ``Database`` (or use :meth:`with_tables`) instead.

    A database built only from Parquet files is pickled as a reference to its
    files, which are read again when it is loaded. A database held in memory
    is pickled with its data and emits a
    :class:`~sklink.exceptions.PerformanceWarning` once above
    ``sklink.set_config(warn_pickle_bytes=...)``; use :func:`sklink.detach`
    before saving a fitted model.

    Examples
    --------
    >>> import numpy as np
    >>> from sklink import Database
    >>> db = Database(
    ...     tables={
    ...         "customers": {"customer_id": np.array([1, 2, 3])},
    ...         "orders": {
    ...             "order_id": np.array([10, 11, 12]),
    ...             "customer_id": np.array([1, 1, 3]),
    ...             "amount": np.array([5.0, 7.5, 3.0]),
    ...         },
    ...     },
    ...     primary_keys={"customers": "customer_id", "orders": "order_id"},
    ...     relationships=[("orders.customer_id", "customers.customer_id")],
    ... )
    >>> db.n_rows("orders")
    3
    """

    def __init__(
        self,
        tables: Mapping[str, Any],
        *,
        primary_keys: Mapping[str, str | Sequence[str] | None],
        relationships: Sequence[RelationshipLike] = (),
        time_columns: Mapping[str, str] | None = None,
        column_types: Mapping[str, Mapping[str, SemanticType]] | None = None,
        exclude: Mapping[str, Sequence[str]] | None = None,
        orphans: Literal["error", "warn", "ignore"] = "error",
        validate: Literal["full", "schema", "none"] = "full",
    ) -> None:
        if orphans not in {"error", "warn", "ignore"}:
            raise ValueError(
                f"orphans must be 'error', 'warn' or 'ignore', got {orphans!r}."
            )
        if validate not in {"full", "schema", "none"}:
            raise ValueError(
                f"validate must be 'full', 'schema' or 'none', got {validate!r}."
            )
        if not isinstance(tables, Mapping) or not tables:
            raise TypeError(
                "tables must be a non-empty mapping of table name to table."
            )
        self._options: dict[str, Any] = {
            "primary_keys": dict(primary_keys),
            "relationships": list(relationships),
            "time_columns": dict(time_columns or {}),
            "column_types": {k: dict(v) for k, v in (column_types or {}).items()},
            "exclude": {k: list(v) for k, v in (exclude or {}).items()},
            "orphans": orphans,
            "validate": validate,
        }
        self._lock = threading.Lock()
        self._children_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pickle_warned = False
        self._build(dict(tables))
        self._fingerprint = self._make_fingerprint(tables)
        # A database read only from files pickles as a reference to them (DB-17).
        self._sources: dict[str, str] | None = (
            {name: str(Path(t).resolve()) for name, t in tables.items()}
            if all(isinstance(t, str | os.PathLike) for t in tables.values())
            else None
        )

    # ------------------------------------------------------------------ build
    def _build(self, tables: dict[str, Any]) -> None:
        options = self._options
        _check_unique_names(list(tables), "Table")
        primary_keys: dict[str, Any] = options["primary_keys"]
        for name in tables:
            if name not in primary_keys:
                raise SchemaError(
                    f"Table {name!r} has no entry in primary_keys. Declare its key, "
                    "or None for a table without one."
                )
        for name in primary_keys:
            if name not in tables:
                raise SchemaError(f"primary_keys names unknown table {name!r}.")
        relationships = [
            r
            if isinstance(r, Relationship)
            else Relationship(_rel_side(r[0]), _rel_side(r[1]))
            for r in options["relationships"]
        ]
        names = [r.key for r in relationships]
        if len(set(names)) != len(names):
            raise SchemaError(
                "Relationship names must be unique; pass Relationship(..., name=...) "
                "for several relationships between the same columns."
            )
        time_columns: dict[str, str] = options["time_columns"]
        column_types: dict[str, dict[str, str]] = options["column_types"]
        exclude: dict[str, list[str]] = options["exclude"]
        for mapping, what in (
            (time_columns, "time_columns"),
            (column_types, "column_types"),
            (exclude, "exclude"),
        ):
            for name in mapping:
                if name not in tables:
                    raise SchemaError(f"{what} names unknown table {name!r}.")

        raw_tables = {name: read_table(table, name) for name, table in tables.items()}
        key_columns: dict[str, set[str]] = {name: set() for name in tables}
        pk_tuples: dict[str, tuple[str, ...] | None] = {}
        for name, pk in primary_keys.items():
            pk_tuples[name] = None if pk is None else _as_tuple(pk)
            for column in pk_tuples[name] or ():
                key_columns[name].add(column)
        for rel in relationships:
            for table, columns in (
                (rel.child_table, rel.child_columns),
                (rel.parent_table, rel.parent_columns),
            ):
                if table not in raw_tables:
                    raise SchemaError(
                        f"Relationship {rel.key!r} names unknown table {table!r}."
                    )
                key_columns[table].update(columns)
            if pk_tuples[rel.parent_table] is None:
                raise SchemaError(
                    f"Relationship {rel.key!r} references table {rel.parent_table!r}, "
                    "which has no primary key."
                )
            if pk_tuples[rel.parent_table] != rel.parent_columns:
                raise SchemaError(
                    f"Relationship {rel.key!r} must reference the primary key "
                    f"{list(pk_tuples[rel.parent_table] or ())} of "
                    f"{rel.parent_table!r}."
                )

        storage: dict[str, dict[str, ColumnData]] = {}
        table_schemas: list[TableSchema] = []
        for name, raw in raw_tables.items():
            _check_unique_names(list(raw), f"Column of table {name!r}")
            for column in key_columns[name]:
                if column not in raw:
                    raise SchemaError(f"Table {name!r} has no column {column!r}.")
            overrides = column_types.get(name, {})
            for column, semantic in overrides.items():
                if column not in raw:
                    raise SchemaError(
                        f"column_types names unknown column {name}.{column}."
                    )
                if semantic not in SEMANTIC_TYPES:
                    raise SchemaError(
                        f"Unknown semantic type {semantic!r} for {name}.{column}; "
                        f"use one of {list(SEMANTIC_TYPES)}."
                    )
            time_column = time_columns.get(name)
            if time_column is not None and time_column not in raw:
                raise SchemaError(f"Time column {name}.{time_column} does not exist.")
            for column in exclude.get(name, []):
                if column not in raw:
                    raise SchemaError(f"exclude names unknown column {name}.{column}.")
            encoded: dict[str, ColumnData] = {}
            for column, raw_column in raw.items():
                chosen: str | None = overrides.get(column)
                if column in key_columns[name]:
                    chosen = "id"
                if column == time_column:
                    chosen = "datetime"
                encoded[column] = encode_column(column, raw_column, chosen)
            storage[name] = encoded
            table_schemas.append(
                TableSchema(
                    name=name,
                    columns=tuple(
                        ColumnSchema(
                            c.name,
                            c.semantic_type,  # type: ignore[arg-type]
                            c.physical_type,
                            c.timezone,
                        )
                        for c in encoded.values()
                    ),
                    primary_key=pk_tuples[name],
                    time_column=time_column,
                    excluded=frozenset(exclude.get(name, [])),
                )
            )
        self._check_timezones(storage, time_columns)
        self._schema = Schema(table_schemas, relationships)
        self._storage = self._canonical_order(storage, pk_tuples)
        self._n_rows = {
            name: len(next(iter(cols.values())).values)
            for name, cols in self._storage.items()
        }
        self._key_indexes: dict[str, KeyIndex] = {}
        for name, pk in pk_tuples.items():
            if pk is None:
                continue
            cols = [self._storage[name][c] for c in pk]
            index = KeyIndex([c.values for c in cols])
            self._key_indexes[name] = index
            if options["validate"] == "full":
                n_null = int(
                    np.count_nonzero(np.any([c.missing for c in cols], axis=0))
                )
                if n_null:
                    raise IntegrityError(
                        f"Primary key {list(pk)} of table {name!r} has {n_null} "
                        "null values."
                    )
                n_dup = index.duplicated()
                if n_dup:
                    raise IntegrityError(
                        f"Primary key {list(pk)} of table {name!r} has {n_dup} "
                        "duplicated values."
                    )
        self._parent_indexes = {rel.key: self._link(rel) for rel in relationships}

    @staticmethod
    def _check_timezones(
        storage: dict[str, dict[str, ColumnData]], time_columns: dict[str, str]
    ) -> None:
        aware = {
            storage[table][column].timezone is not None
            for table, column in time_columns.items()
        }
        if len(aware) > 1:
            raise SchemaError(
                "Time columns mix timezone-aware and naive datetimes; use one kind."
            )

    @staticmethod
    def _canonical_order(
        storage: dict[str, dict[str, ColumnData]],
        pk_tuples: dict[str, tuple[str, ...] | None],
    ) -> dict[str, dict[str, ColumnData]]:
        """Sort every table by its key so results never depend on input row order."""
        ordered: dict[str, dict[str, ColumnData]] = {}
        for name, columns in storage.items():
            pk = pk_tuples[name]
            sort_columns = [columns[c] for c in pk] if pk else list(columns.values())
            keys = []
            for column in reversed(sort_columns):
                values = column.values
                if values.dtype.kind == "O":
                    values = values.astype(str)
                keys.append(values)
                keys.append(column.missing)
            order = np.lexsort(keys) if keys else np.arange(0)
            ordered[name] = {c: data.take(order) for c, data in columns.items()}
        return ordered

    def _link(self, rel: Relationship) -> npt.NDArray[np.int64]:
        child = [self._storage[rel.child_table][c] for c in rel.child_columns]
        index = self._key_indexes[rel.parent_table]
        if not index.compatible([c.values for c in child]):
            raise IntegrityError(
                f"Relationship {rel.key!r}: foreign key and primary key types are "
                "incompatible (numbers against strings)."
            )
        missing = np.any([c.missing for c in child], axis=0)
        parents = index.lookup([c.values for c in child], missing)
        n_orphans = int(np.count_nonzero((parents < 0) & ~missing))
        policy = self._options["orphans"]
        if n_orphans and self._options["validate"] == "full" and policy != "ignore":
            message = (
                f"Relationship {rel.key!r} has {n_orphans} rows in {rel.child_table!r} "
                f"whose key has no matching row in {rel.parent_table!r}."
            )
            if policy == "error":
                raise IntegrityError(message + " Pass orphans='ignore' to keep them.")
            _warn(message, SklinkWarning)
        return parents

    def _make_fingerprint(self, tables: Mapping[str, Any]) -> str:
        if all(isinstance(t, str | os.PathLike) for t in tables.values()):
            parts = []
            for name, path in sorted(tables.items()):
                stat = Path(path).stat()
                parts.append(
                    f"{name}:{Path(path).resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
                )
            parts.append(self._schema.to_json())
            return uuid.uuid5(uuid.NAMESPACE_URL, "|".join(parts)).hex
        return uuid.uuid4().hex

    # --------------------------------------------------------------- public
    @property
    def schema(self) -> Schema:
        """Data-free description of the database."""
        return self._schema

    @property
    def table_names(self) -> tuple[str, ...]:
        """Names of the tables."""
        return self._schema.table_names

    @property
    def fingerprint(self) -> str:
        """Identity of this object and its content, used as cache key."""
        return self._fingerprint

    def n_rows(self, table: str) -> int:
        """Return the number of rows of a table."""
        self._schema.table(table)
        return self._n_rows[table]

    def describe(self) -> dict[str, Any]:
        """Return a summary of tables, columns and relationships, without data."""
        return {
            "tables": {
                t.name: {
                    "n_rows": self._n_rows[t.name],
                    "primary_key": None
                    if t.primary_key is None
                    else list(t.primary_key),
                    "time_column": t.time_column,
                    "columns": {c.name: c.semantic_type for c in t.columns},
                }
                for t in (self._schema.table(n) for n in self.table_names)
            },
            "relationships": [r.to_dict() for r in self._schema.relationships],
        }

    def with_tables(self, **tables: Any) -> "Database":
        """Return a new database with some tables replaced and the same declarations.

        Parameters
        ----------
        **tables
            New data for existing tables, by name.

        Returns
        -------
        database : Database
            A new object, with a new fingerprint.
        """
        for name in tables:
            self._schema.table(name)
        current = {name: self._export_raw(name) for name in self.table_names}
        current.update(tables)
        return Database(current, **self._options)

    @classmethod
    def from_parquet_dir(
        cls, path: str | os.PathLike[str], *, schema: "Schema | str | os.PathLike[str]"
    ) -> "Database":
        """Build a database from one Parquet file per table and a schema.

        Parameters
        ----------
        path : str or path-like
            Folder with a ``<table>.parquet`` file for every table of the schema.
        schema : Schema, JSON string or path of a JSON file
            The schema, as written by :meth:`Schema.to_json`.

        Returns
        -------
        database : Database
        """
        if not isinstance(schema, Schema):
            text = str(schema)
            candidate = Path(text)
            if not text.lstrip().startswith("{") and candidate.exists():
                text = candidate.read_text(encoding="utf-8")
            schema = Schema.from_json(text)
        folder = Path(path)
        tables = {name: folder / f"{name}.parquet" for name in schema.table_names}
        for name, file in tables.items():
            if not file.exists():
                raise SchemaError(
                    f"Missing Parquet file for table {name!r}: {file.name}."
                )
        return cls(tables, **_options_from_schema(schema))

    # ------------------------------------------------------------- internal
    def _export_table(self, name: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for column, data in self._storage[name].items():
            out[column] = _decode(data)
        return out

    def _export_raw(self, name: str) -> dict[str, RawColumn]:
        """Like :meth:`_export_table`, keeping the timezone of datetimes."""
        out: dict[str, RawColumn] = {}
        for column, values in self._export_table(name).items():
            raw = _raw_from_array(column, values)
            timezone = self._storage[name][column].timezone
            out[column] = RawColumn(raw.values, raw.missing, raw.hint, timezone)
        return out

    def _column(self, table: str, column: str) -> ColumnData:
        try:
            return self._storage[table][column]
        except KeyError:
            self._schema.table(table).column(column)
            raise

    def _parent_index(self, relationship: str) -> npt.NDArray[np.int64]:
        """Parent row of every child row, ``-1`` without parent."""
        return self._parent_indexes[relationship]

    def _children_index(self, relationship: str) -> tuple[np.ndarray, np.ndarray]:
        """CSR offsets over parent rows and the child rows sorted by parent."""
        cached = self._children_cache.get(relationship)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._children_cache.get(relationship)
            if cached is None:
                parents = self._parent_indexes[relationship]
                n_parents = self._n_rows[
                    self._schema.relationship(relationship).parent_table
                ]
                valid = np.flatnonzero(parents >= 0)
                order = valid[np.argsort(parents[valid], kind="stable")]
                counts = np.bincount(parents[valid], minlength=n_parents)
                offsets = np.zeros(n_parents + 1, dtype=np.int64)
                np.cumsum(counts, out=offsets[1:])
                cached = (offsets, order.astype(np.int64))
                self._children_cache[relationship] = cached
        return cached

    def _lookup_entity(
        self, table: str, columns: Sequence[np.ndarray], missing: np.ndarray
    ) -> npt.NDArray[np.int64]:
        """Row positions in ``table`` of the given key values, ``-1`` if unknown."""
        index = self._key_indexes.get(table)
        if index is None:
            raise SchemaError(
                f"Table {table!r} has no primary key and cannot be an entity."
            )
        if len(columns) != index.n_components:
            raise SchemaError(
                f"Table {table!r} has a key of {index.n_components} columns, got "
                f"{len(columns)}."
            )
        if not index.compatible(columns):
            kinds = [key_kind(c) for c in columns]
            raise SchemaError(
                f"Key values of kind {kinds} cannot match the primary key of {table!r} "
                f"({index.kinds})."
            )
        return index.lookup(columns, missing)

    def _nbytes(self) -> int:
        return sum(c.nbytes for cols in self._storage.values() for c in cols.values())

    # ------------------------------------------------------- python protocol
    def __sklearn_clone__(self) -> "Database":
        return self

    def __copy__(self) -> "Database":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "Database":
        return self

    def __getstate__(self) -> dict[str, Any]:
        if self._sources is not None:
            return {"_sources": self._sources, "_options": self._options}
        nbytes = self._nbytes()
        threshold = get_config()["warn_pickle_bytes"]
        if nbytes > threshold and not self._pickle_warned:
            self._pickle_warned = True
            _warn(
                f"Pickling a Database that holds {nbytes / 2**20:.0f} MiB in memory. "
                "Use sklink.detach before saving a model, or a Parquet-backed "
                "Database to pass references instead of data.",
                PerformanceWarning,
            )
        state = self.__dict__.copy()
        del state["_lock"]
        state["_children_cache"] = {}
        state["_pickle_warned"] = False
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        if "_storage" in state:
            self.__dict__.update(state)
            return
        # File-backed: read the files again. Unchanged files give the same
        # fingerprint; changed files are new content and get a new one.
        self._options = state["_options"]
        self._sources = state["_sources"]
        self._children_cache = {}
        self._pickle_warned = False
        tables = {name: Path(path) for name, path in self._sources.items()}
        self._build(dict(tables))
        self._fingerprint = self._make_fingerprint(tables)

    def __repr__(self) -> str:
        rows = ", ".join(f"{name}={self._n_rows[name]}" for name in self.table_names)
        return (
            f"Database({len(self.table_names)} tables: {rows}; {self._fingerprint[:8]})"
        )


def _decode(data: ColumnData) -> np.ndarray:
    """Turn canonical storage back into user-facing values (used by with_tables)."""
    if data.semantic_type == "categorical":
        assert data.categories is not None
        if not data.has_missing and data.categories.dtype.kind in "biu":
            # Integer or boolean labels keep their physical type.
            return np.asarray(data.categories[data.values])
        out = np.empty(len(data.values), dtype=object)
        present = ~data.missing
        out[present] = data.categories[data.values[present]]
        out[data.missing] = None
        return out
    if data.semantic_type == "datetime":
        out_dt = data.values.view("datetime64[ns]").copy()
        out_dt[data.missing] = np.datetime64("NaT", "ns")
        return out_dt
    if data.semantic_type in {"id", "text"} and data.has_missing:
        out = np.asarray(data.values, dtype=object).copy()
        out[data.missing] = None
        return out
    if data.semantic_type == "boolean":
        if not data.has_missing:
            return data.values.astype(bool)
        # Missing booleans must stay booleans, not become a float column.
        out = np.empty(len(data.values), dtype=object)
        out[~data.missing] = data.values[~data.missing] > 0
        out[data.missing] = None
        return out
    if data.semantic_type == "numeric" and not data.has_missing:
        try:
            physical = np.dtype(data.physical_type)
        except TypeError:
            return data.values
        if physical.kind in "iu":
            return data.values.astype(physical)
    return data.values


def _options_from_schema(schema: Schema) -> dict[str, Any]:
    tables = [schema.table(name) for name in schema.table_names]
    return {
        "primary_keys": {
            t.name: None if t.primary_key is None else list(t.primary_key)
            for t in tables
        },
        "relationships": list(schema.relationships),
        "time_columns": {t.name: t.time_column for t in tables if t.time_column},
        "column_types": {
            t.name: {
                c.name: c.semantic_type for c in t.columns if c.semantic_type != "id"
            }
            for t in tables
        },
        "exclude": {t.name: sorted(t.excluded) for t in tables if t.excluded},
    }
