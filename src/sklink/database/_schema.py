"""Data-free description of a relational database: tables, keys and relationships."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from sklink.exceptions import SchemaError

__all__ = ["ColumnSchema", "Relationship", "Schema", "SemanticType", "TableSchema"]

SemanticType = Literal["numeric", "categorical", "boolean", "datetime", "text", "id"]
"""Semantic type of a column, which decides the primitives that apply to it.

One of ``"numeric"``, ``"categorical"``, ``"boolean"``, ``"datetime"``, ``"text"``
or ``"id"``. It is inferred from the data and can be overridden with
``Database(column_types=...)``.
"""
SEMANTIC_TYPES: tuple[str, ...] = get_args(SemanticType)
FORMAT_VERSION = 1


def _split_qualified(value: str, what: str) -> tuple[str, str]:
    table, sep, column = value.rpartition(".")
    if not sep or not table or not column:
        raise SchemaError(
            f"{what} must be written as 'table.column', got {value!r}. Use a "
            "Relationship object for table or column names that contain dots."
        )
    return table, column


def _normalize_side(
    value: str | Sequence[str], what: str
) -> tuple[str, tuple[str, ...]]:
    items = [value] if isinstance(value, str) else list(value)
    if not items:
        raise SchemaError(f"{what} of a relationship cannot be empty.")
    pairs = [_split_qualified(item, what) for item in items]
    tables = {table for table, _ in pairs}
    if len(tables) != 1:
        raise SchemaError(f"All columns of the {what} side must belong to one table.")
    return pairs[0][0], tuple(column for _, column in pairs)


@dataclass(frozen=True)
class Relationship:
    """A foreign key of a child table that references the primary key of a parent.

    Parameters
    ----------
    child : str or sequence of str
        ``"table.column"`` of the foreign key, or several for a composite key.
    parent : str or sequence of str
        ``"table.column"`` of the referenced primary key, in the same order.
    name : str, default=None
        Unique name. Defaults to ``"{child_table}.{child_column}->{parent_table}"``.

    Examples
    --------
    >>> from sklink import Relationship
    >>> rel = Relationship("orders.customer_id", "customers.id")
    >>> rel.name, rel.child_table, rel.parent_table
    ('orders.customer_id->customers', 'orders', 'customers')
    """

    child: str | tuple[str, ...]
    parent: str | tuple[str, ...]
    name: str | None = None
    child_table: str = field(init=False, repr=False, compare=False)
    child_columns: tuple[str, ...] = field(init=False, repr=False, compare=False)
    parent_table: str = field(init=False, repr=False, compare=False)
    parent_columns: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        child_table, child_columns = _normalize_side(self.child, "child")
        parent_table, parent_columns = _normalize_side(self.parent, "parent")
        if len(child_columns) != len(parent_columns):
            raise SchemaError(
                f"Relationship {self.child!r} -> {self.parent!r} has "
                f"{len(child_columns)} child and {len(parent_columns)} parent columns."
            )
        child = self.child if isinstance(self.child, str) else tuple(self.child)
        parent = self.parent if isinstance(self.parent, str) else tuple(self.parent)
        object.__setattr__(self, "child", child)
        object.__setattr__(self, "parent", parent)
        object.__setattr__(self, "child_table", child_table)
        object.__setattr__(self, "child_columns", child_columns)
        object.__setattr__(self, "parent_table", parent_table)
        object.__setattr__(self, "parent_columns", parent_columns)
        if self.name is None:
            default = f"{child_table}.{'+'.join(child_columns)}->{parent_table}"
            object.__setattr__(self, "name", default)
        elif not isinstance(self.name, str) or not self.name:
            raise SchemaError("Relationship name must be a non-empty string.")

    @property
    def key(self) -> str:
        """Name of the relationship, never ``None`` after construction."""
        assert self.name is not None
        return self.name

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable description."""
        return {
            "name": self.key,
            "child_table": self.child_table,
            "child_columns": list(self.child_columns),
            "parent_table": self.parent_table,
            "parent_columns": list(self.parent_columns),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Relationship":
        """Build a relationship from :meth:`to_dict` output."""
        child = tuple(f"{data['child_table']}.{c}" for c in data["child_columns"])
        parent = tuple(f"{data['parent_table']}.{c}" for c in data["parent_columns"])
        return cls(
            child[0] if len(child) == 1 else child,
            parent[0] if len(parent) == 1 else parent,
            name=data["name"],
        )


@dataclass(frozen=True)
class ColumnSchema:
    """Name and types of one column."""

    name: str
    semantic_type: SemanticType
    physical_type: str
    timezone: str | None = None


@dataclass(frozen=True)
class TableSchema:
    """Columns, primary key and optional time column of one table."""

    name: str
    columns: tuple[ColumnSchema, ...]
    primary_key: tuple[str, ...] | None
    time_column: str | None = None
    excluded: frozenset[str] = frozenset()

    def column(self, name: str) -> ColumnSchema:
        """Return the schema of a column, or raise :class:`SchemaError`."""
        for column in self.columns:
            if column.name == name:
                return column
        raise SchemaError(f"Table {self.name!r} has no column {name!r}.")

    @property
    def column_names(self) -> tuple[str, ...]:
        """Names of the columns, in storage order."""
        return tuple(column.name for column in self.columns)

    def feature_columns(self) -> tuple[ColumnSchema, ...]:
        """Columns that may feed a primitive: not keys, not excluded, not text."""
        return tuple(
            c
            for c in self.columns
            if c.semantic_type not in {"id", "text"} and c.name not in self.excluded
        )


class Schema:
    """Immutable, data-free description of a database.

    A schema lists tables, their columns with semantic types, primary keys,
    optional time columns and relationships. It holds no data and no statistics,
    and round-trips through JSON.

    Parameters
    ----------
    tables : iterable of TableSchema
        Table descriptions.
    relationships : iterable of Relationship
        Foreign keys between tables.

    Examples
    --------
    >>> from sklink import Schema
    >>> from sklink.datasets import load_shop
    >>> schema = load_shop().database.schema
    >>> schema
    Schema(tables=['customers', 'orders', 'order_items', 'products'], relationships=3)
    >>> schema.table("orders").column("type").semantic_type
    'categorical'
    >>> Schema.from_json(schema.to_json()) == schema
    True
    """

    __slots__ = ("_relationships", "_tables")

    def __init__(
        self, tables: Iterable[TableSchema], relationships: Iterable[Relationship] = ()
    ) -> None:
        self._tables = {table.name: table for table in tables}
        self._relationships = {rel.key: rel for rel in relationships}

    def __reduce__(self) -> tuple[type["Schema"], tuple[Any, ...]]:
        # Rebuilt by calling the class, as pickle and copy do with this method.
        # Without it, serializers that read ``__reduce__`` directly (skops)
        # refuse a class with ``__slots__`` and no ``__getstate__``.
        return type(self), (tuple(self._tables.values()), self.relationships)

    # -- access -------------------------------------------------------------
    @property
    def table_names(self) -> tuple[str, ...]:
        """Names of the tables, in declaration order."""
        return tuple(self._tables)

    @property
    def relationships(self) -> tuple[Relationship, ...]:
        """Relationships, in declaration order."""
        return tuple(self._relationships.values())

    def table(self, name: str) -> TableSchema:
        """Return a table schema, or raise :class:`SchemaError`."""
        try:
            return self._tables[name]
        except KeyError:
            raise SchemaError(
                f"Unknown table {name!r}. Available tables: {sorted(self._tables)}."
            ) from None

    def relationship(self, name: str) -> Relationship:
        """Return a relationship by name, or raise :class:`SchemaError`."""
        try:
            return self._relationships[name]
        except KeyError:
            raise SchemaError(
                f"Unknown relationship {name!r}. Available relationships: "
                f"{sorted(self._relationships)}."
            ) from None

    def children_of(self, table: str) -> tuple[Relationship, ...]:
        """Relationships whose parent is ``table`` (one-to-many from ``table``)."""
        return tuple(r for r in self._relationships.values() if r.parent_table == table)

    def parents_of(self, table: str) -> tuple[Relationship, ...]:
        """Relationships whose child is ``table`` (many-to-one from ``table``)."""
        return tuple(r for r in self._relationships.values() if r.child_table == table)

    # -- comparison ---------------------------------------------------------
    def missing_from(self, other: "Schema") -> list[str]:
        """List what this schema uses and ``other`` lacks (tables, columns, links)."""
        missing: list[str] = []
        for table in self._tables.values():
            if table.name not in other._tables:
                missing.append(f"table {table.name!r}")
                continue
            other_table = other._tables[table.name]
            other_columns = {c.name: c for c in other_table.columns}
            for column in table.columns:
                found = other_columns.get(column.name)
                if found is None:
                    missing.append(f"column {table.name}.{column.name}")
                elif found.semantic_type != column.semantic_type:
                    # Types inferred from the values can differ between two
                    # sets of rows of the same column: name the declaration
                    # that settles it.
                    declared = {table.name: {column.name: column.semantic_type}}
                    missing.append(
                        f"column {table.name}.{column.name} as "
                        f"{column.semantic_type} (found {found.semantic_type}; "
                        f"if its type was inferred, declare it with "
                        f"column_types={declared!r})"
                    )
            if (
                table.time_column is not None
                and table.time_column != other_table.time_column
            ):
                missing.append(f"time column {table.time_column!r} of {table.name!r}")
        for rel in self._relationships.values():
            other_rel = other._relationships.get(rel.key)
            if other_rel is None or other_rel.to_dict() != rel.to_dict():
                missing.append(f"relationship {rel.key!r}")
        return missing

    def subset(self, tables: Iterable[str], relationships: Iterable[str]) -> "Schema":
        """Return the schema restricted to some tables and relationships."""
        names = set(tables)
        rel_names = set(relationships)
        return Schema(
            [t for t in self._tables.values() if t.name in names],
            [r for r in self._relationships.values() if r.key in rel_names],
        )

    # -- serialization ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable description with ``format_version``."""
        return {
            "format_version": FORMAT_VERSION,
            "tables": [
                {
                    "name": t.name,
                    "primary_key": None
                    if t.primary_key is None
                    else list(t.primary_key),
                    "time_column": t.time_column,
                    "excluded": sorted(t.excluded),
                    "columns": [
                        {
                            "name": c.name,
                            "semantic_type": c.semantic_type,
                            "physical_type": c.physical_type,
                            "timezone": c.timezone,
                        }
                        for c in t.columns
                    ],
                }
                for t in self._tables.values()
            ],
            "relationships": [r.to_dict() for r in self._relationships.values()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Schema":
        """Build a schema from :meth:`to_dict` output."""
        version = data.get("format_version")
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise ValueError(
                f"Schema format_version {version!r} is not supported by this version "
                "of scikit-link; upgrade scikit-link to read it."
            )
        tables = [
            TableSchema(
                name=t["name"],
                columns=tuple(
                    ColumnSchema(
                        c["name"], c["semantic_type"], c["physical_type"], c["timezone"]
                    )
                    for c in t["columns"]
                ),
                primary_key=None
                if t["primary_key"] is None
                else tuple(t["primary_key"]),
                time_column=t["time_column"],
                excluded=frozenset(t["excluded"]),
            )
            for t in data["tables"]
        ]
        rels = [Relationship.from_dict(r) for r in data["relationships"]]
        return cls(tables, rels)

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Schema":
        """Read a schema written by :meth:`to_json`."""
        return cls.from_dict(json.loads(text))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Schema):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(self.to_json())

    def __repr__(self) -> str:
        return (
            f"Schema(tables={list(self._tables)}, "
            f"relationships={len(self._relationships)})"
        )
