"""Immutable expression trees: what a feature reads from the database and how."""

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from sklink.database import Schema
from sklink.exceptions import SchemaError

__all__ = [
    "Aggregate",
    "Attribute",
    "Condition",
    "Expression",
    "Hop",
    "Path",
    "SampleFeature",
    "Scalar",
    "Window",
]

Scalar = bool | int | float | str | dt.datetime
Direction = Literal["to_many", "to_one"]
Operator = Literal["==", "!=", "in", "<", "<=", ">", ">=", "is_null", "not_null"]
OPERATORS: tuple[str, ...] = (
    "==",
    "!=",
    "in",
    "<",
    "<=",
    ">",
    ">=",
    "is_null",
    "not_null",
)


def normalize_scalar(value: Any) -> Scalar:
    """Turn NumPy scalars into the plain Python values stored in expressions."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool | int | str | dt.datetime):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            raise SchemaError("Expression constants cannot be NaN.")
        return float(value)
    raise SchemaError(
        f"Unsupported constant of type {type(value).__name__} in an expression."
    )


@dataclass(frozen=True)
class Hop:
    """One step along a relationship.

    ``to_many`` goes from a parent row to its child rows; ``to_one`` goes from a
    child row to its parent row. ``target`` is the table reached and
    ``qualified`` tells whether the canonical name must spell the relationship
    because several relationships lead to the same table.
    """

    relationship: str
    direction: Direction
    target: str = field(compare=False)
    qualified: bool = field(default=False, compare=False)
    self_link: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class Path:
    """Sequence of hops starting at the entity table. Empty means the entity itself."""

    hops: tuple[Hop, ...] = ()

    @property
    def depth(self) -> int:
        """Number of hops."""
        return len(self.hops)

    @property
    def is_to_one(self) -> bool:
        """Whether every hop is many-to-one (the path reaches at most one row)."""
        return all(h.direction == "to_one" for h in self.hops)

    def tables(self, entity: str) -> tuple[str, ...]:
        """Tables visited, starting with ``entity``."""
        return (entity, *(h.target for h in self.hops))

    def last_table(self, entity: str) -> str:
        """Table reached at the end of the path."""
        return self.hops[-1].target if self.hops else entity

    def validate(self, schema: Schema, entity: str) -> None:
        """Check that each hop starts where the previous one ended."""
        current = entity
        schema.table(entity)
        for hop in self.hops:
            rel = schema.relationship(hop.relationship)
            if hop.direction == "to_many":
                start, end = rel.parent_table, rel.child_table
            elif hop.direction == "to_one":
                start, end = rel.child_table, rel.parent_table
            else:
                raise SchemaError(f"Unknown hop direction {hop.direction!r}.")
            if start != current or end != hop.target:
                raise SchemaError(
                    f"Relationship {hop.relationship!r} cannot be followed "
                    f"{hop.direction} from table {current!r}."
                )
            current = end

    def to_list(self) -> list[dict[str, Any]]:
        """JSON-serializable form."""
        return [
            {
                "relationship": h.relationship,
                "direction": h.direction,
                "target": h.target,
                "qualified": h.qualified,
                "self_link": h.self_link,
            }
            for h in self.hops
        ]

    @classmethod
    def from_list(cls, data: list[Mapping[str, Any]]) -> "Path":
        """Inverse of :meth:`to_list`."""
        return cls(
            tuple(
                Hop(
                    d["relationship"],
                    d["direction"],
                    d["target"],
                    d["qualified"],
                    d["self_link"],
                )
                for d in data
            )
        )


@dataclass(frozen=True)
class Condition:
    """Filter on the rows of the last table of a path. Conditions are and-ed.

    The column is one of the last table itself, or, with ``lookup``, a column
    of the row reached from each of its rows by following many-to-one hops (a
    *lookup*, such as the product of an order line). A row without such a
    parent row, or whose parent is not visible at the cutoff, has a missing
    value there: only ``is_null`` holds for it.
    """

    column: str
    op: Operator
    value: Scalar | tuple[Scalar, ...] | None = field(default=None, compare=False)
    lookup: Path = Path()
    # Equality and hash follow the canonical spelling of the value, so that
    # 1, 1.0 and True are three conditions with three names, never one.
    _identity: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lookup, Path) or not self.lookup.is_to_one:
            raise SchemaError("A condition lookup only follows to_one hops.")
        if self.op not in OPERATORS:
            raise SchemaError(
                f"Unknown condition operator {self.op!r}; use one of {list(OPERATORS)}."
            )
        if self.op in {"is_null", "not_null"}:
            if self.value is not None:
                raise SchemaError(f"Operator {self.op!r} takes no value.")
        elif self.op == "in":
            if (
                not isinstance(self.value, tuple | list | frozenset | set)
                or not self.value
            ):
                raise SchemaError("Operator 'in' needs a non-empty tuple of values.")
            unique = {_identity(v): v for v in map(normalize_scalar, self.value)}
            values = sorted(unique.values(), key=_typed_sort_key)
            object.__setattr__(self, "value", tuple(values))
        else:
            if self.value is None:
                raise SchemaError(f"Operator {self.op!r} needs a value.")
            object.__setattr__(self, "value", normalize_scalar(self.value))
        object.__setattr__(self, "_identity", _identity(self.value))

    def sort_key(self) -> tuple[Any, ...]:
        """Canonical ordering: lookup, column, operator, then value.

        Conditions without a lookup come first, in their usual order.
        """
        value = self.value if isinstance(self.value, tuple) else (self.value,)
        return (
            tuple((h.relationship, h.direction) for h in self.lookup.hops),
            self.column,
            OPERATORS.index(self.op),
            tuple(_typed_sort_key(v) for v in value),
        )

    def table(self, start: str) -> str:
        """Table of the column, for rows of table ``start``."""
        return self.lookup.last_table(start)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form; ``"lookup"`` only when there is one."""
        out = {
            "column": self.column,
            "op": self.op,
            "value": _value_to_json(self.value),
        }
        if self.lookup.hops:
            out["lookup"] = self.lookup.to_list()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Condition":
        """Inverse of :meth:`to_dict`."""
        return cls(
            data["column"],
            data["op"],
            _value_from_json(data["value"]),
            Path.from_list(data.get("lookup", [])),
        )


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, int | float):
        return (2, value)
    if isinstance(value, dt.datetime):
        return (3, value.isoformat())
    return (4, str(value))


def _identity(value: Any) -> tuple[Any, ...]:
    """Type-aware key of a constant: equal keys mean equal canonical spelling."""
    if isinstance(value, tuple):
        return ("tuple", tuple(_identity(v) for v in value))
    if value is None:
        return ("none", "")
    if isinstance(value, bool):
        return ("bool", str(value))
    if isinstance(value, int):
        return ("int", str(value))
    if isinstance(value, float):
        return ("float", repr(value))
    if isinstance(value, dt.datetime):
        return ("datetime", value.isoformat())
    return ("str", str(value))


def _typed_sort_key(value: Any) -> tuple[Any, ...]:
    """Order by value, then by type, so ties such as 1 and 1.0 sort the same."""
    return (_sort_key(value), _identity(value))


def _value_to_json(value: Any) -> Any:
    if isinstance(value, tuple):
        return {"tuple": [_value_to_json(v) for v in value]}
    if isinstance(value, dt.datetime):
        return {"datetime": value.isoformat()}
    return value


def _value_from_json(value: Any) -> Any:
    if isinstance(value, dict):
        if "tuple" in value:
            return tuple(_value_from_json(v) for v in value["tuple"])
        if "datetime" in value:
            return dt.datetime.fromisoformat(value["datetime"])
    return value


@dataclass(frozen=True)
class Window:
    """Time window ending at the cutoff: ``cutoff - duration <= time < cutoff``."""

    duration: dt.timedelta

    def __post_init__(self) -> None:
        if not isinstance(self.duration, dt.timedelta) or self.duration <= dt.timedelta(
            0
        ):
            raise SchemaError("A window needs a positive timedelta.")


class Expression:
    """Base class of every expression.

    Expressions are immutable values: equal content means equal name and hash.
    They hold no data and no learned statistics, only explicit constants.
    """

    __slots__ = ()

    @property
    def name(self) -> str:
        """Canonical, stable name. See :func:`sklink.expressions.parse`."""
        from sklink.expressions._naming import format_expression

        return format_expression(self)

    if TYPE_CHECKING:

        @property
        def path(self) -> Path:
            """Path from the entity table."""

    def tables(self, entity: str) -> frozenset[str]:
        """Tables read by the expression."""
        return frozenset(self.path.tables(entity))

    def relationships(self) -> frozenset[str]:
        """Relationships followed by the expression."""
        return frozenset(h.relationship for h in self.path.hops)

    def columns(self, entity: str) -> frozenset[tuple[str, str]]:
        """``(table, column)`` pairs read by the expression (keys excluded)."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form; see :func:`expression_from_dict`."""
        raise NotImplementedError

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, repr=False)
class SampleFeature(Expression):
    """A column of the population table ``X`` itself."""

    column: str

    @property
    def path(self) -> Path:
        """Empty path: the value comes from ``X``."""
        return Path()

    def tables(self, entity: str) -> frozenset[str]:
        """No table of the database is read."""
        return frozenset()

    def columns(self, entity: str) -> frozenset[tuple[str, str]]:
        """No column of the database is read."""
        return frozenset()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return {"kind": "sample_feature", "column": self.column}

    def __repr__(self) -> str:
        return f"SampleFeature({self.column!r})"


@dataclass(frozen=True, repr=False)
class Attribute(Expression):
    """A column of the entity table, or of a table reached with ``to_one`` hops."""

    path: Path
    column: str

    def __post_init__(self) -> None:
        if not self.path.is_to_one:
            raise SchemaError(
                "An Attribute only follows to_one hops; use an Aggregate."
            )

    def columns(self, entity: str) -> frozenset[tuple[str, str]]:
        """Return the column read."""
        return frozenset({(self.path.last_table(entity), self.column)})

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return {"kind": "attribute", "path": self.path.to_list(), "column": self.column}

    def __repr__(self) -> str:
        return f"Attribute({self.name!r})"


@dataclass(frozen=True, repr=False)
class Aggregate(Expression):
    """A primitive applied to the rows reached through a ``to_many`` path."""

    primitive: str
    path: Path
    column: str | None = None
    where: tuple[Condition, ...] = ()
    window: Window | None = None
    params: tuple[tuple[str, Scalar], ...] = field(default=(), compare=False)
    # Parameters compare by canonical spelling, as condition values do.
    _params_identity: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.path.is_to_one:
            raise SchemaError(
                f"Aggregate {self.primitive!r} needs a path with a to_many hop."
            )
        where = tuple(sorted(set(self.where), key=Condition.sort_key))
        object.__setattr__(self, "where", where)
        params = tuple(
            sorted(
                ((str(k), normalize_scalar(v)) for k, v in self.params),
                key=lambda item: (item[0], _typed_sort_key(item[1])),
            )
        )
        object.__setattr__(self, "params", params)
        identity = tuple((k, _identity(v)) for k, v in params)
        object.__setattr__(self, "_params_identity", identity)

    def columns(self, entity: str) -> frozenset[tuple[str, str]]:
        """Return the aggregated column and the condition columns.

        Condition columns of a lookup belong to the table the lookup reaches.
        """
        table = self.path.last_table(entity)
        out = {(c.table(table), c.column) for c in self.where}
        if self.column is not None:
            out.add((table, self.column))
        return frozenset(out)

    def tables(self, entity: str) -> frozenset[str]:
        """Tables of the path and of the condition lookups."""
        table = self.path.last_table(entity)
        out = set(self.path.tables(entity))
        for condition in self.where:
            out.update(condition.lookup.tables(table))
        return frozenset(out)

    def relationships(self) -> frozenset[str]:
        """Relationships of the path and of the condition lookups."""
        out = {h.relationship for h in self.path.hops}
        for condition in self.where:
            out.update(h.relationship for h in condition.lookup.hops)
        return frozenset(out)

    def with_where(self, *conditions: Condition) -> "Aggregate":
        """Return the same aggregate with additional conditions."""
        return Aggregate(
            self.primitive,
            self.path,
            self.column,
            self.where + conditions,
            self.window,
            self.params,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return {
            "kind": "aggregate",
            "primitive": self.primitive,
            "path": self.path.to_list(),
            "column": self.column,
            "where": [c.to_dict() for c in self.where],
            "window": None
            if self.window is None
            else self.window.duration.total_seconds(),
            "params": [[k, _value_to_json(v)] for k, v in self.params],
        }

    def __repr__(self) -> str:
        return f"Aggregate({self.name!r})"


@dataclass(frozen=True, repr=False)
class LeafSum(Expression):
    """Learned weights of the rows reached through a ``to_many`` path, summed.

    The value of an entity is ``sum_l weight_l * count(path[where_l])`` over
    the ``terms`` (an ``Aggregate`` of primitive ``"count"`` on ``path`` and
    its weight), divided by ``count(path)`` for the primitive ``"mean"`` (and
    missing without rows). The terms of a fitted model are the leaves of a
    small tree over the rows of the path, as in getML's Relboost: each row
    gets the weight of its leaf, and the entity the sum or mean of them.
    Its name, such as ``mean_weights(orders: +0.4 [type == 'pickup'] -0.1
    [type in ('economy', 'express', 'standard')])``, is written to be read:
    :func:`~sklink.expressions.parse` does not read it back, and
    :func:`expression_from_dict` rebuilds it from :meth:`to_dict`.
    """

    primitive: str
    path: Path
    terms: tuple[tuple[Aggregate, float], ...]

    def __post_init__(self) -> None:
        if self.primitive not in {"sum", "mean"}:
            raise SchemaError("A LeafSum sums or averages: primitive 'sum' or 'mean'.")
        if not self.terms:
            raise SchemaError("A LeafSum needs at least one term.")
        for term, _ in self.terms:
            if term.primitive != "count" or term.path != self.path or term.column:
                raise SchemaError("The terms of a LeafSum count rows of its path.")
        terms = tuple((term, float(weight)) for term, weight in self.terms)
        object.__setattr__(self, "terms", terms)

    def columns(self, entity: str) -> frozenset[tuple[str, str]]:
        """Return the condition columns of the terms."""
        out: set[tuple[str, str]] = set()
        for term, _ in self.terms:
            out |= term.columns(entity)
        return frozenset(out)

    def tables(self, entity: str) -> frozenset[str]:
        """Tables of the path and of the condition lookups."""
        out: set[str] = set(self.path.tables(entity))
        for term, _ in self.terms:
            out |= term.tables(entity)
        return frozenset(out)

    def relationships(self) -> frozenset[str]:
        """Relationships of the path and of the condition lookups."""
        out: set[str] = set()
        for term, _ in self.terms:
            out |= term.relationships()
        return frozenset(out)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return {
            "kind": "leaf_sum",
            "primitive": self.primitive,
            "path": self.path.to_list(),
            "terms": [[term.to_dict(), weight] for term, weight in self.terms],
        }

    def __repr__(self) -> str:
        return f"LeafSum({self.name!r})"


def expression_from_dict(data: Mapping[str, Any]) -> Expression:
    """Rebuild an expression from :meth:`Expression.to_dict` output."""
    kind = data.get("kind")
    if kind == "sample_feature":
        return SampleFeature(data["column"])
    if kind == "attribute":
        return Attribute(Path.from_list(data["path"]), data["column"])
    if kind == "aggregate":
        window = data["window"]
        return Aggregate(
            primitive=data["primitive"],
            path=Path.from_list(data["path"]),
            column=data["column"],
            where=tuple(Condition.from_dict(c) for c in data["where"]),
            window=None if window is None else Window(dt.timedelta(seconds=window)),
            params=tuple((k, _value_from_json(v)) for k, v in data["params"]),
        )
    if kind == "leaf_sum":
        terms = []
        for term, weight in data["terms"]:
            aggregate = expression_from_dict(term)
            assert isinstance(aggregate, Aggregate)
            terms.append((aggregate, float(weight)))
        return LeafSum(data["primitive"], Path.from_list(data["path"]), tuple(terms))
    raise ValueError(f"Unknown expression kind {kind!r}.")
