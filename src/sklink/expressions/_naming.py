"""Canonical names of expressions and the parser that reads them back.

Grammar (whitespace as written by :func:`format_expression`)::

    expression  := aggregate | attribute
    aggregate   := PRIMITIVE "(" path ["[" condition (" & " condition)* "]"]
                   ["|" DURATION] ("," NAME "=" value)* ")"
    DURATION    := number ("d" | "h" | "min" | "s")
    attribute   := path
    path        := segment ("." segment)*        # last segment is the column
    segment     := NAME | "<" RELATIONSHIP [":to_many" | ":to_one"] ">"
    condition   := column OP value | column "in" "(" value ("," value)* ")"
                 | column "is null" | column "is not null"
    column      := (segment ".")* NAME           # segments: many-to-one lookup
    value       := number | "'" string "'" | "true" | "false"
                 | "datetime('" ISO "')"

Names are bare when they match ``[A-Za-z_][A-Za-z0-9_]*`` and are not reserved
words; otherwise they are quoted with backticks (a literal backtick is doubled).
A path segment is the name of the table reached, or ``<relationship>`` when
several relationships lead from the same table to that table.

A condition column may be prefixed by segments of many-to-one hops from the
last table of the path (a lookup): ``orders.order_items[products.category ==
'toys']`` keeps the order items whose product is a toy. In a lookup, a
``<relationship>`` segment is always followed from child to parent.
"""

import datetime as dt
import re
from typing import Any

from sklink.database import Schema
from sklink.exceptions import SchemaError
from sklink.expressions._ast import (
    Aggregate,
    Attribute,
    Condition,
    Expression,
    Hop,
    LeafSum,
    Path,
    SampleFeature,
    Window,
)
from sklink.primitives import get_primitive

__all__ = ["format_expression", "make_hop", "parse"]

_BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_RESERVED = frozenset(
    {"true", "false", "in", "is", "not", "null", "datetime", "inf", "nan"}
)
_OPS_DISPLAY = {"==": "==", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


# ------------------------------------------------------------------ formatting
def format_identifier(name: str) -> str:
    """Write a table or column name, quoting it when needed."""
    if _BARE.match(name) and name.lower() not in _RESERVED:
        return name
    return "`" + name.replace("`", "``") + "`"


def format_value(value: Any) -> str:
    """Write a constant so that it reads back to the same value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return repr(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dt.datetime):
        return f"datetime('{value.isoformat()}')"
    if isinstance(value, str):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    raise SchemaError(f"Cannot write a constant of type {type(value).__name__}.")


def format_duration(duration: dt.timedelta) -> str:
    """Write a window length such as ``30d``, ``12h`` or ``30min``."""
    seconds = duration.total_seconds()
    # Minutes are "min", as in duration parameters; "m" could mean months.
    for unit, size in (("d", 86_400), ("h", 3_600), ("min", 60)):
        if seconds % size == 0:
            return f"{int(seconds // size)}{unit}"
    if seconds == int(seconds):
        return f"{int(seconds)}s"
    # Fixed-point, never ``1e-05s``: the grammar has no exponents in durations.
    whole, micro = divmod(duration // dt.timedelta(microseconds=1), 1_000_000)
    return f"{whole}.{micro:06d}".rstrip("0") + "s"


def _format_segment(hop: Hop, self_link: bool) -> str:
    if not hop.qualified:
        return format_identifier(hop.target)
    suffix = f":{hop.direction}" if self_link else ""
    return f"<{hop.relationship}{suffix}>"


def _format_path(path: Path) -> list[str]:
    return [_format_segment(h, h.self_link) for h in path.hops]


def format_condition(condition: Condition) -> str:
    """Write one condition."""
    column = ".".join(
        [*_format_path(condition.lookup), format_identifier(condition.column)]
    )
    if condition.op == "is_null":
        return f"{column} is null"
    if condition.op == "not_null":
        return f"{column} is not null"
    if condition.op == "in":
        assert isinstance(condition.value, tuple)
        return f"{column} in ({', '.join(format_value(v) for v in condition.value)})"
    return f"{column} {_OPS_DISPLAY[condition.op]} {format_value(condition.value)}"


def format_expression(expression: Expression) -> str:
    """Canonical name of an expression."""
    if isinstance(expression, SampleFeature):
        return format_identifier(expression.column)
    if isinstance(expression, Attribute):
        return ".".join(
            [*_format_path(expression.path), format_identifier(expression.column)]
        )
    if isinstance(expression, Aggregate):
        parts = _format_path(expression.path)
        if expression.column is not None:
            parts.append(format_identifier(expression.column))
        text = ".".join(parts)
        if expression.where:
            text += (
                "[" + " & ".join(format_condition(c) for c in expression.where) + "]"
            )
        if expression.window is not None:
            text += "|" + format_duration(expression.window.duration)
        for key, value in expression.params:
            text += f", {format_identifier(key)}={format_value(value)}"
        return f"{expression.primitive}({text})"
    if isinstance(expression, LeafSum):
        terms = []
        for term, weight in expression.terms:
            where = " & ".join(format_condition(c) for c in term.where) or "*"
            sign = "+" if weight >= 0 else ""
            terms.append(f"{sign}{format_value(weight)} [{where}]")
        text = ".".join(_format_path(expression.path))
        return f"{expression.primitive}_weights({text}: {' '.join(terms)})"
    raise TypeError(f"Unknown expression type {type(expression).__name__}.")


# --------------------------------------------------------------------- hops
def make_hop(schema: Schema, current: str, relationship: str, direction: str) -> Hop:
    """Build a hop from ``current`` along ``relationship``, deciding its spelling."""
    rel = schema.relationship(relationship)
    if direction == "to_many":
        if rel.parent_table != current:
            raise SchemaError(
                f"Relationship {relationship!r} does not start at {current!r}."
            )
        target = rel.child_table
    else:
        if rel.child_table != current:
            raise SchemaError(
                f"Relationship {relationship!r} does not start at {current!r}."
            )
        target = rel.parent_table
    siblings = [
        r
        for r in schema.relationships
        if (r.parent_table == current and r.child_table == target)
        or (r.child_table == current and r.parent_table == target)
    ]
    self_link = rel.parent_table == rel.child_table
    qualified = len(siblings) > 1 or self_link
    return Hop(relationship, direction, target, qualified, self_link)  # type: ignore[arg-type]


# ------------------------------------------------------------------- parsing
class _Parser:
    def __init__(self, text: str, schema: Schema, entity: str) -> None:
        self.text = text
        self.pos = 0
        self.schema = schema
        self.entity = entity

    def error(self, message: str) -> ValueError:
        return ValueError(
            f"Cannot parse expression {self.text!r} at position {self.pos}: {message}."
        )

    def peek(self, token: str) -> bool:
        return self.text.startswith(token, self.pos)

    def expect(self, token: str) -> None:
        if not self.peek(token):
            raise self.error(f"expected {token!r}")
        self.pos += len(token)

    def skip_spaces(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] == " ":
            self.pos += 1

    def name(self) -> str:
        if self.peek("`"):
            self.pos += 1
            out = []
            while True:
                end = self.text.find("`", self.pos)
                if end < 0:
                    raise self.error("unterminated quoted name")
                out.append(self.text[self.pos : end])
                self.pos = end + 1
                if self.peek("`"):
                    out.append("`")
                    self.pos += 1
                    continue
                return "".join(out)
        match = re.compile(r"[A-Za-z_][A-Za-z0-9_]*").match(self.text, self.pos)
        if match is None:
            raise self.error("expected a name")
        self.pos = match.end()
        return match.group()

    def segment(self) -> tuple[str, str | None]:
        """Return ``("table", name)`` or ``("relationship", name)`` plus direction."""
        if self.peek("<"):
            start = self.pos + 1
            names = {r.key for r in self.schema.relationships}
            for end in range(start, len(self.text)):
                if self.text[end] != ">":
                    continue
                content = self.text[start:end]
                base, _, direction = (
                    content.partition(":")
                    if content.endswith((":to_many", ":to_one"))
                    else (content, "", "")
                )
                if base in names and (
                    end + 1 == len(self.text) or self.text[end + 1] in ".[)|,"
                ):
                    self.pos = end + 1
                    return "relationship:" + (direction or ""), base
            raise self.error("unknown relationship")
        return "name", self.name()

    def segments(self) -> list[tuple[str, str]]:
        items = [self.segment()]
        while self.peek("."):
            self.pos += 1
            items.append(self.segment())
        return items  # type: ignore[return-value]

    def value(self) -> Any:
        self.skip_spaces()
        if self.peek("'"):
            self.pos += 1
            out = []
            while self.pos < len(self.text):
                char = self.text[self.pos]
                if char == "\\":
                    out.append(self.text[self.pos + 1 : self.pos + 2])
                    self.pos += 2
                    continue
                if char == "'":
                    self.pos += 1
                    return "".join(out)
                out.append(char)
                self.pos += 1
            raise self.error("unterminated string")
        if self.peek("true"):
            self.pos += 4
            return True
        if self.peek("false"):
            self.pos += 5
            return False
        if self.peek("datetime('"):
            self.pos += len("datetime('")
            end = self.text.find("')", self.pos)
            if end < 0:
                raise self.error("unterminated datetime")
            text = self.text[self.pos : end]
            self.pos = end + 2
            return dt.datetime.fromisoformat(text)
        match = re.compile(
            r"-?(inf|\d+(\.\d*)?([eE][-+]?\d+)?|\.\d+([eE][-+]?\d+)?)"
        ).match(self.text, self.pos)
        if match is None:
            raise self.error("expected a value")
        self.pos = match.end()
        token = match.group()
        if re.fullmatch(r"-?\d+", token):
            return int(token)
        return float(token)

    def condition(self) -> tuple[list[tuple[str, str]], Condition]:
        """Lookup segments of a condition and the condition without its lookup."""
        self.skip_spaces()
        segments = self.segments()
        kind, column = segments.pop()
        if kind != "name":
            raise self.error("a condition must name a column")
        self.skip_spaces()
        if self.peek("is not null"):
            self.pos += len("is not null")
            return segments, Condition(column, "not_null")
        if self.peek("is null"):
            self.pos += len("is null")
            return segments, Condition(column, "is_null")
        if self.peek("in ("):
            self.pos += len("in (")
            values = [self.value()]
            self.skip_spaces()
            while self.peek(","):
                self.pos += 1
                values.append(self.value())
                self.skip_spaces()
            self.expect(")")
            return segments, Condition(column, "in", tuple(values))
        for op in ("==", "!=", "<=", ">=", "<", ">"):
            if self.peek(op):
                self.pos += len(op)
                return segments, Condition(column, op, self.value())
        raise self.error("expected a comparison operator")

    def duration(self) -> dt.timedelta:
        # "m" is still read as minutes, the spelling of earlier names.
        match = re.compile(r"(\d+(\.\d+)?)(min|[dhms])").match(self.text, self.pos)
        if match is None:
            raise self.error("expected a duration such as 30d")
        self.pos = match.end()
        size = {"d": 86_400, "h": 3_600, "min": 60, "m": 60, "s": 1}[match.group(3)]
        return dt.timedelta(seconds=float(match.group(1)) * size)

    def resolve(
        self,
        segments: list[tuple[str, str]],
        start: str | None = None,
        *,
        lookup: bool = False,
    ) -> Path:
        """Hops of ``segments`` from ``start`` (default: the entity).

        A ``lookup`` follows only many-to-one hops.
        """
        current = self.entity if start is None else start
        hops: list[Hop] = []
        for kind, value in segments:
            if kind.startswith("relationship"):
                rel = self.schema.relationship(value)
                direction = kind.partition(":")[2]
                if lookup:
                    direction = direction or "to_one"
                    if direction == "to_many" or rel.child_table != current:
                        raise SchemaError(
                            "A condition lookup only follows many-to-one "
                            f"relationships; {value!r} is not one from {current!r}."
                        )
                elif not direction:
                    direction = (
                        "to_many"
                        if rel.parent_table == current and rel.child_table != current
                        else "to_one"
                    )
                hop = make_hop(self.schema, current, value, direction)
            else:
                candidates = (
                    []
                    if lookup
                    else [
                        make_hop(self.schema, current, r.key, "to_many")
                        for r in self.schema.relationships
                        if r.parent_table == current and r.child_table == value
                    ]
                )
                candidates += [
                    make_hop(self.schema, current, r.key, "to_one")
                    for r in self.schema.relationships
                    if r.child_table == current and r.parent_table == value
                ]
                if (
                    lookup
                    and not candidates
                    and any(
                        r.child_table == value for r in self.schema.children_of(current)
                    )
                ):
                    raise SchemaError(
                        "A condition lookup only follows many-to-one relationships; "
                        f"from {current!r} to {value!r} is one-to-many."
                    )
                if not candidates:
                    raise SchemaError(
                        f"No relationship leads from table {current!r} to {value!r}."
                    )
                if len(candidates) > 1:
                    names = sorted(c.relationship for c in candidates)
                    raise SchemaError(
                        f"Several relationships lead from {current!r} to {value!r}; "
                        f"write the segment as <relationship>: {names}."
                    )
                hop = candidates[0]
            hops.append(hop)
            current = hop.target
        return Path(tuple(hops))

    def parse(self) -> Expression:
        start = self.pos
        if not self.peek("`") and not self.peek("<"):
            match = re.compile(r"([a-z_][a-z0-9_]*)\(").match(self.text, self.pos)
            if match is not None:
                self.pos = match.end()
                return self.aggregate(match.group(1))
        self.pos = start
        segments = self.segments()
        if self.pos != len(self.text):
            raise self.error("unexpected text")
        kind, column = segments[-1]
        if kind != "name":
            raise self.error("an attribute must end with a column name")
        return Attribute(self.resolve(segments[:-1]), column)

    def aggregate(self, primitive_name: str) -> Aggregate:
        primitive = get_primitive(primitive_name)
        segments = self.segments()
        column: str | None = None
        if primitive.takes_column:
            kind, column = segments.pop()
            if kind != "name" or not segments:
                raise self.error(f"{primitive_name} needs a path and a column")
        where: list[tuple[list[tuple[str, str]], Condition]] = []
        if self.peek("["):
            self.pos += 1
            where.append(self.condition())
            self.skip_spaces()
            while self.peek("&"):
                self.pos += 1
                where.append(self.condition())
                self.skip_spaces()
            self.expect("]")
        window = None
        if self.peek("|"):
            self.pos += 1
            window = Window(self.duration())
        params = []
        while self.peek(","):
            self.pos += 1
            self.skip_spaces()
            key = self.name()
            self.expect("=")
            params.append((key, self.value()))
        self.expect(")")
        if self.pos != len(self.text):
            raise self.error("unexpected text after the expression")
        path = self.resolve(segments)
        table = path.last_table(self.entity)
        conditions = tuple(
            Condition(
                c.column,
                c.op,
                c.value,
                self.resolve(lookup, table, lookup=True) if lookup else Path(),
            )
            for lookup, c in where
        )
        return Aggregate(
            primitive_name,
            path,
            column,
            conditions,
            window,
            tuple(params),
        )


def parse(name: str, schema: Schema, *, entity: str) -> Expression:
    """Read an expression from its canonical name.

    Parameters
    ----------
    name : str
        Canonical name, such as ``"count(orders[type == 'express'])"``.
    schema : Schema
        Schema the expression refers to.
    entity : str
        Table the samples belong to.

    Returns
    -------
    expression : Expression

    Raises
    ------
    ValueError
        If the text does not follow the grammar; the message gives the position.
    SchemaError
        If a table, column or relationship does not exist.
    """
    from sklink.expressions._validate import validate_expression

    schema.table(entity)
    expression = _Parser(name, schema, entity).parse()
    # A name only refers to the schema; whether an estimator runs in temporal
    # mode is checked by the estimator. Windows and time primitives still need a
    # time column on the table they read.
    validate_expression(expression, schema, entity, temporal=True)
    return expression
