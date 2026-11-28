"""Deterministic enumeration of paths and default expressions from a schema."""

from collections.abc import Sequence

from sklink.database import Schema
from sklink.expressions._ast import Aggregate, Attribute, Expression, Path
from sklink.expressions._naming import make_hop
from sklink.primitives import default_primitives, get_primitive

__all__ = ["enumerate_expressions", "enumerate_lookups", "enumerate_paths"]


def enumerate_paths(
    schema: Schema,
    *,
    entity: str,
    max_relationship_depth: int,
    allow_reverse_paths: bool = False,
) -> list[Path]:
    """List every path from ``entity`` allowed by the visibility rules.

    By default a path goes down one-to-many relationships first and then only up
    many-to-one relationships: it never returns to the entity table and never
    goes down again after going up. This keeps a sample from reading rows of
    other entities through a shared table (for example, the other customers who
    bought the same product). ``allow_reverse_paths=True`` lifts the rule except
    for immediately walking back the relationship just followed.

    The result is ordered by depth, then canonical spelling, and includes the
    empty path.
    """
    if max_relationship_depth < 0:
        raise ValueError(
            f"max_relationship_depth must be >= 0, got {max_relationship_depth}."
        )
    schema.table(entity)
    paths: list[Path] = [Path()]
    frontier: list[tuple[Path, str, bool]] = [(Path(), entity, False)]
    for _ in range(max_relationship_depth):
        new_frontier: list[tuple[Path, str, bool]] = []
        for path, current, went_up in frontier:
            last = path.hops[-1] if path.hops else None
            options: list[tuple[str, str]] = []
            if allow_reverse_paths or not went_up:
                options += [(r.key, "to_many") for r in schema.children_of(current)]
            options += [(r.key, "to_one") for r in schema.parents_of(current)]
            for relationship, direction in options:
                if (
                    last is not None
                    and last.relationship == relationship
                    and last.direction != direction
                ):
                    continue
                hop = make_hop(schema, current, relationship, direction)
                if hop.target == entity and not allow_reverse_paths:
                    continue
                new_path = Path((*path.hops, hop))
                paths.append(new_path)
                new_frontier.append(
                    (new_path, hop.target, went_up or direction == "to_one")
                )
        frontier = new_frontier
    from sklink.expressions._naming import _format_path

    return sorted(paths, key=lambda p: (p.depth, ".".join(_format_path(p))))


def enumerate_lookups(
    schema: Schema,
    path: Path,
    *,
    entity: str,
    max_relationship_depth: int,
    max_lookup_depth: int,
    allow_reverse_paths: bool = False,
) -> list[Path]:
    """List the lookups that conditions on the rows of ``path`` may follow.

    A lookup is a chain of one to ``max_lookup_depth`` many-to-one hops from
    the last table of ``path``, such as from an order line to its product. It
    reaches at most one row per row, so it never adds rows to an aggregate and
    does not count as a hop of ``max_relationship_depth``.

    Lookups continue a path where ``max_relationship_depth`` stops: only paths
    of exactly that depth get them. A shorter path reaches the same parent
    tables as a longer path with to_one hops, whose conditions are on its last
    table, so a lookup there would repeat a question that is already asked.
    As in :func:`enumerate_paths`, a lookup never walks back the relationship
    the path just followed down (the row it came from) and, unless
    ``allow_reverse_paths=True``, never reaches the entity table, whose other
    rows are other samples.

    Returns
    -------
    lookups : list of Path
        Non-empty to_one paths relative to the last table of ``path``, ordered
        by depth, then canonical spelling. Empty for a path without a
        one-to-many hop or shorter than ``max_relationship_depth``.
    """
    if max_lookup_depth < 0:
        raise ValueError(f"max_lookup_depth must be >= 0, got {max_lookup_depth}.")
    if path.is_to_one or path.depth < max_relationship_depth:
        return []
    from sklink.expressions._naming import _format_path

    last = path.hops[-1]
    out: list[Path] = []
    frontier: list[Path] = [Path()]
    for _ in range(max_lookup_depth):
        new_frontier: list[Path] = []
        for lookup in frontier:
            current = lookup.last_table(path.last_table(entity))
            for rel in schema.parents_of(current):
                if (
                    not lookup.hops
                    and last.direction == "to_many"
                    and rel.key == last.relationship
                ):
                    continue
                hop = make_hop(schema, current, rel.key, "to_one")
                if hop.target == entity and not allow_reverse_paths:
                    continue
                extended = Path((*lookup.hops, hop))
                out.append(extended)
                new_frontier.append(extended)
        frontier = new_frontier
    return sorted(out, key=lambda p: (p.depth, ".".join(_format_path(p))))


def _primitive_names(
    primitives: str | Sequence[str], input_type: str, temporal: bool
) -> list[str]:
    if isinstance(primitives, str):
        if primitives != "default":
            raise ValueError(
                f"primitives must be 'default' or a list of names, got {primitives!r}."
            )
        names = list(default_primitives(input_type))
    else:
        names = []
        for name in primitives:
            primitive = get_primitive(name)
            accepts = "rows" if input_type == "rows" else input_type
            if (
                accepts in primitive.input_types
                and not primitive.needs_where
                and not primitive.params
            ):
                names.append(name)
    return [n for n in names if temporal or not get_primitive(n).requires_time]


def enumerate_expressions(
    schema: Schema,
    *,
    entity: str,
    max_relationship_depth: int,
    primitives: str | Sequence[str] = "default",
    allow_reverse_paths: bool = False,
    temporal: bool = False,
    max_lookup_depth: int = 0,
) -> list[Expression]:
    """List the default unconditioned expressions for an entity.

    Attributes come from the entity table and from tables reached with
    many-to-one hops; aggregates from every path with a one-to-many hop, with the
    primitives that match each column's semantic type. Primitives that require
    time are used only with ``temporal=True`` and on tables with a time column.

    With ``max_lookup_depth > 0``, the columns of the tables that the rows of
    the longest paths look up (see :func:`enumerate_lookups`) are aggregated
    too, such as ``mean(orders.order_items.products.price)`` at
    ``max_relationship_depth=2``: a lookup reaches one row per row, so it does
    not count as a relationship hop. Primitives that require time are not used
    on them. Expressions with
    conditions on category values are added by estimators, because they depend
    on vocabularies learned from training data.

    Returns
    -------
    expressions : list of Expression
        Ordered by path depth, then canonical name. Deterministic.
    """
    if max_lookup_depth < 0:
        raise ValueError(f"max_lookup_depth must be >= 0, got {max_lookup_depth}.")
    out: list[Expression] = []
    for path in enumerate_paths(
        schema,
        entity=entity,
        max_relationship_depth=max_relationship_depth,
        allow_reverse_paths=allow_reverse_paths,
    ):
        table = schema.table(path.last_table(entity))
        if path.is_to_one:
            out.extend(Attribute(path, c.name) for c in table.feature_columns())
            continue
        # Primitives that require time read the time column of the table.
        timed = temporal and table.time_column is not None
        if path.hops[-1].direction == "to_many":
            # A many-to-one hop at the end does not change which rows are counted.
            out.extend(
                Aggregate(n, path) for n in _primitive_names(primitives, "rows", timed)
            )
        for column in table.feature_columns():
            if column.semantic_type == "datetime" and not timed:
                continue
            for name in _primitive_names(primitives, column.semantic_type, timed):
                out.append(Aggregate(name, path, column.name))
        arrived_by = path.hops[-1].relationship
        for rel in schema.parents_of(table.name):
            if rel.key == arrived_by or len(rel.child_columns) != 1:
                continue
            if rel.child_columns[0] in table.excluded:
                continue
            for name in _primitive_names(primitives, "id", timed):
                out.append(Aggregate(name, path, rel.child_columns[0]))
        if max_lookup_depth > 0:
            for lookup in enumerate_lookups(
                schema,
                path,
                entity=entity,
                max_relationship_depth=max_relationship_depth,
                max_lookup_depth=max_lookup_depth,
                allow_reverse_paths=allow_reverse_paths,
            ):
                extended = Path((*path.hops, *lookup.hops))
                target = schema.table(lookup.last_table(table.name))
                for column in target.feature_columns():
                    if column.semantic_type == "datetime":
                        continue
                    for name in _primitive_names(
                        primitives, column.semantic_type, False
                    ):
                        out.append(Aggregate(name, extended, column.name))
    unique = {e.name: e for e in out}
    return sorted(unique.values(), key=lambda e: (e.path.depth, e.name))
