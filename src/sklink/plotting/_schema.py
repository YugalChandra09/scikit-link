"""Draw the tables, keys and relationships given to a model."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sklink.plotting._common import label
from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import (
    MONO_ADVANCE,
    count,
    curve,
    esc,
    fmt,
    percent,
    tag,
    text_width,
    truncate,
)
from sklink.plotting._theme import N_CLASS_COLORS

__all__ = ["SchemaDisplay"]

_HEAD = 40.0
_ROW = 19.0
_GAP_X = 92.0
_GAP_Y = 26.0
_MARGIN = 8.0
_TOP = 22.0
_TARGET = 56.0
_MAX_ROWS = 14
_FAN_W = 240.0
_FAN_H = 92.0
_FAN_GAP = 28.0
#: Width of one character of the ``lbl`` labels (11 px monospace).
_LBL_CHAR = 11 * MONO_ADVANCE
_TAGS = {
    "numeric": "num",
    "categorical": "cat",
    "datetime": "datetime",
    "boolean": "bool",
    "id": "id",
    "text": "text",
}

_SVG_CSS = (
    "{s} .fan{{fill:var(--pattern-soft)}}"
    "{s} .fantitle{{font-size:12px;font-weight:600;fill:var(--ink)}}"
    "{s} .fan.none{{fill:var(--muted)}}"
    "{s} .tbl{{fill:var(--paper);stroke:var(--ink);stroke-width:1.25}}"
    "{s} .tbl.entity{{stroke-width:2.25}}"
    "{s} .name{{font-size:13px;font-weight:600;fill:var(--ink)}}"
    "{s} .col{{font-size:11.5px;fill:var(--text)}}"
    "{s} .col.key{{fill:var(--ink)}}"
    "{s} .col.used{{fill:var(--pattern)}}"
    "{s} .tag{{font-size:10px;fill:var(--muted)}}"
    "{s} .tag.key{{fill:var(--ink);font-weight:600}}"
    "{s} .usedot{{fill:var(--pattern)}}"
    "{s} .link{{fill:none;stroke:var(--muted);stroke-width:1.25;stroke-dasharray:5 4}}"
    "{s} .link.used{{stroke:var(--pattern);stroke-width:2;stroke-dasharray:none}}"
    "{s} .card-of{{font-size:10px;fill:var(--muted)}}"
    "{s} .kick{{font-size:10px;letter-spacing:.08em;fill:var(--ink);font-weight:600}}"
)


@dataclass
class _Table:
    name: str
    rows: list[tuple[str, str, bool, bool]]  # name, tag, is key, is used
    more: int
    n_rows: int | None
    column: int = 0
    x: float = 0.0
    y: float = 0.0
    height: float = 0.0
    used: bool = False
    row_of: dict[str, int] = field(default_factory=dict)


class SchemaDisplay(Display):
    """Tables, keys and relationships of a database, as given to a model.

    Each table is a card with its columns, their semantic types and the
    primary (``PK``) and foreign (``FK``) keys. Relationships link a foreign
    key to the key it references, with ``n`` on the side of the many rows.
    The entity, the table of the samples, comes first and carries the target
    when it is known. For a fitted model, the columns and relationships that
    its expressions read are drawn in eucalyptus.

    ``Database`` objects show this figure in notebooks.

    Parameters
    ----------
    schema : dict
        Output of :meth:`sklink.Schema.to_dict`, or the ``"schema"`` of
        :func:`sklink.inspection.export_dict`.
    n_rows : dict of str to int or None, default=None
        Number of rows of each table.
    entity : str or None, default=None
        Table of the samples, drawn first.
    target : dict or None, default=None
        Summary of the target: ``{"task": "classification", "classes": [...],
        "counts": [...]}`` or ``{"task": "regression", "n": ..., "min": ...,
        "mean": ..., "max": ...}``. ``"counts"`` and the statistics are
        optional.
    used_columns : list of str or None, default=None
        Columns read by a model, as ``"table.column"``; ``"table.*"`` marks a
        table whose rows are counted.
    used_relationships : list of str or None, default=None
        Names of the relationships followed by a model.
    statistics : dict of str to dict or None, default=None
        Fan-out of each relationship, by name: the ``"statistics"`` of
        ``Database.describe(statistics=True)``. Each relationship then gets a
        histogram of the number of child rows per parent row.

    Raises
    ------
    ValueError
        If ``schema`` is not the output of :meth:`sklink.Schema.to_dict`,
        ``entity`` is not one of its tables, or ``target`` is malformed.

    See Also
    --------
    sklink.inspection.describe_expressions : What each expression reads.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.plotting import SchemaDisplay
    >>> shop = load_shop()
    >>> display = SchemaDisplay.from_database(shop.database, entity="customers")
    >>> display
    <SchemaDisplay: 4 tables, 3 relationships>
    """

    _kind = "schema"

    def __init__(
        self,
        schema: Mapping[str, Any],
        *,
        n_rows: Mapping[str, int] | None = None,
        entity: str | None = None,
        target: Mapping[str, Any] | None = None,
        used_columns: Sequence[str] | None = None,
        used_relationships: Sequence[str] | None = None,
        statistics: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if "tables" not in schema or "relationships" not in schema:
            raise ValueError(
                "schema must be the output of Schema.to_dict, with 'tables' and "
                "'relationships'."
            )
        names = [t["name"] for t in schema["tables"]]
        if entity is not None and entity not in names:
            raise ValueError(f"entity {entity!r} is not a table of the schema.")
        if target is not None and target.get("task") not in (
            "classification",
            "regression",
        ):
            raise ValueError(
                "target['task'] must be 'classification' or 'regression', got "
                f"{target.get('task')!r}."
            )
        if target is not None and target.get("counts") is not None:
            n_classes = len(target.get("classes") or [])
            if len(target["counts"]) != n_classes:
                raise ValueError(
                    f"target['counts'] has {len(target['counts'])} entries and "
                    f"target['classes'] {n_classes}; give one count per class."
                )
        self.schema = dict(schema)
        self.n_rows = None if n_rows is None else {k: int(v) for k, v in n_rows.items()}
        self.entity = entity
        self.target = None if target is None else dict(target)
        self.used_columns = None if used_columns is None else list(used_columns)
        self.used_relationships = (
            None if used_relationships is None else list(used_relationships)
        )
        known = {r["name"] for r in schema["relationships"]}
        unknown = sorted(set(statistics or {}) - known)
        if unknown:
            raise ValueError(
                f"statistics names {unknown[0]!r}, which is not a relationship of "
                "the schema."
            )
        self.statistics = (
            None if statistics is None else {k: dict(v) for k, v in statistics.items()}
        )

    @classmethod
    def from_database(
        cls, database: Any, *, entity: str | None = None, y: Any = None
    ) -> "SchemaDisplay":
        """Draw a database.

        Parameters
        ----------
        database : Database
            Database to draw.
        entity : str or None, default=None
            Table of the samples, drawn first.
        y : array-like of shape (n_samples,) or None, default=None
            Target, summarized on the entity: class counts, or minimum, mean and
            maximum when it holds non-integer numbers.

        Returns
        -------
        display : SchemaDisplay

        Raises
        ------
        TypeError
            If ``database`` is not a :class:`sklink.Database`.
        ValueError
            If ``entity`` is not a table of ``database`` or ``y`` is not
            one-dimensional.
        """
        from sklink.database import Database

        if not isinstance(database, Database):
            raise TypeError(
                "SchemaDisplay.from_database expects a sklink.Database, got "
                f"{type(database).__name__}. For a fitted model, use "
                "SchemaDisplay.from_estimator."
            )
        n_rows, statistics = _describe(database)
        target = None if y is None else _summarize(y)
        return cls(
            database.schema.to_dict(),
            n_rows=n_rows,
            entity=entity,
            target=target,
            statistics=statistics,
        )

    @classmethod
    def from_estimator(cls, estimator: Any, y: Any = None) -> "SchemaDisplay":
        """Draw the database of a fitted model and what its expressions read.

        Parameters
        ----------
        estimator : relational tree, forest or featurizer
            A fitted estimator, a :class:`~sklearn.pipeline.Pipeline` ending
            with one or holding one featurizer in front of a scikit-learn
            model, or a fitted search whose ``best_estimator_`` is one of
            them. A detached model works, without row counts.
        y : array-like of shape (n_samples,) or None, default=None
            Target used to summarize the classes or values. By default, a tree
            summarizes its training samples, a forest shows its classes (or
            that it is a regressor) and a featurizer shows no target.

        Returns
        -------
        display : SchemaDisplay

        Raises
        ------
        TypeError
            If ``estimator`` is not a relational featurizer, tree or forest.
        sklearn.exceptions.NotFittedError
            If it is not fitted.
        """
        from sklink.database import Database
        from sklink.feature_extraction import RelationalFeaturizer
        from sklink.inspection import describe_expressions, export_dict
        from sklink.inspection._common import MODELS, TREES, resolve

        model, _ = resolve(estimator, (RelationalFeaturizer, *MODELS), "SchemaDisplay")
        database = model.database
        n_rows, statistics = None, None
        if isinstance(database, Database):
            n_rows, statistics = _describe(database)
        entity = model.entity
        used_columns, used_relationships = [], []
        for entry in describe_expressions(model):
            if entry["kind"] == "sample_feature":
                continue
            table = entry["table"]
            columns = [f"{table}.{entry['column']}"] if entry["column"] else []
            columns += [f"{c['table']}.{c['column']}" for c in entry["conditions"]]
            used_columns += columns or [f"{table}.*"]
            used_relationships += entry["path"]
            for condition in entry["conditions"]:
                used_relationships += condition["lookup"]
        target = None if y is None else _summarize(y)
        if target is None and isinstance(model, TREES):
            root = export_dict(model)["nodes"][0]
            n = float(root["weighted_n_samples"])
            if getattr(model, "classes_", None) is not None and hasattr(
                model, "n_classes_"
            ):
                target = {
                    "task": "classification",
                    "classes": [_jsonable(c) for c in model.classes_],
                    "counts": [float(v) * n for v in root["value"]],
                }
            else:
                target = {"task": "regression", "n": n, "mean": float(root["value"][0])}
        elif target is None and hasattr(model, "classes_"):
            target = {
                "task": "classification",
                "classes": [_jsonable(c) for c in model.classes_],
            }
        elif target is None and hasattr(model, "n_outputs_"):
            target = {"task": "regression"}
        return cls(
            database.schema.to_dict(),
            n_rows=n_rows,
            entity=entity,
            target=target,
            used_columns=sorted(set(used_columns)),
            used_relationships=sorted(set(used_relationships)),
            statistics=statistics,
        )

    def _view(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "n_rows": self.n_rows,
            "entity": self.entity,
            "target": self.target,
            "used_columns": self.used_columns,
            "used_relationships": self.used_relationships,
            "statistics": self.statistics,
        }

    def _summary(self) -> str:
        return (
            f"{len(self.schema['tables'])} tables, "
            f"{len(self.schema['relationships'])} relationships"
        )

    # -- layout -----------------------------------------------------------------
    def _starts(self) -> list[str]:
        """Return the tables to lay out from, in order of preference.

        The entity comes first. Then come the tables that reference no other
        table (customers rather than orders, a relationship of a table to
        itself aside), the most connected first, and then every other table,
        so that each connected group of tables gets a start.
        """
        names = [t["name"] for t in self.schema["tables"]]
        degree = dict.fromkeys(names, 0)
        children = set()
        for r in self.schema["relationships"]:
            degree[r["child_table"]] += 1
            degree[r["parent_table"]] += 1
            if r["child_table"] != r["parent_table"]:
                children.add(r["child_table"])
        roots = sorted(
            (name for name in names if name not in children),
            key=lambda name: -degree[name],
        )
        starts = [] if self.entity is None else [self.entity]
        return starts + roots + names

    def _tables(self) -> dict[str, _Table]:
        relationships = self.schema["relationships"]
        foreign: dict[str, set[str]] = {}
        for r in relationships:
            foreign.setdefault(r["child_table"], set()).update(r["child_columns"])
        used = set(self.used_columns or [])
        tables: dict[str, _Table] = {}
        for t in self.schema["tables"]:
            name = t["name"]
            primary = set(t.get("primary_key") or [])
            excluded = set(t.get("excluded") or [])
            rows = []
            for c in t["columns"]:
                column = c["name"]
                if column in primary:
                    kind = "PK"
                elif column in foreign.get(name, set()):
                    kind = "FK"
                elif column == t.get("time_column"):
                    kind = "time"
                elif column in excluded:
                    kind = "excl"
                else:
                    kind = _TAGS.get(c["semantic_type"], str(c["semantic_type"]))
                rows.append(
                    (column, kind, kind in ("PK", "FK"), f"{name}.{column}" in used)
                )
            rank = {"PK": 0, "FK": 1, "time": 2}
            rows.sort(key=lambda row: rank.get(row[1], 3 if row[3] else 4))
            more = max(0, len(rows) - _MAX_ROWS)
            if more:
                more += 1
                rows = rows[: _MAX_ROWS - 1]
            n = None if self.n_rows is None else self.n_rows.get(name)
            table = _Table(name, rows, more, n)
            table.used = f"{name}.*" in used
            table.row_of = {row[0]: i for i, row in enumerate(rows)}
            tables[name] = table
        return tables

    def _columns(self, tables: dict[str, _Table]) -> None:
        """Place each table in the column of its distance to the entity.

        Tables that no relationship connects to the entity are laid out the
        same way from a table of their own, in the columns that follow.
        """
        neighbours: dict[str, list[str]] = {name: [] for name in tables}
        for r in self.schema["relationships"]:
            neighbours[r["child_table"]].append(r["parent_table"])
            neighbours[r["parent_table"]].append(r["child_table"])
        distance: dict[str, int] = {}
        offset = 0
        for start in self._starts():
            if start in distance:
                continue
            distance[start] = offset
            queue = deque([start])
            while queue:
                current = queue.popleft()
                for other in neighbours[current]:
                    if other not in distance:
                        distance[other] = distance[current] + 1
                        queue.append(other)
            offset = max(distance.values()) + 1
        for name, table in tables.items():
            table.column = distance[name]

    def _figure(self, uid: str) -> Figure:
        tables = self._tables()
        self._columns(tables)
        width = 200.0
        for table in tables.values():
            rows_label = "" if table.n_rows is None else f"{count(table.n_rows)} rows"
            width = max(
                width, text_width(table.name, 13) + text_width(rows_label, 11) + 40
            )
            for column, kind, _, _ in table.rows:
                width = max(width, text_width(column, 11.5) + text_width(kind, 10) + 46)
        if self.target is not None and self.entity is not None:
            width = max(
                width,
                64 + text_width("binary classification", 10) + text_width("target", 10),
            )
        width = min(width, 320.0)
        for table in tables.values():
            table.height = (
                _HEAD + max(1, len(table.rows) + (1 if table.more else 0)) * _ROW + 8
            )
            if table.name == self.entity and self.target is not None:
                table.height += _TARGET
        by_column: dict[int, list[_Table]] = {}
        for table in tables.values():
            by_column.setdefault(table.column, []).append(table)
        heights = {
            c: sum(t.height for t in ts) + _GAP_Y * (len(ts) - 1)
            for c, ts in by_column.items()
        }
        total = max(heights.values(), default=0.0)
        for c, ts in by_column.items():
            y = _TOP + (total - heights[c]) / 2
            for table in ts:
                table.x = _MARGIN + c * (width + _GAP_X)
                table.y = y
                y += table.height + _GAP_Y
        used_relationships = set(self.used_relationships or [])
        links = [
            self._link(r, tables, width, r["name"] in used_relationships)
            for r in self.schema["relationships"]
        ]
        cards = [self._card(t, width) for t in tables.values()]
        n_columns = max(by_column, default=0) + 1
        figure_width = 2 * _MARGIN + n_columns * width + (n_columns - 1) * _GAP_X + 44
        fanouts, fanout_height = self._fanouts(_TOP + total + 28, figure_width)
        tools = ""
        if self.used_columns is not None:
            tools = (
                '<span class="skl-key"><i style="background:var(--pattern)"></i>'
                "read by the model</span>"
            )
        subtitle = (
            f"{len(tables)} tables · {len(self.schema['relationships'])} relationships"
        )
        if self.entity:
            subtitle += f" · entity {self.entity}"
        return Figure(
            width=figure_width,
            height=_TOP + total + _MARGIN + fanout_height,
            body=tag("g", None, *links) + tag("g", None, *cards) + fanouts,
            label=f"Schema with {len(tables)} tables",
            kicker="Relational database",
            title="What the model reads"
            if self.used_columns is not None
            else "Tables and relationships",
            subtitle=subtitle,
            svg_css=_SVG_CSS,
            tools=tools,
        )

    def _fanouts(self, top: float, width: float) -> tuple[str, float]:
        """Draw one histogram of children per parent for each relationship."""
        if not self.statistics:
            return "", 0.0
        relationships = [
            r for r in self.schema["relationships"] if r["name"] in self.statistics
        ]
        per_row = max(1, int((width - 2 * _MARGIN + _FAN_GAP) // (_FAN_W + _FAN_GAP)))
        panels = []
        for i, r in enumerate(relationships):
            x = _MARGIN + (i % per_row) * (_FAN_W + _FAN_GAP)
            y = top + 16 + (i // per_row) * (_FAN_H + _FAN_GAP)
            panels.append(self._fanout(r, self.statistics[r["name"]], x, y))
        rows = (len(relationships) + per_row - 1) // per_row
        heading = tag(
            "text",
            {"class_": "m kick", "x": _MARGIN, "y": top},
            "CHILD ROWS PER PARENT ROW",
        )
        return heading + "".join(panels), 16 + rows * (_FAN_H + _FAN_GAP)

    def _fanout(
        self, r: Mapping[str, Any], stats: Mapping[str, Any], x: float, y: float
    ) -> str:
        parent, child = r["parent_table"], r["child_table"]
        pairs = [(int(k), int(n)) for k, n in stats.get("children_per_parent") or []]
        capped = (
            bool(pairs)
            and stats.get("max") is not None
            and pairs[-1][0] < int(stats["max"])
        )
        title = f"{parent} → {child}"
        parts = [
            tag("title", None, esc(f"{r['name']}: {child} rows per {parent} row")),
            tag(
                "text",
                {"class_": "m fantitle", "x": x, "y": y + 12},
                esc(truncate(title, int(_FAN_W // (13 * 0.6)))),
            ),
        ]
        base = y + 58
        if pairs:
            low, high = pairs[0][0], pairs[-1][0]
            span = high - low + 1
            step = max(1, -(-span // 30))  # at most 30 bars
            bins: dict[int, int] = {}
            for k, n in pairs:
                bins[(k - low) // step] = bins.get((k - low) // step, 0) + n
            n_bins = (span + step - 1) // step
            tallest = max(bins.values())
            bar = _FAN_W / n_bins
            for b, n in bins.items():
                start = low + b * step
                end = min(high, start + step - 1)
                h = max(2.0, 32 * n / tallest)
                label = str(start) if start == end else f"{start} to {end}"
                if capped and end == high:
                    label = f"{high} or more" if start == end else f"{label} or more"
                parts.append(
                    tag(
                        "rect",
                        {
                            "class_": "fan none" if start == 0 else "fan",
                            "x": round(x + b * bar + 0.5, 1),
                            "y": round(base - h, 1),
                            "width": round(max(1.0, bar - 1.5), 1),
                            "height": round(h, 1),
                            "rx": 1.5,
                        },
                        tag(
                            "title",
                            None,
                            esc(f"{label} {child} rows: {count(n)} {parent} rows"),
                        ),
                    )
                )
            parts.append(
                tag(
                    "line",
                    {
                        "class_": "rule",
                        "x1": x,
                        "x2": x + _FAN_W,
                        "y1": base + 0.5,
                        "y2": base + 0.5,
                    },
                )
            )
            parts.append(
                tag("text", {"class_": "lbl", "x": x, "y": base + 13}, str(low))
            )
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": x + _FAN_W,
                        "y": base + 13,
                        "text_anchor": "end",
                    },
                    f"{high}{'+' if capped else ''}",
                )
            )
        notes = []
        if stats.get("mean") is not None:
            notes.append(f"mean {fmt(stats['mean'])}")
        if stats.get("max") is not None:
            notes.append(f"max {count(stats['max'])}")
        if stats.get("n_parents_without_children"):
            notes.append(f"{count(stats['n_parents_without_children'])} with none")
        if stats.get("n_orphans"):
            notes.append(f"{count(stats['n_orphans'])} orphans")
        parts.append(
            tag(
                "text",
                {"class_": "lbl", "x": x, "y": base + 28},
                esc(truncate(" · ".join(notes) or "no rows", int(_FAN_W // _LBL_CHAR))),
            )
        )
        return tag("g", None, *parts)

    def _anchor(
        self, table: _Table, column: str, side: str, width: float
    ) -> tuple[float, float]:
        row = table.row_of.get(column)
        y = table.y + 20 if row is None else table.y + _HEAD + row * _ROW + _ROW / 2 - 3
        return (table.x + width if side == "right" else table.x), y

    def _link(
        self, r: Mapping[str, Any], tables: dict[str, _Table], width: float, used: bool
    ) -> str:
        child, parent = tables[r["child_table"]], tables[r["parent_table"]]
        if child.column == parent.column:
            (x1, y1) = self._anchor(parent, r["parent_columns"][0], "right", width)
            (x2, y2) = self._anchor(child, r["child_columns"][0], "right", width)
            bend = x1 + 36
            d = f"M{x1:.1f} {y1:.1f}C{bend:.1f} {y1:.1f} {bend:.1f} {y2:.1f} "
            d += f"{x2:.1f} {y2:.1f}"
            ends = ((x1 + 6, y1 - 5, "start"), (x2 + 6, y2 - 5, "start"))
        else:
            forward = child.column > parent.column
            x1, y1 = self._anchor(
                parent, r["parent_columns"][0], "right" if forward else "left", width
            )
            x2, y2 = self._anchor(
                child, r["child_columns"][0], "left" if forward else "right", width
            )
            d = curve(x1, y1, x2, y2)
            ends = (
                (x1 + (6 if forward else -6), y1 - 5, "start" if forward else "end"),
                (x2 + (-6 if forward else 6), y2 - 5, "end" if forward else "start"),
            )
        parts = [
            tag(
                "title",
                None,
                esc(f"{r['name']}: each {r['parent_table']} row has ")
                + esc(f"n {r['child_table']} rows"),
            ),
            tag("path", {"class_": "link used" if used else "link", "d": d}),
        ]
        for (x, y, anchor), text in zip(ends, ("1", "n"), strict=True):
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(x, 1),
                        "y": round(y, 1),
                        "text_anchor": anchor,
                    },
                    text,
                )
            )
        return tag("g", None, *parts)

    def _card(self, table: _Table, width: float) -> str:
        x, y = table.x, table.y
        entity = table.name == self.entity
        name_room = int(
            (
                width
                - 24
                - (
                    text_width(f"{count(table.n_rows)} rows", 11) + 10
                    if table.n_rows is not None
                    else 0
                )
            )
            // (13 * MONO_ADVANCE)
        )
        parts = [
            tag(
                "title",
                None,
                esc(
                    f"{table.name}"
                    + ("" if table.n_rows is None else f": {count(table.n_rows)} rows")
                ),
            ),
            tag(
                "rect",
                {
                    "class_": "tbl entity" if entity else "tbl",
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": table.height,
                    "rx": 10,
                },
            ),
            tag(
                "line",
                {
                    "class_": "rule",
                    "x1": x,
                    "x2": x + width,
                    "y1": y + _HEAD - 8,
                    "y2": y + _HEAD - 8,
                },
            ),
            tag(
                "text",
                {"class_": "m name", "x": x + 12, "y": y + 22},
                esc(truncate(table.name, name_room)),
            ),
        ]
        if table.used:
            parts.append(
                tag(
                    "circle",
                    {"class_": "usedot", "cx": x + width - 7, "cy": y + 7, "r": 3},
                )
            )
        if table.n_rows is not None:
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": x + width - 12,
                        "y": y + 22,
                        "text_anchor": "end",
                    },
                    f"{count(table.n_rows)} rows",
                )
            )
        if entity:
            parts.append(
                tag("text", {"class_": "m kick", "x": x + 2, "y": y - 8}, "ENTITY")
            )
        for i, (column, kind, key, used) in enumerate(table.rows):
            cy = y + _HEAD + i * _ROW + 6
            room = int((width - 34 - text_width(kind, 10)) // (11.5 * MONO_ADVANCE))
            classes = "m col" + (" key" if key else "") + (" used" if used else "")
            if used:
                parts.append(
                    tag(
                        "circle",
                        {"class_": "usedot", "cx": x + 6, "cy": cy - 4, "r": 2.5},
                    )
                )
            parts.append(
                tag(
                    "text",
                    {"class_": classes, "x": x + 12, "y": cy},
                    esc(truncate(column, room)),
                )
            )
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "m tag key" if key else "m tag",
                        "x": x + width - 12,
                        "y": cy,
                        "text_anchor": "end",
                    },
                    esc(kind),
                )
            )
        if table.more:
            cy = y + _HEAD + len(table.rows) * _ROW + 6
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": x + 12, "y": cy},
                    f"+ {table.more} more columns",
                )
            )
        if entity and self.target is not None:
            parts.append(self._target(x, y + table.height - _TARGET, width))
        return tag("g", None, *parts)

    def _target(self, x: float, y: float, width: float) -> str:
        target = self.target or {}
        task = target["task"]
        classes = target.get("classes") or []
        kind = (
            (
                "binary classification"
                if len(classes) == 2
                else f"{len(classes)} classes"
            )
            if task == "classification"
            else "regression"
        )
        parts = [
            tag(
                "line",
                {
                    "class_": "rule",
                    "x1": x + 12,
                    "x2": x + width - 12,
                    "y1": y,
                    "y2": y,
                    "stroke_dasharray": "3 3",
                },
            ),
            tag(
                "text",
                {"class_": "m name", "x": x + 12, "y": y + 18},
                "y",
            ),
            tag("text", {"class_": "m tag", "x": x + 28, "y": y + 18}, esc(kind)),
            tag(
                "text",
                {
                    "class_": "m tag key",
                    "x": x + width - 12,
                    "y": y + 18,
                    "text_anchor": "end",
                },
                "target",
            ),
        ]
        inner = width - 24
        if task == "classification" and target.get("counts"):
            counts = [float(c) for c in target["counts"]]
            total = sum(counts) or 1.0
            cursor = x + 12
            for k, c in enumerate(counts):
                w = max(1.0, (inner - 2 * (len(counts) - 1)) * c / total)
                parts.append(
                    tag(
                        "rect",
                        {
                            "class_": f"c{k % N_CLASS_COLORS}",
                            "x": round(cursor, 1),
                            "y": y + 26,
                            "width": round(w, 1),
                            "height": 6,
                            "rx": 2,
                        },
                    )
                )
                cursor += w + 2
            text = " · ".join(
                f"{label(cl)}: {percent(c / total)}"
                for cl, c in zip(classes, counts, strict=True)
            )
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": x + 12, "y": y + 46},
                    esc(truncate(text, int(inner // _LBL_CHAR))),
                )
            )
        elif task == "classification":
            text = "classes " + ", ".join(label(c) for c in classes)
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": x + 12, "y": y + 38},
                    esc(truncate(text, int(inner // _LBL_CHAR))),
                )
            )
        elif "mean" in target:
            stats = [
                f"{k} {fmt(target[k])}" for k in ("min", "mean", "max") if k in target
            ]
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": x + 12, "y": y + 38},
                    esc(truncate(" · ".join(stats), int(inner // _LBL_CHAR))),
                )
            )
        return tag("g", None, *parts)

    def to_text(self) -> str:
        """Return the tables, their columns and the relationships as text.

        Returns
        -------
        text : str
        """
        tables = self._tables()
        self._columns(tables)
        lines = []
        for table in sorted(tables.values(), key=lambda t: t.column):
            notes = []
            if table.name == self.entity:
                notes.append("entity")
            if table.n_rows is not None:
                notes.append(f"{count(table.n_rows)} rows")
            lines.append(table.name + (f" ({', '.join(notes)})" if notes else ""))
            for column, kind, _, used in table.rows:
                lines.append(
                    f"    {column}  {kind}{'  read by the model' if used else ''}"
                )
            if table.more:
                lines.append(f"    + {table.more} more columns")
            if table.name == self.entity and self.target is not None:
                lines.append(f"    y  target, {self.target['task']}")
        if self.schema["relationships"]:
            lines.append("relationships")
            for r in self.schema["relationships"]:
                child = ", ".join(r["child_columns"])
                parent = ", ".join(r["parent_columns"])
                line = (
                    f"    {r['child_table']}.{child} -> "
                    f"{r['parent_table']}.{parent} (n to 1)"
                )
                stats = (self.statistics or {}).get(r["name"])
                if stats and stats.get("mean") is not None:
                    line += (
                        f", {fmt(stats['mean'])} children per parent on average, "
                        f"at most {count(stats['max'])}"
                    )
                lines.append(line)
        return "\n".join(lines)


def _describe(database: Any) -> tuple[dict[str, int], dict[str, Any]]:
    """Return the row counts of the tables and the fan-out of the relationships."""
    description = database.describe(statistics=True)
    n_rows = {name: t["n_rows"] for name, t in description["tables"].items()}
    statistics = {r["name"]: r["statistics"] for r in description["relationships"]}
    return n_rows, statistics


def _jsonable(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _summarize(y: Any) -> dict[str, Any]:
    values = np.asarray(y)
    if values.ndim != 1:
        raise ValueError(f"y must be one-dimensional, got shape {values.shape}.")
    if values.dtype.kind == "f":
        finite = values[np.isfinite(values)]
        if finite.size and not np.all(finite == np.round(finite)):
            return {
                "task": "regression",
                "n": int(finite.size),
                "min": float(finite.min()),
                "mean": float(finite.mean()),
                "max": float(finite.max()),
            }
    classes, counts = np.unique(values, return_counts=True)
    return {
        "task": "classification",
        "classes": [_jsonable(c) for c in classes],
        "counts": [int(c) for c in counts],
    }
