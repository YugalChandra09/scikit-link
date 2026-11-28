"""Draw how importance flows from tables to columns to primitives."""

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sklink.plotting._display import Display, Figure, key
from sklink.plotting._svg import curve, esc, percent, tag, text_width, truncate

__all__ = ["ImportanceDisplay"]

_WIDTH = 900.0
_NODE = 10.0
_PAD = 14.0
_TOP = 28.0
_LABEL = 11.5
_LABEL_CHARS = 34
#: Table of the columns of ``X``, as in ``aggregate_importances``.
_POPULATION = "X"
_OTHER = "other columns"
_STAGES = ("table", "column", "primitive")

_SVG_CSS = (
    "{s} .flow{{fill:none;stroke:var(--pattern);stroke-opacity:.24}}"
    "{s}.focus .flow{{stroke-opacity:.06}}"
    "{s}.focus .flow.on{{stroke-opacity:.6}}"
    "{s} .n-table rect{{fill:var(--ink)}}"
    "{s} .n-column rect{{fill:var(--pattern)}}"
    "{s} .n-primitive rect{{fill:var(--muted)}}"
    "{s} [data-key]{{cursor:default;outline:none}}"
    "{s} [data-key]:focus-visible rect{{stroke:var(--sample);stroke-width:2}}"
    "{s} .name{{font-size:11.5px;fill:var(--ink)}}"
    "{s} .stage{{font-size:10.5px;letter-spacing:.08em;fill:var(--muted)}}"
)


@dataclass
class _Node:
    key: str
    stage: int
    value: float
    x: float = 0.0
    y: float = 0.0
    height: float = 0.0
    out: float = 0.0
    into: float = 0.0


class ImportanceDisplay(Display):
    """How the importance of a model flows from tables to columns to primitives.

    The three stages show the same total split three ways, as
    :func:`~sklink.inspection.aggregate_importances` splits it with
    ``by="table"``, ``by="column"`` and ``by="primitive"``: each expression
    counts for the last table of its path and for its primitive, and shares
    its importance equally among the columns it reads. Columns of ``X`` count
    for the table ``X``. Hovering a node in a notebook highlights its flows.

    The impurity-based importances of a relational tree, forest or boosting
    model favour expressions with many possible cuts.
    :func:`sklearn.inspection.permutation_importance` on held-out data is less
    biased.

    Parameters
    ----------
    importances : dict of str to float
        Importance of each expression by canonical name, such as
        ``aggregate_importances(model, by="expression")``.
    expressions : list of dict
        Output of :func:`sklink.inspection.describe_expressions`, which names
        the table, columns and primitive of every expression.
    top : int, default=10
        Number of columns drawn; the others are drawn together as
        ``other columns``.

    Raises
    ------
    ValueError
        If ``top`` is not a positive int, or ``importances`` names an
        expression that ``expressions`` does not describe.

    See Also
    --------
    sklink.inspection.aggregate_importances : The same shares as a dictionary.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.plotting import ImportanceDisplay
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> print(ImportanceDisplay.from_estimator(tree).to_text())
    orders 100.0%
        orders.* 100.0%
    by primitive: count 100.0%
    """

    _kind = "importance"

    def __init__(
        self,
        importances: Mapping[str, float],
        expressions: Sequence[Mapping[str, Any]],
        *,
        top: int = 10,
    ) -> None:
        given: Any = top  # NumPy integers are accepted too.
        if (
            isinstance(given, bool)
            or not isinstance(given, numbers.Integral)
            or given < 1
        ):
            raise ValueError(f"top must be an int >= 1, got {top!r}.")
        known = {e["name"] for e in expressions}
        unknown = [name for name in importances if name not in known]
        if unknown:
            raise ValueError(
                f"{len(unknown)} expressions of importances are not in expressions, "
                f"such as {unknown[0]!r}. Pass describe_expressions of the same model."
            )
        self.importances = {k: float(v) for k, v in importances.items()}
        self.expressions = [dict(e) for e in expressions]
        self.top = int(top)

    @classmethod
    def from_estimator(
        cls,
        estimator: Any,
        *,
        normalize: bool = True,
        top: int = 10,
        importances: Any = None,
    ) -> "ImportanceDisplay":
        """Draw the importances of a fitted relational model.

        Parameters
        ----------
        estimator : relational model, featurizer or pipeline
            What :func:`~sklink.inspection.aggregate_importances` accepts: a
            fitted relational tree, forest or gradient boosting model, a
            :class:`~sklearn.pipeline.Pipeline` ending with one or holding a
            ``RelationalFeaturizer`` in front of a scikit-learn model, a
            fitted featurizer with ``importances``, or a fitted search whose
            ``best_estimator_`` is one of them. A detached model works.
        normalize : bool, default=True
            Passed to :func:`~sklink.inspection.aggregate_importances`.
            For a relational model, ``True`` starts from
            ``expression_importances_`` and ``False`` from the mean decrease
            in impurity before normalization, which gives other shares for a
            forest or a boosting model. Pass ``False`` to draw importances
            that can be negative, such as permutation importances. The figure
            shows shares of the total of the positive importances either way
            and leaves out the others.
        top : int, default=10
            Number of columns drawn; the others are drawn together as
            ``other columns``.
        importances : array-like of shape (n_columns,), default=None
            Passed to :func:`~sklink.inspection.aggregate_importances`: the
            importance of each column that the model behind a featurizer
            receives, or of each output column of a featurizer.

        Returns
        -------
        display : ImportanceDisplay

        Raises
        ------
        TypeError
            If ``estimator`` is none of the above, or ``importances`` is
            missing or not accepted, as in
            :func:`~sklink.inspection.aggregate_importances`.
        ValueError
            If ``importances`` does not describe the columns, as in
            :func:`~sklink.inspection.aggregate_importances`.
        sklearn.exceptions.NotFittedError
            If it is not fitted.
        """
        from sklink.inspection import aggregate_importances, describe_expressions

        return cls(
            aggregate_importances(
                estimator,
                by="expression",
                normalize=normalize,
                importances=importances,
            ),
            describe_expressions(estimator),
            top=top,
        )

    def _view(self) -> dict[str, Any]:
        return {
            "importances": self.importances,
            "expressions": self.expressions,
            "top": self.top,
        }

    def _summary(self) -> str:
        used = sum(1 for v in self.importances.values() if v > 0)
        return f"{used} expressions with importance"

    # -- flows ------------------------------------------------------------------
    def _flows(self) -> list[tuple[str, str, str, float]]:
        """Return ``(table, column, primitive, value)`` for each share of importance."""
        by_name = {e["name"]: e for e in self.expressions}
        flows = []
        for name, value in self.importances.items():
            if value <= 0:
                continue
            entry = by_name[name]
            if entry["kind"] == "sample_feature":
                table, columns, primitive = (
                    _POPULATION,
                    [f"{_POPULATION}.{entry['column']}"],
                    "sample_feature",
                )
            else:
                table = entry["table"]
                names = {f"{table}.{entry['column']}"} if entry["column"] else set()
                names |= {
                    f"{c.get('table', table)}.{c['column']}"
                    for c in entry["conditions"]
                }
                columns = sorted(names) or [f"{table}.*"]
                primitive = entry["primitive"] or "attribute"
            for column in columns:
                flows.append((table, column, primitive, value / len(columns)))
        totals: dict[str, float] = {}
        for _, column, _, value in flows:
            totals[column] = totals.get(column, 0.0) + value
        kept = set(sorted(totals, key=lambda c: (-totals[c], c))[: self.top])
        if len(totals) > self.top:
            flows = [(t, c if c in kept else _OTHER, p, v) for t, c, p, v in flows]
        return flows

    def _figure(self, uid: str) -> Figure:
        flows = self._flows()
        tools = (
            key("var(--ink)", "table")
            + key("var(--pattern)", "column")
            + key("var(--muted)", "primitive")
        )
        common: dict[str, Any] = {
            "label": "Importance by table, column and primitive",
            "kicker": "Importance",
            "title": "Which tables and columns matter",
            "svg_css": _SVG_CSS,
        }
        if not flows:
            body = tag(
                "text",
                {"class_": "lbl", "x": 0, "y": 20},
                "No expression has a positive importance.",
            )
            return Figure(
                width=_WIDTH,
                height=32,
                body=body,
                subtitle="no importance",
                **common,
            )
        nodes: dict[str, _Node] = {}
        links: dict[tuple[str, str], float] = {}
        for table, column, primitive, value in flows:
            keys = (f"t:{table}", f"c:{column}", f"p:{primitive}")
            for index, node_key in enumerate(keys):
                nodes.setdefault(node_key, _Node(node_key, index, 0.0)).value += value
            for a, b in ((keys[0], keys[1]), (keys[1], keys[2])):
                links[(a, b)] = links.get((a, b), 0.0) + value
        total = sum(v for *_, v in flows)
        stages = [
            sorted(
                (n for n in nodes.values() if n.stage == s),
                key=lambda n: (-n.value, n.key),
            )
            for s in range(3)
        ]
        # Group columns under their table, so that flows cross as little as possible.
        table_rank = {n.key[2:]: i for i, n in enumerate(stages[0])}
        stages[1].sort(
            key=lambda n: (
                n.key == f"c:{_OTHER}",
                table_rank.get(n.key[2:].split(".")[0], 0),
                -n.value,
            )
        )
        height = max(240.0, 30.0 * max(len(s) for s in stages))
        scale = min(
            (height - _PAD * (len(s) - 1)) / sum(n.value for n in s) for s in stages
        )

        def name(node: _Node) -> str:
            return (
                truncate(node.key[2:], _LABEL_CHARS) + " " + percent(node.value / total)
            )

        left = max(text_width(name(n), _LABEL) for n in stages[0]) + 14
        right = max(text_width(name(n), _LABEL) for n in stages[2]) + 14
        xs = [
            left,
            left + (_WIDTH - right - _NODE - left) * 0.42,
            _WIDTH - right - _NODE,
        ]
        for position, members in enumerate(stages):
            span = sum(n.value for n in members) * scale + _PAD * (len(members) - 1)
            y = _TOP + (height - span) / 2
            for node in members:
                node.x, node.y, node.height = xs[position], y, node.value * scale
                y += node.height + _PAD
        # Flows leave a node in the order of their targets and enter a node in
        # the order of their sources, so that they do not cross at the nodes.
        starts: dict[tuple[str, str], float] = {}
        for a, b in sorted(links, key=lambda k: (nodes[k[0]].y, nodes[k[1]].y)):
            width = links[(a, b)] * scale
            starts[(a, b)] = nodes[a].y + nodes[a].out + width / 2
            nodes[a].out += width
        flows_svg = []
        for a, b in sorted(links, key=lambda k: (nodes[k[1]].y, nodes[k[0]].y)):
            value = links[(a, b)]
            width = value * scale
            source, target = nodes[a], nodes[b]
            y0 = starts[(a, b)]
            y1 = target.y + target.into + width / 2
            target.into += width
            x0, x1 = source.x + _NODE, target.x
            flows_svg.append(
                tag(
                    "path",
                    {
                        "class_": "flow",
                        "data_a": a,
                        "data_b": b,
                        "d": curve(x0, y0, x1, y1),
                        "stroke_width": round(max(1.0, width), 2),
                    },
                    tag(
                        "title",
                        None,
                        esc(f"{a[2:]} → {b[2:]}: {percent(value / total)}"),
                    ),
                )
            )
        node_svg = []
        for node in nodes.values():
            stage_name = _STAGES[node.stage]
            first = node.stage == 0
            ty = node.y + node.height / 2 + 4
            node_svg.append(
                tag(
                    "g",
                    {
                        "class_": f"n-{stage_name}",
                        "data_key": node.key,
                        "tabindex": 0,
                        "role": "button",
                        "aria_label": f"{stage_name} {node.key[2:]}: "
                        + percent(node.value / total),
                    },
                    tag(
                        "title",
                        None,
                        esc(f"{stage_name} {node.key[2:]}: ")
                        + percent(node.value / total),
                    ),
                    tag(
                        "rect",
                        {
                            "x": node.x,
                            "y": round(node.y, 1),
                            "width": _NODE,
                            "height": round(max(2.0, node.height), 1),
                            "rx": 2,
                        },
                    ),
                    tag(
                        "text",
                        {
                            "class_": "m name halo",
                            "x": node.x - 8 if first else node.x + _NODE + 8,
                            "y": round(ty, 1),
                            "text_anchor": "end" if first else "start",
                        },
                        esc(truncate(node.key[2:], _LABEL_CHARS) + " "),
                        tag("tspan", {"class_": "muted"}, percent(node.value / total)),
                    ),
                )
            )
        heads = [
            tag(
                "text",
                {
                    "class_": "m stage",
                    "x": xs[i] + _NODE / 2,
                    "y": 12,
                    "text_anchor": "middle",
                },
                s.upper(),
            )
            for i, s in enumerate(_STAGES)
        ]
        n_used = sum(1 for v in self.importances.values() if v > 0)
        return Figure(
            width=_WIDTH,
            height=_TOP + height + 8,
            body="".join(heads)
            + tag("g", None, *flows_svg)
            + tag("g", None, *node_svg),
            subtitle=f"{n_used} expressions with importance · shares of the total",
            tools=tools,
            interactive=True,
            **common,
        )

    def to_text(self) -> str:
        """Return the importance of each table with its columns, and of each primitive.

        Returns
        -------
        text : str
        """
        flows = self._flows()
        if not flows:
            return "no expression has importance"
        total = sum(v for *_, v in flows)
        tables: dict[str, float] = {}
        columns: dict[str, dict[str, float]] = {}
        primitives: dict[str, float] = {}
        for table, column, primitive, value in flows:
            tables[table] = tables.get(table, 0.0) + value
            columns.setdefault(table, {})
            columns[table][column] = columns[table].get(column, 0.0) + value
            primitives[primitive] = primitives.get(primitive, 0.0) + value
        lines = []
        for table in sorted(tables, key=lambda t: (-tables[t], t)):
            lines.append(f"{table} {percent(tables[table] / total)}")
            for column, value in sorted(
                columns[table].items(), key=lambda item: (-item[1], item[0])
            ):
                lines.append(f"    {column} {percent(value / total)}")
        ranked = sorted(primitives.items(), key=lambda item: (-item[1], item[0]))
        lines.append(
            "by primitive: " + ", ".join(f"{p} {percent(v / total)}" for p, v in ranked)
        )
        return "\n".join(lines)
