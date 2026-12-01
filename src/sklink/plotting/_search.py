"""Draw the questions a relational tree scored at one node."""

import math
import numbers
from collections.abc import Mapping
from typing import Any

from sklink.plotting._common import split_text, words
from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import count, esc, tag, text_width, ticks, wrap

__all__ = ["SearchDisplay"]

_WIDTH = 880.0
_MARGIN = 20.0
_LABEL_CELLS = 56
_SIZE = 12.0
_AXIS_W = 300.0
_RIGHT_W = 64.0

_SVG_CSS = (
    "{s} .expr{{font-size:12px;fill:var(--ink);font-family:var(--mono)}}"
    "{s} .cond{{font-size:11px;fill:var(--muted);font-family:var(--mono)}}"
    "{s} .band{{fill:var(--pattern-tint)}}"
    "{s} .grid{{stroke:var(--line)}}"
    "{s} .stem{{stroke:var(--pattern-soft);stroke-width:6;stroke-linecap:round}}"
    "{s} .chosen .stem{{stroke:var(--pattern)}}"
    "{s} .heading{{font-size:12px;font-weight:600;fill:var(--ink)}}"
    "{s} .conditioned{{fill:var(--pattern);stroke:var(--pattern);stroke-width:1.5}}"
    "{s} .aggregate{{fill:var(--paper);stroke:var(--pattern);stroke-width:1.75}}"
    "{s} .column{{fill:var(--paper);stroke:var(--muted);stroke-width:1.75}}"
    "{s} .ring{{fill:none;stroke:var(--ink);stroke-width:1.5}}"
    "{s} .score{{font-size:13px;fill:var(--ink);font-family:var(--mono)}}"
    "{s} .chosen .score{{font-weight:700}}"
    "{s} .note{{font-size:12px;fill:var(--text)}}"
    "{s} .note .k{{fill:var(--ink);font-weight:600}}"
)

_KIND_TEXT = {
    "conditioned": "aggregate with a filter",
    "aggregate": "aggregate without a filter",
    "column": "column of X or attribute",
}


def _bare(name: str) -> str:
    """Return ``name`` without its quoted parts: backtick identifiers and strings."""
    out, quote = [], ""
    for char in name:
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in "`'\"":
            quote = char
            continue
        out.append(char)
    return "".join(out)


def _kind(name: str, definition: Mapping[str, Any] | None) -> str:
    """Whether a question filters the rows it aggregates."""
    if definition is not None:
        if definition.get("kind") == "leaf_sum":
            return "conditioned"
        if definition.get("kind") != "aggregate":
            return "column"
        return "conditioned" if definition.get("where") else "aggregate"
    # Candidates the tree does not use have only their canonical name.
    bare = _bare(name)
    if bare.startswith(("sum_weights(", "mean_weights(")):
        return "conditioned"
    if "(" not in bare:
        return "column"
    return "conditioned" if "[" in bare[bare.index("(") :] else "aggregate"


def _question(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Return a candidate in the shape of a split node, for ``split_text``."""
    if candidate.get("kind") == "categorical":
        return {"split": "categorical", "left_categories": candidate.get("categories")}
    if candidate.get("threshold") is None:
        return {"split": "missing"}
    return {"split": "numeric", "threshold": candidate["threshold"]}


class SearchDisplay(Display):
    """The questions a relational tree scored at one node, the chosen one first.

    Every recorded candidate is a row with its expression, the condition that
    sends samples left and its weighted impurity decrease, printed beside
    the shared scale. Gains are shown before the condition penalty. A tree
    can choose a split with a smaller raw gain when its conditions cost less.
    Long expressions wrap onto further lines. Dots
    are filled for aggregates whose rows are filtered (``[type == 'x']``),
    open for aggregates without a filter and gray for columns of ``X``. The
    question the node asks is ringed. The figure compares its raw gain with
    the alternatives recorded at the node.

    The tree keeps the ``record_candidates`` best questions of each node
    (five by default for a tree, none for a forest). Grow it with a larger
    ``record_candidates`` to see more.

    Parameters
    ----------
    tree : dict
        Output of :func:`sklink.inspection.export_dict` for a relational tree
        grown with ``record_candidates > 0``.
    node : int, default=0
        Id of a split node.

    Raises
    ------
    ValueError
        If ``node`` is not a split node of ``tree``, or it has no recorded
        candidates.

    See Also
    --------
    TreeDisplay : The whole tree, node by node.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.plotting import SearchDisplay
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> print(SearchDisplay.from_estimator(tree).to_text().splitlines()[0])
    node 0 (depth 0, 24 samples): 5 best questions recorded
    """

    _kind = "search"

    def __init__(self, tree: Mapping[str, Any], *, node: int = 0) -> None:
        nodes = tree.get("nodes") if isinstance(tree, Mapping) else None
        if not nodes:
            raise ValueError(
                "tree must be the output of sklink.inspection.export_dict for a "
                "fitted relational tree. For a forest, pass one of its trees, such "
                "as export_dict(forest.estimators_[0])."
            )
        given: Any = node  # NumPy integers are accepted too.
        if isinstance(given, bool) or not isinstance(given, numbers.Integral):
            raise ValueError(f"node must be an int, got {node!r}.")
        node = int(given)
        by_id = {int(n["id"]): n for n in nodes}
        entry = by_id.get(node)
        if entry is None or entry.get("leaf"):
            splits = [i for i, n in sorted(by_id.items()) if not n.get("leaf")]
            raise ValueError(
                f"node must be the id of a split node; split nodes are "
                f"{splits[:12]}{' …' if len(splits) > 12 else ''}, got {node}."
            )
        candidates = entry.get("candidates")
        if not candidates:
            raise ValueError(
                f"Node {node} has no recorded candidates: grow the tree with "
                "record_candidates > 0 (forests keep none by default)."
            )
        depth = entry.get("depth")
        if depth is None:
            depth = _depth(by_id, node)
        names = {c["expression"] for c in candidates}
        definitions = {
            e["name"]: e.get("definition")
            for e in tree.get("expressions") or []
            if e.get("name") in names
        }
        self._entry: dict[str, Any] = {
            k: entry[k]
            for k in ("id", "n_samples", "weighted_n_samples", "impurity")
            if k in entry
        } | {"leaf": False, "depth": int(depth), "candidates": list(candidates)}
        self.tree: dict[str, Any] = {
            "estimator": tree.get("estimator"),
            "entity": tree.get("entity"),
            "nodes": [self._entry],
            "expressions": [
                {"name": n, "definition": d} for n, d in sorted(definitions.items())
            ],
        }
        self.node = node
        self._kinds = {
            c["expression"]: _kind(c["expression"], definitions.get(c["expression"]))
            for c in candidates
        }

    @classmethod
    def from_estimator(cls, estimator: Any, *, node: int = 0) -> "SearchDisplay":
        """Draw the questions scored at one node of a fitted relational tree.

        Parameters
        ----------
        estimator : relational tree
            A fitted relational decision tree grown with
            ``record_candidates > 0``, a :class:`~sklearn.pipeline.Pipeline`
            ending with one, or a fitted search whose ``best_estimator_`` is
            one. To draw a tree of a forest grown with ``record_candidates``,
            pass ``forest.estimators_[i]``; of a gradient boosting model,
            ``model.estimators_[i, k]``.
        node : int, default=0
            Id of a split node; ``0`` is the root.

        Returns
        -------
        display : SearchDisplay

        Raises
        ------
        TypeError
            If ``estimator`` is not a relational tree.
        ValueError
            If ``node`` is not a split node with recorded candidates.
        """
        from sklink.inspection import export_dict
        from sklink.inspection._common import BOOSTINGS, FORESTS, TREES, resolve

        model, _ = resolve(estimator, (*TREES, *FORESTS, *BOOSTINGS), "SearchDisplay")
        if isinstance(model, BOOSTINGS):
            raise TypeError(
                "SearchDisplay draws one node of one tree. Pass a tree of the "
                "boosting model, such as model.estimators_[0, 0], grown with "
                "record_candidates > 0."
            )
        if isinstance(model, FORESTS):
            raise TypeError(
                "SearchDisplay draws one node of one tree. Pass a tree of the "
                "forest, such as forest.estimators_[0], grown with "
                "record_candidates > 0."
            )
        return cls(export_dict(model), node=node)

    def _view(self) -> dict[str, Any]:
        return {"tree": self.tree, "node": self.node}

    def _summary(self) -> str:
        return f"node {self.node}, {len(self._entry['candidates'])} questions"

    # -- reading ----------------------------------------------------------------
    def _heading(self) -> str:
        n = len(self._entry["candidates"])
        samples = self._entry.get("n_samples")
        where = f"depth {self._entry['depth']}"
        if samples is not None:
            where += f", {count(samples)} samples"
        best = "best question" if n == 1 else f"{n} best questions"
        return f"node {self.node} ({where}): {best} recorded"

    def _findings(self) -> list[tuple[str, str]]:
        """Return what the scores say, as (lead, rest) pairs."""
        candidates = self._entry["candidates"]
        chosen = candidates[0]
        best = float(chosen["improvement"])
        out: list[tuple[str, str]] = []
        if len(candidates) > 1:
            runner = float(candidates[1]["improvement"])
            if math.isclose(best, runner, rel_tol=1e-9):
                out.append(("A tie", " in raw impurity decrease with the runner-up"))
            elif runner > best:
                out.append(("Another split", " has a larger raw impurity decrease"))
            elif runner > 0 and best > runner:
                more = (best / runner - 1) * 100
                amount = (
                    f"{more:.0f}%"
                    if more >= 10
                    else f"{more:.1f}%"
                    if more >= 0.1
                    else "Under 0.1%"
                )
                out.append((f"{amount} more", " impurity decrease than the runner-up"))
        if self._kinds[chosen["expression"]] == "conditioned":
            plain = [
                float(c["improvement"])
                for c in candidates[1:]
                if self._kinds[c["expression"]] != "conditioned"
            ]
            if plain and max(plain) > 0 and best / max(plain) >= 1.05:
                out.append(
                    (
                        f"{best / max(plain):.1f}\u00d7",
                        " the best recorded question without a filter",
                    )
                )
            elif not plain:
                out.append(
                    ("Every recorded question", " filters the rows it aggregates")
                )
        return out

    def to_text(self) -> str:
        """Return a plain-text summary of the figure."""
        lines = [self._heading()]
        for i, c in enumerate(self._entry["candidates"]):
            mark = "*" if i == 0 else " "
            condition = split_text(_question(c), "left", 4, plain=True)
            lines.append(
                f" {mark} {c['improvement']:.4g}  {c['expression']} {condition}"
            )
        lines.extend(f"{lead}{rest}" for lead, rest in self._findings())
        return "\n".join(lines)

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        candidates = self._entry["candidates"]
        top = 32.0
        labels = [
            (
                wrap(c["expression"], _LABEL_CELLS),
                wrap(split_text(_question(c), "left", 3), _LABEL_CELLS),
            )
            for c in candidates
        ]
        label_w = max(
            text_width(line, _SIZE)
            for names, conditions in labels
            for line in (*names, *conditions)
        )
        ax = _MARGIN + max(label_w, 130.0) + 24
        aw = max(_AXIS_W, _WIDTH - ax - _RIGHT_W - _MARGIN)
        width = max(_WIDTH, ax + aw + _RIGHT_W + _MARGIN)
        high = max(float(c["improvement"]) for c in candidates)
        # No candidate decreases the impurity: an axis from 0 to 1 holds them.
        grid = [t for t in ticks(0.0, high, 4) if t <= high] if high > 0 else [0.0]
        scale_max = high if high > 0 else 1.0

        def sx(v: float) -> float:
            return ax + max(0.0, v) / scale_max * aw

        heights = [14.0 * (len(n) + len(c)) + 16 for n, c in labels]
        rows_h = sum(heights)
        parts = [
            tag(
                "text",
                {"class_": "heading", "x": x, "y": 19, "text_anchor": anchor},
                title,
            )
            for x, anchor, title in (
                (_MARGIN, "start", "Candidate split"),
                (ax, "start", "Weighted impurity decrease (before penalty)"),
                (width - _MARGIN, "end", "Score"),
            )
        ]
        for t in grid:
            x = round(sx(t), 1)
            parts.append(
                tag(
                    "line",
                    {
                        "class_": "grid",
                        "x1": x,
                        "x2": x,
                        "y1": top - 6,
                        "y2": top + rows_h,
                    },
                )
            )
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": x,
                        "y": top + rows_h + 16,
                        "text_anchor": "middle",
                    },
                    f"{t:.4g}",
                )
            )
        y = top
        for i, (c, (names, conditions), height) in enumerate(
            zip(candidates, labels, heights, strict=True)
        ):
            cy = y + height / 2
            improvement = float(c["improvement"])
            kind = self._kinds[c["expression"]]
            row = []
            if i == 0:
                row.append(
                    tag(
                        "rect",
                        {
                            "class_": "band",
                            "x": _MARGIN - 8,
                            "y": y + 1,
                            "width": round(width - 2 * _MARGIN + 16, 1),
                            "height": height - 2,
                            "rx": 6,
                        },
                    )
                )
            for j, line in enumerate([*names, *conditions]):
                row.append(
                    tag(
                        "text",
                        {
                            "class_": "expr" if j < len(names) else "cond",
                            "x": _MARGIN,
                            "y": y + 19 + 14 * j,
                        },
                        esc(line),
                        tag("title", None, esc(c["expression"])) if j == 0 else "",
                    )
                )
            x = sx(improvement)
            row.append(
                tag(
                    "line",
                    {
                        "class_": "stem",
                        "x1": ax,
                        "x2": round(x, 1),
                        "y1": round(cy, 1),
                        "y2": round(cy, 1),
                    },
                )
            )
            tip = (
                f"{c['expression']} {split_text(_question(c), 'left', 6)}: "
                f"impurity decrease {improvement:.4g}, {_KIND_TEXT[kind]}"
                + (", refined to its exact best cut" if c.get("refined") else "")
                + (", the question the node asks" if i == 0 else "")
            )
            row.append(
                tag(
                    "circle",
                    {"class_": kind, "cx": round(x, 1), "cy": round(cy, 1), "r": 5.5},
                    tag("title", None, esc(tip)),
                )
            )
            if i == 0:
                row.append(
                    tag(
                        "circle",
                        {
                            "class_": "ring",
                            "cx": round(x, 1),
                            "cy": round(cy, 1),
                            "r": 9,
                        },
                    )
                )
            row.append(
                tag(
                    "text",
                    {
                        "class_": "score",
                        "x": round(width - _MARGIN, 1),
                        "y": round(cy + 4, 1),
                        "text_anchor": "end",
                    },
                    f"{improvement:.4g}",
                )
            )
            parts.append(
                tag("g", {"class_": "cand" + (" chosen" if i == 0 else "")}, *row)
            )
            y += height
        y = top + rows_h + 40
        for lead, rest in self._findings():
            parts.append(
                tag(
                    "text",
                    {"class_": "note", "x": _MARGIN, "y": round(y, 1)},
                    tag("tspan", {"class_": "k"}, esc(lead)),
                    esc(rest),
                )
            )
            y += 18
        legend_x = _MARGIN
        y += 8
        present = [
            k
            for k in ("conditioned", "aggregate", "column")
            if k in self._kinds.values()
        ]
        for kind in present:
            parts.append(
                tag(
                    "circle",
                    {
                        "class_": kind,
                        "cx": round(legend_x + 6, 1),
                        "cy": round(y - 4, 1),
                        "r": 4.5,
                    },
                )
            )
            text = _KIND_TEXT[kind]
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": round(legend_x + 16, 1), "y": round(y, 1)},
                    text,
                )
            )
            legend_x += 34 + text_width(text, 11)
        parts.append(
            tag(
                "circle",
                {
                    "class_": "ring",
                    "cx": round(legend_x + 6, 1),
                    "cy": round(y - 4, 1),
                    "r": 6,
                },
            )
        )
        parts.append(
            tag(
                "text",
                {"class_": "lbl", "x": round(legend_x + 18, 1), "y": round(y, 1)},
                "the question the node asks",
            )
        )
        estimator = self.tree.get("estimator")
        return Figure(
            width=width,
            height=y + 14,
            body="".join(parts),
            label=f"Questions scored at node {self.node}, the chosen one first",
            kicker=words(str(estimator)) if estimator else "Relational tree",
            title=f"How node {self.node} chose its question",
            subtitle=self._heading(),
            svg_css=_SVG_CSS,
            natural_size=width > _WIDTH,
        )


def _depth(by_id: Mapping[int, Mapping[str, Any]], node: int) -> int:
    parent = {}
    for n in by_id.values():
        if not n.get("leaf"):
            parent[int(n["left"])] = int(n["id"])
            parent[int(n["right"])] = int(n["id"])
    depth = 0
    while node in parent:
        node = parent[node]
        depth += 1
    return depth
