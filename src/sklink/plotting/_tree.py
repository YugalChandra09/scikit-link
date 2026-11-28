"""Draw one relational decision tree, with the detail of every node."""

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sklink.plotting._common import label, reads, split_text, words
from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import (
    count,
    curve,
    esc,
    fmt,
    percent,
    tag,
    text_width,
    truncate,
    wrap,
)
from sklink.plotting._theme import N_CLASS_COLORS

__all__ = ["TreeDisplay"]


def _div(classes: str, *content: str) -> str:
    return tag("div", {"class_": classes or None}, *content, "")


def _color(k: int) -> str:
    return f"var(--class-{k % N_CLASS_COLORS})"


def impurity(node: Mapping[str, Any]) -> str:
    """Return the impurity of a node with three decimals."""
    return f"{float(node['impurity']):.3f}"


def share_text(share: float) -> str:
    """Return a share of 1 as a percentage, writing tiny shares as ``<0.1%``."""
    return "<0.1%" if 0 < share < 0.0005 else percent(share)


_Q = 11.5  # size of the question
_META = 10.5  # size of the counts
_LINE = 16.0
_PAD = 12.0
_WRAP = 30
_VGAP = 14.0
_MARGIN = 6.0
_LABEL = 10.5
_LABEL_CHARS = 22
_STEM = 8.0  # length of the line from a folded card to its badge


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _edge_label(node: Mapping[str, Any], side: str) -> str:
    """Return the short condition written on the edge to the ``side`` child."""
    return truncate(split_text(node, side, _LABEL_CHARS // 4), _LABEL_CHARS)


def _badge(hidden: int) -> tuple[str, float]:
    """Return the text and the radius of the badge of a folded node."""
    text = f"+{hidden}"
    return text, max(11.0, text_width(text, 10) / 2 + 5)


def _badge_reach(hidden: int) -> float:
    """Return how far the badge of a folded node reaches right of its card."""
    return _STEM + 2 * _badge(hidden)[1] if hidden else 0.0


_SVG_CSS = (
    "{s} .node{{cursor:pointer;outline:none}}"
    "{s} .card{{fill:var(--paper);stroke:var(--ink);stroke-width:1}}"
    "{s} .leaf .card{{fill:var(--soft);stroke:var(--muted);stroke-dasharray:3 3}}"
    "{s} .root .card{{stroke-width:2}}"
    "{s} .node:hover .card,{s} .node:focus-visible .card{{stroke-width:2}}"
    "{s} .ring{{fill:none;stroke:var(--ink);stroke-width:1.25;stroke-dasharray:4 3;"
    "display:none}}"
    "{s} .sel .ring{{display:inline}}"
    "{s} .q{{font-size:11.5px;fill:var(--ink)}}"
    "{s} .meta{{font-size:10.5px;fill:var(--muted)}}"
    "{s} .edge{{fill:none;stroke:var(--pattern-soft);stroke-opacity:.75;"
    "stroke-linecap:round}}"
    "{s} .elab rect{{fill:var(--paper)}}"
    "{s} .elab text{{font-size:10.5px;fill:var(--muted)}}"
    "{s} .badge circle{{fill:var(--paper);stroke:var(--ink)}}"
    "{s} .badge line{{stroke:var(--ink)}}"
    "{s} .badge text{{font-size:10px;fill:var(--ink)}}"
    "{s} .track{{stroke:var(--line);stroke-width:2}}"
    "{s} .dot{{fill:var(--pattern)}}"
    "{s}.traced .path .card{{stroke:var(--sample);stroke-width:2;"
    "stroke-dasharray:none}}"
    "{s}.traced .edge.path{{stroke:var(--sample);stroke-opacity:1}}"
    "{s}.traced .elab.path text{{fill:var(--ink);font-weight:600}}"
)

_HTML_CSS = (
    "{s} .skl-trace{{accent-color:var(--sample)}}"
    "{s} label.skl-key{{cursor:pointer;color:var(--ink)}}"
    "{s} .skl-panel{{margin-top:16px;border-top:1px solid var(--line);"
    "padding-top:14px;display:grid;gap:14px}}"
    "{s} .skl-panel[hidden]{{display:none}}"
    "{s} .skl-q{{font:13px/1.45 var(--mono);color:var(--ink);overflow-wrap:anywhere}}"
    "{s} .skl-q span{{color:var(--muted)}}"
    "{s} .skl-grid{{display:grid;gap:16px 28px;"
    "grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}}"
    "{s} .skl-panel h4{{font:500 11px var(--mono);letter-spacing:.06em;"
    "text-transform:uppercase;color:var(--muted);margin:0 0 4px}}"
    "{s} .skl-big{{font-family:var(--serif);font-size:28px;line-height:1.05;"
    "color:var(--ink)}}"
    "{s} .skl-small{{font:11.5px/1.55 var(--mono);color:var(--muted);margin-top:4px}}"
    "{s} .skl-kv{{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:0;"
    "font:11.5px var(--mono)}}"
    "{s} .skl-kv dt{{color:var(--muted)}}"
    "{s} .skl-kv dd{{margin:0;color:var(--ink);overflow-wrap:anywhere}}"
    "{s} .skl-strip{{display:flex;gap:2px;height:6px;border-radius:3px;overflow:hidden;"
    "margin-top:10px}}"
    "{s} .skl-rules{{margin:0;padding-left:22px;display:grid;gap:4px;"
    "font:11.5px var(--mono)}}"
    "{s} .skl-rules li::marker{{color:var(--muted)}}"
    "{s} .skl-rules button{{font:inherit;color:var(--ink);background:none;border:0;"
    "padding:0;text-align:left;cursor:pointer;text-decoration:underline;"
    "text-decoration-color:var(--line);text-underline-offset:3px}}"
    "{s}:not(.js) .skl-rules button{{cursor:default;text-decoration:none}}"
)


@dataclass
class _Card:
    node: dict[str, Any]
    depth: int
    lines: list[str]
    meta: tuple[str, str]
    children: tuple[int, int] | None
    hidden: int
    #: Muted text after the last line, such as the probability of a leaf.
    note: str = ""
    height: float = 0.0
    x: float = 0.0
    y: float = 0.0


class TreeDisplay(Display):
    """Relational decision tree, drawn from :func:`~sklink.inspection.export_dict`.

    Each node is a card with its question, its number of training samples and
    the share of each class (the mean value, in regression; the cluster of
    each leaf, for a clustering tree). Edges are as
    wide as the samples they carry and are labeled with the condition. In a
    notebook, clicking a node shows its detail: the samples that reach it,
    how much its split lowers the impurity, what its expression reads from
    the database and the rules that lead to it. With a sample, its decision
    path is drawn in coral.

    Create it with :meth:`from_estimator`, or from saved dictionaries with the
    constructor.

    Parameters
    ----------
    tree : dict
        Output of :func:`sklink.inspection.export_dict` for one tree, or of
        :func:`json.loads` on :func:`sklink.inspection.export_json`.
    explanation : dict or None, default=None
        One entry of :func:`sklink.inspection.explain` for this tree. Its
        decision path is drawn in coral.
    max_depth : int or None, default=4
        Deepest level drawn; deeper subtrees are folded into their top node,
        which shows how many nodes it hides. ``None`` draws every node.

    See Also
    --------
    sklink.inspection.export_text : The rules of a tree as text.
    ExplanationDisplay : The decision path of one sample, step by step.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.plotting import TreeDisplay
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=2
    ... ).fit(shop.X, shop.y)
    >>> display = TreeDisplay.from_estimator(tree, shop.X)  # follows the first row
    >>> display
    <TreeDisplay: 3 nodes, depth 1>
    >>> print(display.to_text())
    |--- count(orders) <= 2.5
    |   |--- class: 0
    |--- count(orders) > 2.5
    |   |--- class: 1
    """

    _kind = "tree"

    def __init__(
        self,
        tree: Mapping[str, Any],
        *,
        explanation: Mapping[str, Any] | None = None,
        max_depth: int | None = 4,
    ) -> None:
        if "nodes" not in tree:
            if "estimators" in tree:
                raise ValueError(
                    "TreeDisplay draws one tree, and this is the export of a forest. "
                    "Pass the export of one of its trees, such as "
                    "export_dict(forest.estimators_[0])."
                )
            raise ValueError(
                "tree must be the output of sklink.inspection.export_dict for a "
                "relational tree; it has no 'nodes'."
            )
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 0
        ):
            raise ValueError(
                f"max_depth must be None or an int >= 0, got {max_depth!r}."
            )
        if explanation is not None and "path" not in explanation:
            raise ValueError(
                "explanation must be one entry of sklink.inspection.explain for a "
                "tree; it has no 'path'."
            )
        self.tree = dict(tree)
        self.explanation = None if explanation is None else dict(explanation)
        self.max_depth = max_depth
        self._nodes = {int(n["id"]): n for n in self.tree["nodes"]}

    @classmethod
    def from_estimator(
        cls, estimator: Any, X: Any = None, *, max_depth: int | None = 4
    ) -> "TreeDisplay":
        """Draw a fitted relational tree.

        Parameters
        ----------
        estimator : relational tree
            A fitted relational decision tree or clustering tree, a
            :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted
            search whose ``best_estimator_`` is one. To draw a tree of a forest,
            pass ``forest.estimators_[i]``.
        X : DataFrame or array-like or None, default=None
            Population table. The decision path of its first row is drawn in
            coral; it needs the database, so a detached model must be rebound.
        max_depth : int or None, default=4
            Deepest level drawn. ``None`` draws every node.

        Returns
        -------
        display : TreeDisplay
        """
        from sklink.inspection import explain, export_dict
        from sklink.inspection._common import FORESTS, TREES, resolve

        model, _ = resolve(estimator, (*TREES, *FORESTS), "TreeDisplay")
        if isinstance(model, FORESTS):
            raise TypeError(
                "TreeDisplay draws one tree. Pass one tree of the forest, such as "
                "forest.estimators_[0]."
            )
        explanation = None
        if X is not None:
            explanation = explain(estimator, X, max_samples=1)[0]
        return cls(export_dict(model), explanation=explanation, max_depth=max_depth)

    # -- structure --------------------------------------------------------------
    def _view(self) -> dict[str, Any]:
        return {
            "tree": self.tree,
            "explanation": self.explanation,
            "max_depth": self.max_depth,
        }

    def _depths(self) -> dict[int, int]:
        depths = {0: 0}
        stack = [0]
        while stack:
            node = self._nodes[stack.pop()]
            if not node["leaf"]:
                for child in (node["left"], node["right"]):
                    depths[child] = depths[int(node["id"])] + 1
                    stack.append(child)
        return depths

    def _size(self, node_id: int) -> int:
        stack, total = [node_id], 0
        while stack:
            node = self._nodes[stack.pop()]
            total += 1
            if not node["leaf"]:
                stack += [node["left"], node["right"]]
        return total

    def _summary(self) -> str:
        depth = max(self._depths().values())
        return f"{_plural(len(self._nodes), 'node')}, depth {depth}"

    @property
    def _classification(self) -> bool:
        return self.tree.get("classes") is not None

    @property
    def _clustering(self) -> bool:
        return self.tree.get("task") == "clustering"

    @property
    def _prefix(self) -> str:
        if self._classification:
            return "class "
        return "cluster " if self._clustering else ""

    def _criterion(self) -> str:
        criterion = (self.tree.get("params") or {}).get("criterion") or "impurity"
        return str(criterion).replace("_", " ")

    def _prediction(self, node: Mapping[str, Any]) -> tuple[str, int, float]:
        """Return the predicted label, its class index and its probability or value."""
        value = node["value"]
        if self._clustering:
            # A leaf of a clustering tree predicts its cluster; its value is a
            # center in the embedding, which has no single number to show.
            cluster = node.get("cluster")
            return ("" if cluster is None else str(cluster)), 1, 0.0
        if not self._classification:
            return fmt(value[0]), 1, float(value[0])
        best = max(range(len(value)), key=lambda k: value[k])
        return label(self.tree["classes"][best]), best, float(value[best])

    def _path(self) -> tuple[set[int], set[tuple[int, int]]]:
        if self.explanation is None:
            return set(), set()
        nodes = {int(s["node"]) for s in self.explanation["path"]}
        nodes.add(int(self.explanation["leaf"]))
        edges = set()
        for step in self.explanation["path"]:
            node = self._nodes[int(step["node"])]
            edges.add((int(step["node"]), int(node[step["branch"]])))
        return nodes, edges

    def _branch(
        self, node: Mapping[str, Any], side: str, *, plain: bool = False
    ) -> str:
        """Return the condition of one branch of ``node``.

        As in :func:`sklink.inspection.export_text`, the branch ends with
        ``or missing`` when it receives missing values although it had less
        training weight than the other branch.
        """
        text = split_text(node, side, plain=plain)
        if node.get("split") == "missing":
            return text
        weights = [
            float(child.get("weighted_n_samples", child["n_samples"]))
            for child in (
                self._nodes[int(node["left"])],
                self._nodes[int(node["right"])],
            )
        ]
        missing_left = bool(node.get("missing_go_to_left"))
        if missing_left != (weights[0] >= weights[1]) and missing_left == (
            side == "left"
        ):
            text += " or missing"
        return text

    # -- layout -----------------------------------------------------------------
    def _cards(self) -> dict[int, _Card]:
        depths = self._depths()
        cards: dict[int, _Card] = {}
        stack = [0]
        while stack:
            node_id = stack.pop()
            node = self._nodes[node_id]
            depth = depths[node_id]
            folded = (
                not node["leaf"]
                and self.max_depth is not None
                and depth >= self.max_depth
            )
            note = ""
            if node["leaf"]:
                prediction, _, share = self._prediction(node)
                if self._classification:
                    lines = [truncate(f"class {prediction}", _WRAP)]
                    note = f" · p {share:.2f}"
                elif self._clustering:
                    lines = [f"cluster {prediction}"]
                else:
                    lines = [f"value {prediction}"]
            else:
                lines = wrap(str(node["expression_name"]), _WRAP)
            meta = (
                f"n = {count(node['n_samples'])}",
                f"{self._criterion()} {impurity(node)}",
            )
            children = (
                None
                if node["leaf"] or folded
                else (int(node["left"]), int(node["right"]))
            )
            hidden = self._size(node_id) - 1 if folded else 0
            card = _Card(node, depth, lines, meta, children, hidden, note)
            card.height = 61.0 + (len(lines) - 1) * _LINE
            cards[node_id] = card
            if children:
                stack += list(children)
        return cards

    @staticmethod
    def _place(cards: dict[int, _Card]) -> None:
        """Stack the cards without overlaps.

        Cards without drawn children are stacked top to bottom in depth-first
        order and every parent is centered on its children. A parent can then
        collide with a card of the same depth, so each column is swept once
        from the top and pushed down where needed.
        """
        cursor = 0.0

        def place(node_id: int) -> None:
            nonlocal cursor
            card = cards[node_id]
            if card.children is None:
                card.y = cursor
                cursor += card.height + _VGAP
                return
            left, right = card.children
            place(left)
            place(right)
            top, bottom = cards[left].y, cards[right].y + cards[right].height
            card.y = max(0.0, (top + bottom) / 2 - card.height / 2)

        place(0)
        columns: dict[int, list[_Card]] = {}
        for card in cards.values():
            columns.setdefault(card.depth, []).append(card)
        for column in columns.values():
            column.sort(key=lambda c: c.y)
            for above, below in itertools.pairwise(column):
                below.y = max(below.y, above.y + above.height + _VGAP)

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        cards = self._cards()
        self._place(cards)
        path_nodes, path_edges = self._path()
        width = max(
            max(
                text_width(c.lines[-1] + c.note, _Q),
                *(text_width(line, _Q) for line in c.lines),
                text_width(c.meta[0] + "  " + c.meta[1], _META),
            )
            for c in cards.values()
        )
        card_width = max(160.0, width + 2 * _PAD)
        label_width = max(
            (
                text_width(_edge_label(c.node, side), _LABEL)
                for c in cards.values()
                if c.children
                for side in ("left", "right")
            ),
            default=0.0,
        )
        # Badges reach into the gap, whose edge labels start 14 px plus their
        # text before the next column.
        reach = max(_badge_reach(c.hidden) for c in cards.values())
        gap = max(64.0, label_width + max(30.0, reach + 18))
        for card in cards.values():
            card.x = _MARGIN + card.depth * (card_width + gap)
            card.y += _MARGIN + 4
        values = [float(n["value"][0]) for n in self._nodes.values()]
        low, high = min(values), max(values)
        root_n = float(self._nodes[0]["n_samples"]) or 1.0
        selected = int(self.explanation["leaf"]) if self.explanation else 0
        if selected not in cards:
            selected = max(
                (n for n in path_nodes if n in cards),
                key=lambda n: cards[n].depth,
                default=0,
            )

        edges, edge_labels, nodes = [], [], []
        for node_id, card in cards.items():
            if card.children:
                for child_id, side in zip(
                    card.children, ("left", "right"), strict=True
                ):
                    child = cards[child_id]
                    x1, y1 = card.x + card_width, card.y + card.height / 2
                    x2, y2 = child.x, child.y + child.height / 2
                    on = (node_id, child_id) in path_edges
                    stroke = 1.5 + 9 * float(child.node["n_samples"]) / root_n
                    edges.append(
                        tag(
                            "path",
                            {
                                "class_": "edge path" if on else "edge",
                                "d": curve(x1, y1, x2, y2),
                                "stroke_width": round(stroke, 2),
                            },
                        )
                    )
                    full = self._branch(card.node, side)
                    text = _edge_label(card.node, side)
                    w = text_width(text, _LABEL) + 8
                    lx, ly = x2 - 6 - w, y2 - 20
                    edge_labels.append(
                        tag(
                            "g",
                            {"class_": "elab path" if on else "elab"},
                            tag("title", None, esc(full)),
                            tag(
                                "rect",
                                {"x": lx, "y": ly, "width": w, "height": 15.0, "rx": 4},
                            ),
                            tag(
                                "text",
                                {"class_": "m", "x": lx + 4, "y": ly + 11},
                                esc(text),
                            ),
                        )
                    )
            nodes.append(
                self._card_svg(
                    node_id,
                    card,
                    card_width,
                    low,
                    high,
                    node_id in path_nodes,
                    node_id == selected,
                )
            )

        bottom = max(c.y + c.height for c in cards.values()) + _MARGIN
        right = (
            max(c.x for c in cards.values()) + card_width + max(16, reach + 4) + _MARGIN
        )
        depth = max(self._depths().values())
        drawn = max(c.depth for c in cards.values())
        estimator = words(str(self.tree.get("estimator") or "RelationalDecisionTree"))
        subtitle = (
            f"{_plural(len(self._nodes), 'node')} · depth {depth}"
            + (f" (drawn to {drawn})" if drawn < depth else "")
            + f" · {self._criterion()}"
            + (f" · entity {self.tree['entity']}" if self.tree.get("entity") else "")
        )
        tools = self._legend()
        if self.explanation is not None:
            box = tag(
                "input", {"type": "checkbox", "class_": "skl-trace", "checked": ""}
            )
            sample = esc(self.explanation.get("sample", 0))
            tools += tag("label", {"class_": "skl-key"}, box, f"follow sample {sample}")
        body = (
            tag("g", None, *edges)
            + tag("g", None, *edge_labels)
            + tag("g", None, *nodes)
        )
        return Figure(
            width=right,
            height=bottom,
            body=body,
            label=f"Relational decision tree with {_plural(len(self._nodes), 'node')}",
            kicker=estimator,
            title="What the tree learned",
            subtitle=subtitle,
            svg_css=_SVG_CSS,
            html_css=_HTML_CSS,
            tools=tools,
            after=self._panels(cards, selected),
            natural_size=True,
            svg_class="traced" if self.explanation is not None else "",
            interactive=True,
        )

    def _legend(self) -> str:
        if self._clustering:
            text = "color: cluster of the leaf"
            return tag("span", {"class_": "skl-key"}, text)
        if not self._classification:
            text = "dot: mean value of the node, from lowest to highest"
            return tag("span", {"class_": "skl-key"}, text)
        keys = [
            tag(
                "span",
                {"class_": "skl-key"},
                tag("i", {"style": f"background:{_color(k)}"}, ""),
                f"class {esc(label(c))}",
            )
            for k, c in enumerate(self.tree["classes"])
        ]
        return "".join(keys)

    def _strip(
        self,
        node: Mapping[str, Any],
        x: float,
        y: float,
        width: float,
        low: float,
        high: float,
    ) -> str:
        if self._clustering:
            if node.get("cluster") is None:
                return ""
            return tag(
                "rect",
                {
                    "class_": f"c{int(node['cluster']) % N_CLASS_COLORS}",
                    "x": x,
                    "y": y,
                    "width": round(width, 1),
                    "height": 6,
                    "rx": 2,
                },
            )
        if not self._classification:
            value = float(node["value"][0])
            share = 0.5 if high == low else (value - low) / (high - low)
            return tag(
                "line",
                {"class_": "track", "x1": x, "x2": x + width, "y1": y + 3, "y2": y + 3},
            ) + tag(
                "circle",
                {
                    "class_": "dot",
                    "cx": round(x + share * width, 1),
                    "cy": y + 3,
                    "r": 4,
                },
            )
        parts, cursor = [], x
        shares = [float(v) for v in node["value"]]
        total = sum(shares) or 1.0
        gaps = 2 * (sum(1 for v in shares if v > 0) - 1)
        for k, share in enumerate(shares):
            if share <= 0:
                continue
            w = max(1.0, (width - gaps) * share / total)
            parts.append(
                tag(
                    "rect",
                    {
                        "class_": f"c{k % N_CLASS_COLORS}",
                        "x": round(cursor, 1),
                        "y": y,
                        "width": round(w, 1),
                        "height": 6,
                        "rx": 2,
                    },
                )
            )
            cursor += w + 2
        return "".join(parts)

    def _card_svg(
        self,
        node_id: int,
        card: _Card,
        width: float,
        low: float,
        high: float,
        on_path: bool,
        selected: bool,
    ) -> str:
        node = card.node
        classes = ["node", "leaf" if node["leaf"] else "split"]
        if node_id == 0:
            classes.append("root")
        if on_path:
            classes.append("path")
        if selected:
            classes.append("sel")
        x, y = card.x, card.y
        parts = [
            tag("title", None, esc(self._tooltip(node, card))),
            tag(
                "rect",
                {
                    "class_": "ring",
                    "x": x - 4,
                    "y": y - 4,
                    "width": width + 8,
                    "height": card.height + 8,
                    "rx": 13,
                },
            ),
            tag(
                "rect",
                {
                    "class_": "card",
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": card.height,
                    "rx": 10,
                },
            ),
        ]
        if node["leaf"] and (self._classification or self._clustering):
            _, best, _ = self._prediction(node)
            if self._clustering:
                best = int(node["cluster"])
            parts.append(
                tag(
                    "rect",
                    {
                        "class_": f"c{best % N_CLASS_COLORS}",
                        "x": x + 1,
                        "y": y + 8,
                        "width": 3,
                        "height": card.height - 16,
                        "rx": 1.5,
                    },
                )
            )
        baseline = y + 20
        last = len(card.lines) - 1
        for i, line in enumerate(card.lines):
            note = card.note if i == last else ""
            parts.append(
                tag(
                    "text",
                    {"class_": "m q", "x": x + _PAD, "y": baseline + i * _LINE},
                    esc(line),
                    tag("tspan", {"class_": "muted"}, esc(note)) if note else "",
                )
            )
        meta_y = baseline + (len(card.lines) - 1) * _LINE + 17
        parts.append(
            tag(
                "text",
                {"class_": "m meta", "x": x + _PAD, "y": meta_y},
                esc(card.meta[0]),
            )
        )
        parts.append(
            tag(
                "text",
                {
                    "class_": "m meta",
                    "x": x + width - _PAD,
                    "y": meta_y,
                    "text_anchor": "end",
                },
                esc(card.meta[1]),
            )
        )
        parts.append(
            self._strip(node, x + _PAD, meta_y + 8, width - 2 * _PAD, low, high)
        )
        if card.hidden:
            badge, r = _badge(card.hidden)
            cx, cy = x + width + _STEM + r, y + card.height / 2
            parts.append(
                tag(
                    "g",
                    {"class_": "badge"},
                    tag("line", {"x1": x + width, "x2": cx - r, "y1": cy, "y2": cy}),
                    tag("circle", {"cx": cx, "cy": cy, "r": r}),
                    tag(
                        "text",
                        {
                            "class_": "m",
                            "x": cx,
                            "y": cy + 3.5,
                            "text_anchor": "middle",
                        },
                        esc(badge),
                    ),
                )
            )
        return tag(
            "g",
            {
                "class_": " ".join(classes),
                "data_node": node_id,
                "tabindex": 0,
                "role": "button",
                "aria_pressed": "true" if selected else "false",
                "aria_label": f"Node {node_id}: {self._tooltip(node, card)}",
            },
            *parts,
        )

    def _tooltip(self, node: Mapping[str, Any], card: _Card) -> str:
        if node["leaf"]:
            prediction, _, _ = self._prediction(node)
            what = f"predicts {self._prefix}{prediction}"
        else:
            what = f"{node['expression_name']} {self._branch(node, 'left')}"
        text = f"{what}; {count(node['n_samples'])} samples"
        if card.hidden:
            text += f"; {_plural(card.hidden, 'node')} below not drawn"
        return text

    # -- detail panels ----------------------------------------------------------
    def _rules(self) -> dict[int, list[tuple[int, str]]]:
        rules: dict[int, list[tuple[int, str]]] = {0: []}
        stack = [0]
        while stack:
            node = self._nodes[stack.pop()]
            if node["leaf"]:
                continue
            for side in ("left", "right"):
                child = int(node[side])
                text = f"{node['expression_name']} {self._branch(node, side)}"
                rules[child] = [*rules[int(node["id"])], (int(node["id"]), text)]
                stack.append(child)
        return rules

    def _panels(self, cards: dict[int, _Card], selected: int) -> str:
        rules = self._rules()
        splits = (n for n in self._nodes.values() if not n["leaf"])
        total = sum(float(n.get("improvement") or 0) for n in splits) or 1.0
        out = []
        for node_id, card in cards.items():
            node = card.node
            if node["leaf"]:
                question = esc(self._predicts(node))
                cells = [
                    self._samples(node),
                    self._leaf(node),
                    self._rule(rules[node_id]),
                ]
            else:
                condition = tag("span", None, esc(self._branch(node, "left")))
                question = f"{esc(node['expression_name'])} {condition}"
                cells = [
                    self._samples(node),
                    self._quality(node, total),
                    self._reads(node),
                ]
            head = _div(
                "",
                _div("skl-kicker", self._where(node, card)),
                _div("skl-q", question),
            )
            steps = "".join(
                tag("li", None, tag("button", {"type": "button", "data_go": p}, esc(t)))
                for p, t in rules[node_id]
            ) or tag("li", None, "every sample starts here")
            below = ""
            if card.hidden:
                below = _div(
                    "skl-small",
                    f"{_plural(card.hidden, 'node')} below not drawn; "
                    "raise max_depth to draw them.",
                )
            reach = _div(
                "",
                tag("h4", None, "How samples reach it"),
                tag("ol", {"class_": "skl-rules"}, steps),
                below,
            )
            attrs = {
                "class_": "skl-panel",
                "data_panel": node_id,
                "hidden": None if node_id == selected else "",
            }
            out.append(tag("section", attrs, head, _div("skl-grid", *cells), reach))
        return "".join(out)

    def _where(self, node: Mapping[str, Any], card: _Card) -> str:
        kind = "Leaf" if node["leaf"] else "Split"
        return f"{kind} · node {int(node['id'])} · depth {card.depth}"

    def _predicts(self, node: Mapping[str, Any]) -> str:
        prediction, _, _ = self._prediction(node)
        return f"predicts {self._prefix}{prediction}"

    def _samples(self, node: Mapping[str, Any]) -> str:
        share = float(node["n_samples"]) / (float(self._nodes[0]["n_samples"]) or 1.0)
        return _div(
            "",
            tag("h4", None, "Samples"),
            _div("skl-big", count(node["n_samples"])),
            _div("skl-small", f"{percent(share)} of the training samples"),
            self._shares(node),
        )

    def _leaf(self, node: Mapping[str, Any]) -> str:
        prediction, _, share = self._prediction(node)
        detail = f"{esc(self._criterion())} {impurity(node)}"
        if self._classification:
            detail = f"probability {fmt(share)} · {detail}"
        prediction = f"{self._prefix}{prediction}"
        return _div(
            "",
            tag("h4", None, "Prediction"),
            _div("skl-big", esc(prediction)),
            _div("skl-small", detail),
        )

    def _rule(self, rules: list[tuple[int, str]]) -> str:
        text = (
            f"{_plural(len(rules), 'condition')}, listed below"
            if rules
            else "none: the root is a leaf"
        )
        return _div("", tag("h4", None, "Rule"), _div("skl-small", text))

    def _quality(self, node: Mapping[str, Any], total: float) -> str:
        left = self._nodes[int(node["left"])]
        right = self._nodes[int(node["right"])]
        criterion = esc(self._criterion())
        missing = "left" if node.get("missing_go_to_left") else "right"
        improvement = float(node.get("improvement") or 0)
        return _div(
            "",
            tag("h4", None, "Split quality"),
            _div("skl-big", share_text(improvement / total)),
            _div(
                "skl-small",
                f"of the decrease in {criterion} over the whole tree<br>"
                f"{criterion} {impurity(node)} → {impurity(left)} left · "
                f"{impurity(right)} right<br>missing values go {missing}",
            ),
        )

    def _reads(self, node: Mapping[str, Any]) -> str:
        expressions = self.tree.get("expressions") or []
        index = node.get("expression")
        definition: Mapping[str, Any] = {}
        if isinstance(index, int) and 0 <= index < len(expressions):
            definition = expressions[index].get("definition") or {}
        pairs = reads(definition, self.tree.get("entity")) if definition else []
        rows = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in pairs)
        return _div(
            "",
            tag("h4", None, "What it reads"),
            tag("dl", {"class_": "skl-kv"}, rows),
        )

    def _shares(self, node: Mapping[str, Any]) -> str:
        if self._clustering:
            return ""
        if not self._classification:
            return _div("skl-small", f"mean value {fmt(node['value'][0])}")
        shares = [float(v) for v in node["value"]]
        strip = "".join(
            tag("span", {"style": f"flex:{share:.4f};background:{_color(k)}"}, "")
            for k, share in enumerate(shares)
            if share > 0
        )
        legend = " · ".join(
            f"{esc(label(c))}: {percent(s)}"
            for c, s in zip(self.tree["classes"], shares, strict=True)
        )
        return _div("skl-strip", strip) + _div("skl-small", legend)

    # -- text -------------------------------------------------------------------
    def to_text(self) -> str:
        """Return the rules of the drawn tree as text.

        The layout is the one of :func:`sklink.inspection.export_text`.
        Subtrees folded by ``max_depth`` read ``truncated branch of n nodes``.

        Returns
        -------
        text : str
        """
        lines: list[str] = []

        def walk(node_id: int, depth: int) -> None:
            node = self._nodes[node_id]
            indent = "|   " * depth + "|--- "
            if node["leaf"]:
                prediction, _, _ = self._prediction(node)
                key = self._prefix.strip() or "value"
                lines.append(f"{indent}{key}: {prediction}")
            elif self.max_depth is not None and depth >= self.max_depth:
                lines.append(f"{indent}truncated branch of {self._size(node_id)} nodes")
            else:
                for side in ("left", "right"):
                    rule = self._branch(node, side, plain=True)
                    lines.append(f"{indent}{node['expression_name']} {rule}")
                    walk(int(node[side]), depth + 1)

        walk(0, 0)
        return "\n".join(lines)
