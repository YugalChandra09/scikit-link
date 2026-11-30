"""Draw how a relational random forest or gradient boosting model fitted.

Three readings of a fitted ensemble: its score as trees are added (out of
bag, and on a test set when one is given), the size of its trees, and where
each tree asks the expressions the ensemble uses most.
"""

import math
import numbers
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sklink.plotting._common import words
from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import esc, fmt, tag, text_width, ticks, truncate

__all__ = [
    "ForestDisplay",
    "boosting_scores",
    "forest_scores",
    "gain",
    "last_score",
    "panel_title",
    "score_panel",
]

_WIDTH = 880.0
_MARGIN = 20.0
_PANEL_H = 236.0
_ROW = 22.0
_LABEL_MAX = 340.0
_COUNT_W = 56.0
_EXPR_SIZE = 12.0

_SVG_CSS = (
    "{s} .ptitle{{font-size:13px;font-weight:600;fill:var(--ink)}}"
    "{s} .grid{{stroke:var(--line)}}"
    "{s} .area{{fill:var(--pattern-tint)}}"
    "{s} .oob{{fill:none;stroke:var(--pattern);stroke-width:2;stroke-linejoin:round}}"
    "{s} .test{{fill:none;stroke:var(--ink);stroke-width:1.25;stroke-dasharray:4 4}}"
    "{s} .end{{fill:var(--pattern)}}{s} .end.t{{fill:var(--ink)}}"
    "{s} .val{{font-size:12px;fill:var(--pattern);font-family:var(--mono)}}"
    "{s} .val.t{{fill:var(--ink)}}"
    "{s} .leaf{{fill:var(--pattern-soft);stroke:var(--pattern);stroke-width:1}}"
    "{s} .med{{stroke:var(--ink);stroke-dasharray:2 3}}"
    "{s} .band{{fill:var(--soft)}}"
    "{s} .expr{{font-size:12px;fill:var(--ink);font-family:var(--mono)}}"
    "{s} .d0,{s} .d1{{fill:var(--pattern)}}"
    "{s} .d2,{s} .d3{{fill:var(--pattern-soft)}}"
    "{s} .nu{{fill:var(--line)}}"
)


def _check_scores(
    scores: Any, n_trees: int, n_iterations: int | None = None
) -> dict[str, Any] | None:
    if scores is None:
        return None
    if not isinstance(scores, Mapping):
        raise TypeError(f"scores must be a dict or None, got {type(scores).__name__}.")
    out: dict[str, Any] = {
        "metric": str(scores.get("metric") or "score"),
        "unit": "iterations" if scores.get("unit") == "iterations" else "trees",
    }
    for name in ("oob", "test", "coverage"):
        values = scores.get(name)
        if values is None:
            out[name] = None
            continue
        values = [
            None if v is None or not math.isfinite(v) else float(v) for v in values
        ]
        if name == "coverage" and None in values:
            raise ValueError("scores['coverage'] must hold finite shares.")
        if out["unit"] == "iterations" and n_iterations is not None:
            if len(values) > n_iterations:
                raise ValueError(
                    f"scores[{name!r}] has {len(values)} values and the model has "
                    f"{n_iterations} iterations."
                )
        elif len(values) > n_trees:
            raise ValueError(
                f"scores[{name!r}] has {len(values)} values and the forest has "
                f"{n_trees} trees."
            )
        out[name] = values
    if out["coverage"] is not None and len(out["coverage"]) != len(out["oob"] or []):
        raise ValueError("scores['coverage'] must have one value per out-of-bag score.")
    return out


def trees_text(n: int, unit: str = "trees") -> str:
    """Write a number of trees, or of boosting iterations with ``unit``."""
    return f"{n} {unit if n != 1 else unit[:-1]}"


def share_text(share: float) -> str:
    """Write a share as a percentage, rounded down: 99.5% is never "100%"."""
    return f"{math.floor(share * 1000) / 10:g}%"


def _tree_outputs(model: Any, X: Any) -> list[np.ndarray]:
    """Output of every tree of a forest for every row of ``X``.

    The expressions are evaluated a chunk of rows at a time, as in ``predict``.
    """
    stacked = model._chunked(
        X, lambda v: np.stack(tuple(model._tree_outputs(v)), axis=1)
    )
    return list(np.moveaxis(stacked, 1, 0))


def forest_scores(
    model: Any, X: Any = None, y: Any = None, X_test: Any = None, y_test: Any = None
) -> dict[str, Any] | None:
    """Score a fitted relational forest after each of its trees.

    ``X`` and ``y`` must be the training data, in the order given to ``fit``:
    the out-of-bag score after ``k`` trees uses, for each sample, the trees
    among the first ``k`` whose bootstrap sample left it out, and is computed
    on the samples that have at least one such tree. ``coverage`` is the
    share of samples that have one. The test score after ``k`` trees is the
    score of the forest made of the first ``k`` trees.

    Returns ``None`` when there is nothing to score.
    """
    from sklearn.metrics import accuracy_score, r2_score

    classes = getattr(model, "classes_", None)
    metric = "accuracy" if classes is not None else "R²"

    def score(target: Any, total: np.ndarray, mask: np.ndarray) -> float | None:
        if not mask.any():
            return None
        if classes is not None:
            predicted = np.asarray(classes)[np.argmax(total[mask], axis=1)]
            return float(accuracy_score(np.asarray(target)[mask], predicted))
        if mask.sum() < 2:
            return None
        return float(r2_score(np.asarray(target)[mask], total[mask, 0]))

    out: dict[str, Any] = {
        "metric": metric,
        "oob": None,
        "test": None,
        "coverage": None,
    }
    if X is not None and y is not None and model.bootstrap:
        outputs = _tree_outputs(model, X)
        n = outputs[0].shape[0]
        drawn = model.estimators_samples_
        if any(len(d) and int(np.max(d)) >= n for d in drawn):
            raise ValueError(
                "X must be the training data of the forest, in the order given "
                "to fit: it has fewer rows than the trees were drawn from."
            )
        total = np.zeros_like(outputs[0], dtype=float)
        votes = np.zeros(n)
        oob, coverage = [], []
        for out_k, inside in zip(outputs, drawn, strict=True):
            mask = np.ones(n, dtype=bool)
            mask[inside] = False
            total[mask] += out_k[mask]
            votes[mask] += 1
            voted = votes > 0
            averaged = total / np.maximum(votes, 1)[:, None]
            oob.append(score(y, averaged, voted))
            coverage.append(float(voted.mean()))
        out["oob"], out["coverage"] = oob, coverage
    if X_test is not None and y_test is not None:
        outputs = _tree_outputs(model, X_test)
        total = np.zeros_like(outputs[0], dtype=float)
        everyone = np.ones(outputs[0].shape[0], dtype=bool)
        test = []
        for k, out_k in enumerate(outputs, start=1):
            total += out_k
            test.append(score(y_test, total / k, everyone))
        out["test"] = test
    if out["oob"] is None and out["test"] is None:
        return None
    return out


def boosting_scores(
    model: Any, X_test: Any = None, y_test: Any = None
) -> dict[str, Any] | None:
    """Score a fitted gradient boosting model on held-out data by iteration.

    The score after ``k`` iterations is that of the staged predictions of the
    model made of its first ``k`` iterations.

    Returns ``None`` when there is nothing to score.
    """
    from sklearn.metrics import accuracy_score, r2_score

    if X_test is None or y_test is None:
        return None
    classes = getattr(model, "classes_", None)
    target = np.asarray(y_test)
    if classes is not None:
        test = [float(accuracy_score(target, p)) for p in model.staged_predict(X_test)]
    elif target.shape[0] < 2:
        return None
    else:
        test = [float(r2_score(target, p)) for p in model.staged_predict(X_test)]
    return {
        "metric": "accuracy" if classes is not None else "R²",
        "unit": "iterations",
        "oob": None,
        "test": test,
        "coverage": None,
    }


def _tree_stats(nodes: Sequence[Mapping[str, Any]]) -> tuple[int, int, dict[str, int]]:
    """Leaves, depth and the shallowest depth of each expression of one tree."""
    by_id = {int(n["id"]): n for n in nodes}
    depth_of = {0: 0}
    stack = [0]
    leaves, depth = 0, 0
    first: dict[str, int] = {}
    while stack:
        node_id = stack.pop()
        node = by_id[node_id]
        d = depth_of[node_id]
        depth = max(depth, d)
        if node["leaf"]:
            leaves += 1
            continue
        name = str(node.get("expression_name"))
        first[name] = min(first.get(name, d), d)
        for child in (int(node["left"]), int(node["right"])):
            depth_of[child] = d + 1
            stack.append(child)
    return leaves, depth, first


def last_score(values: Sequence[float | None] | None) -> tuple[int, float] | None:
    if not values:
        return None
    for k in range(len(values) - 1, -1, -1):
        if values[k] is not None:
            return k, float(values[k])  # type: ignore[arg-type]
    return None


def gain(
    scores: Mapping[str, Any],
    values: Sequence[float | None],
    coverage: Sequence[float | None] | None = None,
) -> str | None:
    """How much the last ten trees changed a score, in words.

    With ``coverage``, the change counts only from the first tree after
    which every sample is scored: before, the samples change with the trees.
    """
    last = last_score(values)
    if last is None or last[0] < 1:
        return None
    k, value = last
    start = max(0, k - 10)
    if coverage:
        full = next(
            (i for i, c in enumerate(coverage) if c is not None and c >= 1.0), None
        )
        if full is None:
            return None
        start = max(start, full)
    while start < k and values[start] is None:
        start += 1
    if start >= k:
        return None
    delta = value - float(values[start])  # type: ignore[arg-type]
    one = k - start == 1
    unit = str(scores.get("unit") or "trees")
    trees = f"the last {unit[:-1]}" if one else f"the last {k - start} {unit}"

    def verb(word: str) -> str:
        return f"{word}s" if one else word

    if scores["metric"] == "accuracy":
        amount, unit, least = f"{abs(delta) * 100:.1f}", " points", "0.1 points"
    else:
        amount, unit, least = f"{abs(delta):.3f}", "", "0.001"
    if float(amount) == 0:
        return f"{trees} {verb('change')} it by less than {least}"
    return f"{trees} {verb('add' if delta > 0 else 'lose')} {amount}{unit}"


def panel_title(
    x: float,
    y: float,
    title: str,
    note: str | Sequence[str],
    width: float | None = None,
) -> str:
    """Return the title of a panel and its notes below it, one per line.

    With ``width``, each note is cut to it.
    """
    out = tag("text", {"class_": "ptitle", "x": x, "y": y + 14}, esc(title))
    for i, line in enumerate([note] if isinstance(note, str) else note):
        if width is not None:
            # The notes are in 11px monospace, 0.6 em a cell.
            line = truncate(line, max(10, int((width - 2) / (11 * 0.6))))
        out += tag("text", {"class_": "lbl", "x": x, "y": y + 30 + 14 * i}, esc(line))
    return out


def score_panel(scores: Mapping[str, Any], x: float, y: float, width: float) -> str:
    """Draw the scores of a forest after each tree, as in ``forest_scores``."""
    metric = scores["metric"]
    unit = str(scores.get("unit") or "trees")
    oob, test = scores["oob"], scores["test"]
    n = max(len(oob or []), len(test or []))
    notes = []
    coverage = scores.get("coverage")
    change = gain(scores, oob, coverage) if oob else None
    if change:
        notes.append(change)
    if coverage:
        full = next((k for k, c in enumerate(coverage) if c >= 1.0), None)
        if full is not None:
            notes.append(f"every sample scored after {trees_text(full + 1)}")
        else:
            notes.append(f"{share_text(coverage[-1])} of the samples scored")
    title = (
        f"Out-of-bag {metric} by number of trees"
        if last_score(oob)
        else f"Test {metric} by number of {unit}"
    )
    parts = [panel_title(x, y, title, notes, width)]
    px, pw = x + 40, width - 40 - 96
    # A second note line takes the top of the plot.
    extra = 14.0 * max(0, len(notes) - 1)
    py, ph = y + 52 + extra, 150.0 - extra
    values = [v for series in (oob, test) if series for v in series if v is not None]
    if not values:
        return tag("g", {"class_": "curve"}, *parts)
    low, high = min(values), max(values)
    if high - low < 1e-9:
        low, high = low - 0.05, high + 0.05
    pad = (high - low) * 0.08
    low, high = low - pad, high + pad
    if metric == "accuracy":
        low, high = max(0.0, low), min(1.0, high)

    def sx(k: int) -> float:
        return float(px + (pw * k / (n - 1) if n > 1 else pw / 2))

    def sy(v: float) -> float:
        return float(py + ph - (v - low) / (high - low) * ph)

    for t in ticks(low, high, 4):
        if low <= t <= high:
            parts.append(
                tag(
                    "line",
                    {
                        "class_": "grid",
                        "x1": px,
                        "x2": px + pw,
                        "y1": round(sy(t), 1),
                        "y2": round(sy(t), 1),
                    },
                )
            )
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": px - 8,
                        "y": round(sy(t) + 4, 1),
                        "text_anchor": "end",
                    },
                    fmt(t),
                )
            )
    # Round ticks, and the ends; a round tick too close to an end is dropped.
    room = text_width(str(n), 11) + 8
    marks = sorted(
        {1, n}
        | {
            int(t)
            for t in ticks(1, n, 4)
            if t == int(t)
            and all(abs(sx(int(t) - 1) - sx(end - 1)) >= room for end in (1, n))
        }
    )
    for k in marks:
        if 1 <= k <= n:
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(sx(k - 1), 1),
                        "y": py + ph + 16,
                        "text_anchor": "middle",
                    },
                    str(k),
                )
            )
    parts.append(
        tag(
            "text",
            {
                "class_": "lbl",
                "x": px + pw,
                "y": py + ph + 30,
                "text_anchor": "end",
            },
            unit,
        )
    )
    ends: list[tuple[float, str, str]] = []
    for series, cls, name in ((oob, "oob", "OOB"), (test, "test", "test")):
        if not series:
            continue
        points = [(sx(k), sy(v)) for k, v in enumerate(series) if v is not None]
        if not points:
            continue
        line = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in points)
        if cls == "oob":
            floor = f"{py + ph:.1f}"
            area = f"{line}L{points[-1][0]:.1f} {floor}L{points[0][0]:.1f} {floor}Z"
            parts.append(tag("path", {"class_": "area", "d": area}))
        parts.append(tag("path", {"class_": cls, "d": line}))
        last = last_score(series)
        assert last is not None
        ex, ey = points[-1]
        parts.append(
            tag(
                "circle",
                {
                    "class_": "end" if cls == "oob" else "end t",
                    "cx": round(ex, 1),
                    "cy": round(ey, 1),
                    "r": 3.5,
                },
                tag(
                    "title",
                    None,
                    esc(
                        f"{name} {metric} after {trees_text(last[0] + 1, unit)}: "
                        f"{fmt(last[1])}"
                    ),
                ),
            )
        )
        ends.append((ey, cls, f"{name} {fmt(last[1])}"))
    ends.sort()
    placed: list[float] = []
    for ey, cls, text in ends:
        ty = ey + 4
        if placed and ty - placed[-1] < 14:
            ty = placed[-1] + 14
        placed.append(ty)
        parts.append(
            tag(
                "text",
                {
                    "class_": "val" if cls == "oob" else "val t",
                    "x": round(px + pw + 10, 1),
                    "y": round(ty, 1),
                },
                esc(text),
            )
        )
    return tag("g", {"class_": "curve"}, *parts)


class ForestDisplay(Display):
    """How a relational random forest or gradient boosting model fitted.

    The figure has three parts. The score of the forest as trees are added:
    out of bag when the training data are given, and on a test set when one
    is given, to see whether more trees would still help. The number of leaves
    of each tree, one dot per tree (bars when the trees are too many to
    stack), with the median. And a matrix of the
    expressions most trees ask, one column per tree: a dot is bigger and
    stronger the closer to the root the tree first asks the expression.

    A gradient boosting model is drawn the same way, its trees in the order
    they were fitted (one per class and iteration for more than two classes),
    with its test score by iteration.

    Parameters
    ----------
    forest : dict
        Output of :func:`sklink.inspection.export_dict` for a fitted relational
        forest or gradient boosting model. Only the estimator name, the task,
        the parameters and the nodes of the trees are kept.
    scores : dict or None, default=None
        Scores after each tree, as returned by :meth:`from_estimator` in
        ``to_dict()["data"]["scores"]``: ``"metric"``, ``"oob"``, ``"test"``
        and ``"coverage"`` (the share of training samples with an
        out-of-bag tree), each a list with one value per tree or ``None``,
        and ``"unit"``: ``"trees"``, or ``"iterations"`` for boosting.
    top : int, default=12
        Number of expressions in the matrix, those asked by most trees.

    Raises
    ------
    ValueError
        If ``forest`` is not the export of a forest or gradient boosting
        model, a list of ``scores`` is longer than the forest (than its
        iterations, for ``"unit": "iterations"``) or ``top`` is not a
        positive int.

    See Also
    --------
    TreeDisplay : One tree, node by node.
    ImportanceDisplay : The importance of tables, columns and primitives.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.ensemble import RelationalRandomForestClassifier
    >>> from sklink.plotting import ForestDisplay
    >>> shop = load_shop()
    >>> forest = RelationalRandomForestClassifier(
    ...     shop.database, entity="customers", key=0, n_estimators=5,
    ...     max_depth=2, random_state=0,
    ... ).fit(shop.X, shop.y)
    >>> display = ForestDisplay.from_estimator(forest, shop.X, shop.y)
    >>> print(display.to_text().splitlines()[0])
    Relational random forest classifier: 5 trees, max_depth 2
    """

    _kind = "forest"

    def __init__(
        self,
        forest: Mapping[str, Any],
        *,
        scores: Mapping[str, Any] | None = None,
        top: int = 12,
    ) -> None:
        estimators = forest.get("estimators") if isinstance(forest, Mapping) else None
        n_iterations = forest.get("n_iterations") if estimators else None
        if estimators and all(isinstance(e, Sequence) for e in estimators):
            # A boosting export lists the trees of each iteration.
            n_iterations = len(estimators)
            estimators = [tree for iteration in estimators for tree in iteration]
        if not estimators or any("nodes" not in e for e in estimators):
            raise ValueError(
                "forest must be the output of sklink.inspection.export_dict for a "
                "fitted relational forest or gradient boosting model, with its "
                "'estimators'."
            )
        if n_iterations is not None:
            if (
                isinstance(n_iterations, bool)
                or not isinstance(n_iterations, numbers.Integral)
                or n_iterations < 1
                or len(estimators) % n_iterations
            ):
                raise ValueError(
                    "forest['n_iterations'] must be a positive int that divides "
                    f"the {len(estimators)} trees, got {n_iterations!r}."
                )
            n_iterations = int(n_iterations)
        given: Any = top  # numpy integers too
        if (
            isinstance(given, bool)
            or not isinstance(given, numbers.Integral)
            or given < 1
        ):
            raise ValueError(f"top must be a positive int, got {top!r}.")
        top = int(given)
        params = forest.get("params") or {}
        self.forest = {
            "estimator": forest.get("estimator", "RelationalRandomForest"),
            "task": forest.get("task"),
            "params": {
                k: params[k]
                for k in (
                    "n_estimators",
                    "max_depth",
                    "max_features",
                    "bootstrap",
                    "learning_rate",
                )
                if k in params
            },
            "n_iterations": n_iterations,
            "estimators": [
                {"nodes": [{k: n[k] for k in _NODE_KEYS if k in n} for n in e["nodes"]]}
                for e in estimators
            ],
        }
        self.scores = _check_scores(scores, len(estimators), n_iterations)
        self.top = top
        stats = [_tree_stats(e["nodes"]) for e in self.forest["estimators"]]
        self._leaves = [s[0] for s in stats]
        self._depths = [s[1] for s in stats]
        self._first = [s[2] for s in stats]

    @classmethod
    def from_estimator(
        cls,
        estimator: Any,
        X: Any = None,
        y: Any = None,
        *,
        X_test: Any = None,
        y_test: Any = None,
        top: int = 12,
    ) -> "ForestDisplay":
        """Draw a fitted relational forest.

        Parameters
        ----------
        estimator : relational forest or gradient boosting model
            A fitted relational random forest or gradient boosting model, a
            :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted
            search whose ``best_estimator_`` is one.
        X, y : DataFrame or array-like, default=None
            The training data, in the order given to ``fit``, for the
            out-of-bag score after each tree. It needs the database, so a
            detached model must be rebound, and ``bootstrap=True``. A boosting
            model has no out-of-bag score and does not use them.
        X_test, y_test : DataFrame or array-like, default=None
            Held-out data, for the score of the first ``k`` trees, or of the
            first ``k`` iterations of a boosting model.
        top : int, default=12
            Number of expressions in the matrix.

        Returns
        -------
        display : ForestDisplay

        Raises
        ------
        TypeError
            If ``estimator`` is not a relational forest or gradient boosting
            model.
        sklearn.exceptions.NotFittedError
            If it is not fitted.
        """
        from sklink.inspection import export_dict
        from sklink.inspection._common import BOOSTINGS, FORESTS, resolve

        model, before = resolve(estimator, (*FORESTS, *BOOSTINGS), "ForestDisplay")
        for step in before:
            X = None if X is None else step.transform(X)
            X_test = None if X_test is None else step.transform(X_test)
        if isinstance(model, BOOSTINGS):
            scores = boosting_scores(model, X_test, y_test)
        else:
            scores = forest_scores(model, X, y, X_test, y_test)
        return cls(export_dict(model), scores=scores, top=top)

    def _view(self) -> dict[str, Any]:
        return {"forest": self.forest, "scores": self.scores, "top": self.top}

    def _summary(self) -> str:
        return f"{len(self._leaves)} trees"

    # -- reading ----------------------------------------------------------------
    def _usage(self) -> list[tuple[str, list[int | None]]]:
        names: dict[str, list[int | None]] = {}
        for i, first in enumerate(self._first):
            for name, depth in first.items():
                names.setdefault(name, [None] * len(self._first))[i] = depth
        return sorted(
            names.items(),
            key=lambda item: (
                -sum(d is not None for d in item[1]),
                statistics.fmean(d for d in item[1] if d is not None),
                item[0],
            ),
        )

    def _heading(self) -> str:
        n = len(self._leaves)
        text = f"{words(str(self.forest['estimator']))}: "
        iterations = self.forest.get("n_iterations")
        if iterations is not None and iterations != n:
            text += f"{trees_text(iterations, 'iterations')}, "
        text += trees_text(n)
        max_depth = self.forest["params"].get("max_depth")
        if max_depth is not None:
            text += f", max_depth {max_depth}"
        return text

    def to_text(self) -> str:
        """Return a plain-text summary of the figure."""
        lines = [self._heading()]
        leaves = self._leaves
        lines.append(
            f"leaves per tree: median {fmt(statistics.median(leaves))} "
            f"({min(leaves)} to {max(leaves)}); depth median "
            f"{fmt(statistics.median(self._depths))}"
        )
        if self.scores:
            metric = self.scores["metric"]
            for name, title in (("oob", "out-of-bag"), ("test", "test")):
                last = last_score(self.scores[name])
                if last is None:
                    continue
                unit = self.scores.get("unit", "trees")
                line = (
                    f"{title} {metric} {fmt(last[1])} after "
                    f"{trees_text(last[0] + 1, unit)}"
                )
                coverage = self.scores.get("coverage") if name == "oob" else None
                if coverage and coverage[last[0]] < 1.0:
                    line += f", on {share_text(coverage[last[0]])} of the samples"
                change = gain(self.scores, self.scores[name], coverage)
                if change:
                    line += f" ({change})"
                lines.append(line)
        usage = self._usage()
        if usage:
            lines.append("expressions asked by most trees:")
            n = len(self._first)
            for name, depths in usage[: self.top]:
                used = sum(d is not None for d in depths)
                roots = sum(d == 0 for d in depths)
                tail = f", at the root of {roots}" if roots else ""
                lines.append(f"  {name}: {used}/{n} trees{tail}")
        return "\n".join(lines)

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        parts: list[str] = []
        top = 4.0
        has_curve = bool(
            self.scores
            and (last_score(self.scores["oob"]) or last_score(self.scores["test"]))
        )
        if has_curve:
            assert self.scores is not None
            parts.append(score_panel(self.scores, _MARGIN, top, 500.0))
            parts.append(self._leaf_plot(560.0, top, 300.0))
        else:
            parts.append(self._leaf_plot(_MARGIN, top, _WIDTH - 2 * _MARGIN))
        matrix, width, height = self._matrix(top + _PANEL_H + 12)
        parts.append(matrix)
        width = max(_WIDTH, width)
        n = len(self._leaves)
        return Figure(
            width=width,
            height=top + _PANEL_H + 12 + height,
            body="".join(parts),
            label=f"{self._kind_name().capitalize()} of {trees_text(n)}: scores, "
            "tree sizes and expression use",
            kicker=words(str(self.forest["estimator"])),
            title=f"How the {self._kind_name()} fitted",
            subtitle=self._heading(),
            svg_css=_SVG_CSS,
            natural_size=width > _WIDTH,
        )

    def _kind_name(self) -> str:
        boosting = self.forest.get("n_iterations") is not None
        return "boosted model" if boosting else "forest"

    def _leaf_plot(self, x: float, y: float, width: float) -> str:
        values = self._leaves
        median = statistics.median(values)
        title = "Leaves per tree"
        low_d, high_d = min(self._depths), max(self._depths)
        depth = (
            f"depth {low_d} in every tree"
            if low_d == high_d
            else f"depth {low_d} to {high_d}"
        )
        note = f"one dot per tree · {depth}"
        parts = [panel_title(x, y, title, note, width)]
        low, high = min(values), max(values)
        span = high - low + 1
        step = max(1, math.ceil(span / 36))
        n_bins = math.ceil(span / step)
        px, pw = x + 8, width - 16
        base = y + _PANEL_H - 40
        column = pw / max(n_bins, 1)
        stacks: dict[int, list[int]] = {}
        for i, v in enumerate(values):
            stacks.setdefault((v - low) // step, []).append(i)
        tallest = max(len(s) for s in stacks.values())

        def sx(value: float) -> float:
            # Within its bin, not at the bin of the next value.
            return px + (value - low + 0.5) / step * column

        room = base - y - 66
        r = min(6.0, column / 2 - 0.5, room / (2 * tallest))
        for b, trees in sorted(stacks.items()):
            cx = px + (b + 0.5) * column
            start = low + b * step
            leaves = str(start) if step == 1 else f"{start} to {start + step - 1}"
            if r < 1.5:
                # Too many trees to stack as dots: one bar per bin.
                h = room * len(trees) / tallest
                parts.append(
                    tag(
                        "rect",
                        {
                            "class_": "leaf",
                            "x": round(cx - column / 2 + 0.5, 1),
                            "y": round(base - h, 1),
                            "width": round(max(1.0, column - 1), 1),
                            "height": round(h, 1),
                            "rx": 1.5,
                        },
                        tag(
                            "title",
                            None,
                            esc(f"{len(trees)} trees with {leaves} leaves"),
                        ),
                    )
                )
                continue
            for level, i in enumerate(trees):
                cy = base - r - level * 2 * r
                amount = f"{values[i]} leaves, depth {self._depths[i]}"
                parts.append(
                    tag(
                        "circle",
                        {
                            "class_": "leaf",
                            "cx": round(cx, 1),
                            "cy": round(cy, 1),
                            "r": round(r - 0.4, 2),
                        },
                        tag("title", None, esc(f"tree {i}: {amount}")),
                    )
                )
        if r < 1.5:
            parts[0] = panel_title(
                x, y, title, f"trees per leaf count · {depth}", width
            )
        mx = sx(median)
        parts.append(
            tag(
                "line",
                {
                    "class_": "med",
                    "x1": round(mx, 1),
                    "x2": round(mx, 1),
                    "y1": y + 46,
                    "y2": base,
                },
            )
        )
        label = f"median {fmt(median)}"
        at_end = mx + 6 + text_width(label, 11) > px + pw
        parts.append(
            tag(
                "text",
                {
                    "class_": "lbl",
                    "x": round(mx - 6 if at_end else mx + 6, 1),
                    "y": y + 56,
                    "text_anchor": "end" if at_end else None,
                },
                label,
            )
        )
        parts.append(
            tag(
                "line",
                {
                    "class_": "rule",
                    "x1": px,
                    "x2": px + pw,
                    "y1": base + 0.5,
                    "y2": base + 0.5,
                },
            )
        )
        for t in ticks(low, high, 5):
            if t == int(t) and low <= t <= high:
                parts.append(
                    tag(
                        "text",
                        {
                            "class_": "lbl",
                            "x": round(sx(t), 1),
                            "y": base + 16,
                            "text_anchor": "middle",
                        },
                        fmt(t),
                    )
                )
        parts.append(
            tag(
                "text",
                {"class_": "lbl", "x": px + pw, "y": base + 30, "text_anchor": "end"},
                "leaves",
            )
        )
        return tag("g", {"class_": "dots leaves"}, *parts)

    def _matrix(self, y: float) -> tuple[str, float, float]:
        usage = self._usage()
        n = len(self._first)
        rows = usage[: self.top]
        parts = [
            panel_title(
                _MARGIN,
                y,
                "Where each expression is asked",
                "one column per tree · bigger, stronger dots are closer to the root",
            )
        ]
        if not rows:
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": _MARGIN, "y": y + 54},
                    "no tree asks a question: every tree is a single leaf",
                )
            )
            return tag("g", None, *parts), _WIDTH, 70.0
        cells = int(_LABEL_MAX // (_EXPR_SIZE * 0.6))
        labels = [truncate(name, cells) for name, _ in rows]
        label_w = max(text_width(t, _EXPR_SIZE) for t in labels)
        gx = _MARGIN + label_w + 14
        cell = (_WIDTH - gx - 12 - _COUNT_W - _MARGIN) / n
        cell = max(6.0, min(18.0, cell))
        grid_w = cell * n
        width = gx + grid_w + 12 + _COUNT_W + _MARGIN
        top = y + 58
        label_every = next(
            s
            for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 10**9)
            if s * cell >= 26
        )
        parts.append(
            tag(
                "text",
                {"class_": "lbl", "x": gx - 8, "y": top - 8, "text_anchor": "end"},
                "tree",
            )
        )
        for i in range(0, n, label_every):
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(gx + (i + 0.5) * cell, 1),
                        "y": top - 8,
                        "text_anchor": "middle",
                    },
                    str(i),
                )
            )
        radius = {
            0: cell / 2 - 0.8,
            1: (cell / 2 - 0.8) * 0.78,
            2: (cell / 2 - 0.8) * 0.6,
        }
        for r_i, ((name, depths), text) in enumerate(zip(rows, labels, strict=True)):
            ry = top + r_i * _ROW
            cy = ry + _ROW / 2
            row = []
            if r_i % 2 == 0:
                row.append(
                    tag(
                        "rect",
                        {
                            "class_": "band",
                            "x": gx - 4,
                            "y": ry + 1,
                            "width": round(grid_w + 8, 1),
                            "height": _ROW - 2,
                            "rx": 3,
                        },
                    )
                )
            row.append(
                tag(
                    "text",
                    {
                        "class_": "expr",
                        "x": gx - 10,
                        "y": round(cy + 4, 1),
                        "text_anchor": "end",
                    },
                    tag("title", None, esc(name)),
                    esc(text),
                )
            )
            for i, d in enumerate(depths):
                cx = round(gx + (i + 0.5) * cell, 1)
                if d is None:
                    row.append(
                        tag(
                            "circle",
                            {"class_": "nu", "cx": cx, "cy": round(cy, 1), "r": 1.2},
                        )
                    )
                    continue
                r = radius.get(d, (cell / 2 - 0.8) * 0.45)
                row.append(
                    tag(
                        "circle",
                        {
                            "class_": f"d{min(d, 3)}",
                            "cx": cx,
                            "cy": round(cy, 1),
                            "r": round(max(1.6, r), 2),
                        },
                        tag("title", None, esc(f"tree {i} asks {name} at depth {d}")),
                    )
                )
            used = sum(d is not None for d in depths)
            row.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(gx + grid_w + 12 + _COUNT_W, 1),
                        "y": round(cy + 4, 1),
                        "text_anchor": "end",
                    },
                    f"{used}/{n}",
                )
            )
            parts.append(tag("g", {"class_": "row"}, *row))
        bottom = top + len(rows) * _ROW + 18
        legend_x = gx
        r0 = min(5.5, radius[0])
        for cls, r, text in (
            ("d0", r0, "root"),
            ("d1", r0 * 0.78, "depth 1"),
            ("d2", r0 * 0.6, "depth 2"),
            ("d3", r0 * 0.45, "deeper"),
            ("nu", 1.2, "not asked"),
        ):
            parts.append(
                tag(
                    "circle",
                    {
                        "class_": cls,
                        "cx": round(legend_x + 6, 1),
                        "cy": round(bottom - 4, 1),
                        "r": round(r, 2),
                    },
                )
            )
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(legend_x + 16, 1),
                        "y": round(bottom, 1),
                    },
                    text,
                )
            )
            legend_x += 30 + text_width(text, 11)
        if len(usage) > len(rows):
            rest = len(usage) - len(rows)
            bottom += 20
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": gx, "y": round(bottom, 1)},
                    f"+{rest} more expressions, asked by as many trees or fewer",
                )
            )
        return tag("g", {"class_": "matrix"}, *parts), width, bottom - y + 12


_NODE_KEYS = ("id", "leaf", "left", "right", "expression_name")
