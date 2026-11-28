"""Draw why one sample got its prediction."""

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from sklink.plotting._common import category_set, label
from sklink.plotting._display import Display, Figure, key
from sklink.plotting._svg import esc, fmt, percent, tag, truncate, wrap
from sklink.plotting._theme import N_CLASS_COLORS

__all__ = ["ExplanationDisplay"]

_WIDTH = 880.0
_TEXT_X = 44.0
_WRAP = 56
_AXIS_X = 520.0
_AXIS_W = 340.0
_MAX_ROWS = 12

_SVG_CSS = (
    "{s} .num{{font-size:12px;font-weight:600;fill:var(--muted)}}"
    "{s} .expr{{font-size:12px;fill:var(--ink)}}"
    "{s} .how{{font-size:11px;fill:var(--muted)}}"
    "{s} .how .v{{fill:var(--ink);font-weight:600}}"
    "{s} .side{{fill:var(--pattern-tint)}}"
    "{s} .axis{{stroke:var(--line);stroke-width:2}}"
    "{s} .cut{{stroke:var(--ink);stroke-width:1.25}}"
    "{s} .diamond{{fill:var(--sample);stroke:var(--ink);stroke-width:1}}"
    "{s} .stem{{stroke:var(--pattern-soft);stroke-width:2;stroke-linecap:round}}"
    "{s} .head{{fill:var(--pattern)}}"
    "{s} .big{{font-family:var(--serif);font-size:30px;fill:var(--ink)}}"
    "{s} .kick{{font-size:10.5px;letter-spacing:.08em;fill:var(--muted)}}"
)


class ExplanationDisplay(Display):
    """Why one sample got its prediction.

    For a tree, each question on the decision path of the sample is a row: the
    expression, the value computed for the sample from the database, and, for
    numeric questions, a number line with the threshold, the side the sample
    took and the sample itself in coral. For a forest or a gradient boosting
    model, each row is one of the expressions its trees asked about, with its
    share of the paths and the number of trees that asked; for boosting, also
    the signed effect of the expression on the raw prediction (the log-odds of
    the last class for two classes, the score of the predicted class for more,
    the predicted value for a regressor). The predicted class probabilities,
    the predicted value or the cluster close the figure.

    Parameters
    ----------
    explanation : dict
        One entry of :func:`sklink.inspection.explain`.
    classes : list or None, default=None
        Class labels of a classifier, in the order of ``value``. ``None`` for a
        regressor.
    n_estimators : int or None, default=None
        Number of trees of a forest or a boosting model, to read ``n_trees``
        against.

    Raises
    ------
    ValueError
        If ``explanation`` is not an entry of
        :func:`~sklink.inspection.explain`, or ``classes`` does not match its
        ``"value"``.

    See Also
    --------
    sklink.inspection.explain : The same explanation as a dictionary.
    TreeDisplay : The whole tree, with the decision path of one sample.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.plotting import ExplanationDisplay
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> display = ExplanationDisplay.from_estimator(tree, shop.X, sample=0)
    >>> print(display.to_text())
    sample 0: class 1
      1. count(orders) = 5 > 2.5, goes right
    """

    _kind = "explanation"

    def __init__(
        self,
        explanation: Mapping[str, Any],
        *,
        classes: Sequence[Any] | None = None,
        n_estimators: int | None = None,
    ) -> None:
        if "path" not in explanation and "contributions" not in explanation:
            raise ValueError(
                "explanation must be one entry of sklink.inspection.explain, with "
                "'path' (a tree) or 'contributions' (a forest)."
            )
        if classes is not None and len(classes) != len(explanation["value"]):
            raise ValueError(
                f"classes has {len(classes)} labels and the explanation has "
                f"{len(explanation['value'])} probabilities."
            )
        self.explanation = dict(explanation)
        self.classes = None if classes is None else list(classes)
        self.n_estimators = n_estimators

    @classmethod
    def from_estimator(
        cls, estimator: Any, X: Any, *, sample: int = 0
    ) -> "ExplanationDisplay":
        """Explain the prediction of one row of ``X``.

        Parameters
        ----------
        estimator : relational tree, forest or gradient boosting model
            A fitted relational tree (also a clustering tree), forest or
            gradient boosting model, a
            :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted
            search whose ``best_estimator_`` is one. It needs its database: a
            detached model must be rebound.
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.
        sample : int, default=0
            Position of the row of ``X`` to explain.

        Returns
        -------
        display : ExplanationDisplay

        Raises
        ------
        ValueError
            If ``sample`` is not a position of a row of ``X``.
        TypeError
            If ``estimator`` is not a relational tree, forest or gradient
            boosting model.
        sklearn.exceptions.NotFittedError
            If it is not fitted.
        sklink.exceptions.DetachedDatabaseError
            If the model was detached from its database.
        """
        from sklink.inspection import explain
        from sklink.inspection._common import BOOSTINGS, FORESTS, MODELS, resolve

        model, _ = resolve(estimator, (*MODELS, *BOOSTINGS), "ExplanationDisplay")
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        given: Any = sample  # NumPy integers are accepted too.
        if (
            isinstance(given, bool)
            or not isinstance(given, numbers.Integral)
            or not 0 <= int(given) < n
        ):
            raise ValueError(f"sample must be an int in [0, {n}), got {sample!r}.")
        sample = int(sample)
        row = (
            X.iloc[sample : sample + 1]
            if hasattr(X, "iloc")
            else X[sample : sample + 1]
        )
        explanation = explain(estimator, row, max_samples=1)[0]
        explanation["sample"] = sample
        classes = (
            None
            if hasattr(model, "leaf_to_cluster_")
            else getattr(model, "classes_", None)
        )
        return cls(
            explanation,
            classes=None
            if classes is None
            else [c.item() if hasattr(c, "item") else c for c in classes],
            n_estimators=(
                int(model.estimators_.size)
                if isinstance(model, BOOSTINGS)
                else len(model.estimators_)
                if isinstance(model, FORESTS)
                else None
            ),
        )

    def _view(self) -> dict[str, Any]:
        return {
            "explanation": self.explanation,
            "classes": self.classes,
            "n_estimators": self.n_estimators,
        }

    @property
    def _forest(self) -> bool:
        return "contributions" in self.explanation

    def _summary(self) -> str:
        sample = self.explanation.get("sample", 0)
        if self._forest:
            return (
                f"sample {sample}, {len(self.explanation['contributions'])} expressions"
            )
        return f"sample {sample}, {len(self.explanation['path'])} questions"

    def _prediction(self) -> str:
        prediction = self.explanation["prediction"]
        if "cluster" in self.explanation:
            return f"cluster {self.explanation['cluster']}"
        if self.classes is None:
            return fmt(prediction)
        return f"class {label(prediction)}"

    def _effect(self, item: Mapping[str, Any]) -> str:
        """Signed effect of a boosting contribution on the raw prediction."""
        effect = item.get("effect")
        if effect is None:
            return ""
        # One entry per class for more than two classes: show the predicted
        # one, the most probable as in predict, whatever its label.
        values = self.explanation["value"]
        k = max(range(len(values)), key=lambda j: values[j]) if len(effect) > 1 else 0
        # A classifier's value holds its class probabilities; with two
        # classes the raw prediction is the log-odds of the last one.
        unit = " log-odds" if len(effect) == 1 and len(values) > 1 else ""
        return f"{float(effect[k]):+.3g}{unit}"

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        rows: list[str] = []
        y = 8.0
        if self._forest:
            items = self.explanation["contributions"]
            top = max((float(c["contribution"]) for c in items), default=1.0) or 1.0
            rows.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": _AXIS_X, "y": y + 4},
                    "share of the decision paths",
                )
            )
            y += 6
            for i, item in enumerate(items[:_MAX_ROWS]):
                row, height = self._contribution_row(i, item, y, top)
                rows.append(row)
                y += height
            rest = items[_MAX_ROWS:]
            if rest:
                share = sum(float(c["contribution"]) for c in rest)
                rows.append(
                    tag(
                        "text",
                        {"class_": "lbl", "x": _TEXT_X, "y": y + 18},
                        esc(
                            f"+ {len(rest)} more expressions, {percent(share)} together"
                        ),
                    )
                )
                y += 30
        else:
            for i, step in enumerate(self.explanation["path"]):
                row, height = self._step_row(i, step, y)
                rows.append(row)
                y += height
        verdict, height = self._verdict(y + 8)
        rows.append(verdict)
        sample = self.explanation.get("sample", 0)
        if self._forest:
            title = "What this prediction rests on"
            n_items = len(self.explanation["contributions"])
            subtitle = f"sample {sample} · {n_items} expressions"
            if self.n_estimators:
                subtitle += f" · {self.n_estimators} trees"
        else:
            title = "Why this prediction"
            subtitle = (
                f"sample {sample} · {len(self.explanation['path'])} questions · "
                f"leaf {self.explanation['leaf']}"
            )
        return Figure(
            width=_WIDTH,
            height=y + 8 + height,
            body="".join(rows),
            label=f"Explanation of the prediction for sample {sample}",
            kicker="Explanation of one sample",
            title=title,
            subtitle=subtitle,
            svg_css=_SVG_CSS,
            tools=key("var(--sample)", "this sample")
            + ("" if self._forest else key("var(--pattern-soft)", "side it takes")),
        )

    def _step_row(self, i: int, step: Mapping[str, Any], y: float) -> tuple[str, float]:
        lines = wrap(str(step["expression"]), _WRAP)
        height = max(64.0, 18 + len(lines) * 16 + 24)
        parts = [
            tag(
                "line",
                {
                    "class_": "rule",
                    "x1": 0,
                    "x2": _WIDTH,
                    "y1": y + height,
                    "y2": y + height,
                },
            )
        ]
        parts.append(
            tag("text", {"class_": "m num", "x": 8, "y": y + 24}, f"{i + 1:02d}")
        )
        for k, line in enumerate(lines):
            parts.append(
                tag(
                    "text",
                    {"class_": "m expr", "x": _TEXT_X, "y": y + 24 + k * 16},
                    esc(line),
                )
            )
        how_y = y + 24 + len(lines) * 16 + 2
        value = step["value"]
        how: tuple[str, ...]
        if step.get("missing"):
            how = (
                tag("tspan", {"class_": "v"}, "missing"),
                f" · learned to go {step['branch']}",
            )
        elif step.get("categories") is not None:
            categories = category_set(step["categories"], 4)
            how = (
                "value ",
                tag("tspan", {"class_": "v"}, esc(truncate(label(value), 24))),
                esc(f" {step['operator']} {categories} · goes {step['branch']}"),
            )
        elif step.get("threshold") is None:
            # A split on presence only, which has no threshold.
            how = (
                "value ",
                tag("tspan", {"class_": "v"}, esc(truncate(fmt(value), 24))),
                esc(f" {step['operator']} · goes {step['branch']}"),
            )
        else:
            how = (
                "value ",
                tag("tspan", {"class_": "v"}, esc(fmt(value))),
                esc(f" {step['operator']} {fmt(step['threshold'])}"),
                esc(f" · goes {step['branch']}"),
            )
        parts.append(tag("text", {"class_": "m how", "x": _TEXT_X, "y": how_y}, *how))
        if (
            step.get("threshold") is not None
            and not step.get("missing")
            and isinstance(value, numbers.Real)
            and math.isfinite(value)
        ):
            parts.append(
                self._number_line(
                    float(value),
                    float(step["threshold"]),
                    step["branch"],
                    y + height / 2 - 4,
                )
            )
        return tag("g", None, *parts), height

    def _number_line(
        self, value: float, threshold: float, branch: str, mid: float
    ) -> str:
        span = max(abs(value - threshold), abs(threshold) * 0.25, 0.05)
        low, high = (
            min(value, threshold) - span * 0.9,
            max(value, threshold) + span * 0.9,
        )

        def x(v: float) -> float:
            return round(_AXIS_X + (v - low) / (high - low) * _AXIS_W, 1)

        cut, at = x(threshold), x(value)
        side = (
            (cut, _AXIS_X + _AXIS_W - cut)
            if branch == "right"
            else (_AXIS_X, cut - _AXIS_X)
        )
        end = _AXIS_X + _AXIS_W

        def anchor(px: float) -> str:
            return (
                "end" if px > end - 30 else "start" if px < _AXIS_X + 30 else "middle"
            )

        return tag(
            "g",
            None,
            tag(
                "rect",
                {
                    "class_": "side",
                    "x": side[0],
                    "y": mid - 7,
                    "width": round(side[1], 1),
                    "height": 14,
                },
            ),
            tag(
                "line",
                {"class_": "axis", "x1": _AXIS_X, "x2": end, "y1": mid, "y2": mid},
            ),
            tag(
                "line",
                {"class_": "cut", "x1": cut, "x2": cut, "y1": mid - 13, "y2": mid + 13},
            ),
            tag(
                "text",
                {"class_": "lbl", "x": cut, "y": mid + 26, "text_anchor": anchor(cut)},
                esc(f"split {fmt(threshold)}"),
            ),
            tag("path", {"class_": "diamond", "d": f"M{at} {mid - 8}l8 8l-8 8l-8 -8z"}),
            tag(
                "text",
                {
                    "class_": "m smp",
                    "x": at,
                    "y": mid - 13,
                    "font_size": "11",
                    "text_anchor": anchor(at),
                },
                esc(fmt(value)),
            ),
        )

    def _contribution_row(
        self, i: int, item: Mapping[str, Any], y: float, top: float
    ) -> tuple[str, float]:
        lines = wrap(str(item["expression"]), _WRAP)
        height = max(52.0, 18 + len(lines) * 16 + 20)
        n_trees = int(item["n_trees"])
        trees = f" · asked by {n_trees}" + (
            f" of {self.n_estimators} trees"
            if self.n_estimators
            else f" tree{'s' if n_trees != 1 else ''}"
        )
        value = (
            "missing"
            if item["value"] is None
            else (
                label(item["value"])
                if isinstance(item["value"], str)
                else fmt(item["value"])
            )
        )
        parts = [
            tag(
                "line",
                {
                    "class_": "rule",
                    "x1": 0,
                    "x2": _WIDTH,
                    "y1": y + height,
                    "y2": y + height,
                },
            ),
            tag("text", {"class_": "m num", "x": 8, "y": y + 24}, f"{i + 1:02d}"),
        ]
        for k, line in enumerate(lines):
            parts.append(
                tag(
                    "text",
                    {"class_": "m expr", "x": _TEXT_X, "y": y + 24 + k * 16},
                    esc(line),
                )
            )
        parts.append(
            tag(
                "text",
                {"class_": "m how", "x": _TEXT_X, "y": y + 24 + len(lines) * 16 + 2},
                "value ",
                tag("tspan", {"class_": "v"}, esc(truncate(value, 24))),
                esc(trees),
                esc(f" · {self._effect(item)}" if "effect" in item else ""),
            )
        )
        share = float(item["contribution"])
        mid = y + height / 2
        tip = _AXIS_X + (_AXIS_W - 60) * share / top
        parts += [
            tag(
                "line",
                {
                    "class_": "stem",
                    "x1": _AXIS_X,
                    "x2": round(tip, 1),
                    "y1": mid,
                    "y2": mid,
                },
            ),
            tag("circle", {"class_": "head", "cx": round(tip, 1), "cy": mid, "r": 5}),
            tag(
                "text",
                {"class_": "lbl", "x": round(tip + 10, 1), "y": mid + 4},
                percent(share),
            ),
        ]
        return tag("g", None, *parts), height

    def _verdict(self, y: float) -> tuple[str, float]:
        kick = "PREDICTION" + (
            "" if self._forest else f" · LEAF {self.explanation['leaf']}"
        )
        parts = [
            tag("text", {"class_": "m kick", "x": 8, "y": y + 14}, esc(kick)),
            tag(
                "text", {"class_": "big", "x": 8, "y": y + 50}, esc(self._prediction())
            ),
        ]
        if self.classes is not None:
            values = [float(v) for v in self.explanation["value"]]
            total = sum(values) or 1.0
            cursor = _AXIS_X
            gaps = 2 * (sum(1 for v in values if v > 0) - 1)
            for k, v in enumerate(values):
                if v <= 0:
                    continue
                w = max(1.0, (_AXIS_W - gaps) * v / total)
                parts.append(
                    tag(
                        "rect",
                        {
                            "class_": f"c{k % N_CLASS_COLORS}",
                            "x": round(cursor, 1),
                            "y": y + 24,
                            "width": round(w, 1),
                            "height": 10,
                            "rx": 3,
                        },
                    )
                )
                cursor += w + 2
            legend = " · ".join(
                f"{label(c)}: {v:.3f}"
                for c, v in zip(self.classes, values, strict=True)
            )
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": _AXIS_X, "y": y + 14},
                    "class probabilities",
                )
            )
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": _AXIS_X, "y": y + 52},
                    esc(truncate(legend, int(_AXIS_W // 6.6))),
                )
            )
        return tag("g", None, *parts), 64.0

    # -- text -------------------------------------------------------------------
    def to_text(self) -> str:
        """Return the explanation as text, one line per question or expression.

        Returns
        -------
        text : str
        """
        lines = [f"sample {self.explanation.get('sample', 0)}: {self._prediction()}"]
        if self._forest:
            for i, item in enumerate(self.explanation["contributions"], 1):
                lines.append(
                    f"  {i}. {item['expression']} = {fmt(item['value'])}: "
                    f"{percent(float(item['contribution']))} of the paths, "
                    f"{item['n_trees']} tree{'s' if item['n_trees'] != 1 else ''}"
                    + (f", {self._effect(item)}" if "effect" in item else "")
                )
            return "\n".join(lines)
        for i, step in enumerate(self.explanation["path"], 1):
            if step.get("missing"):
                text = f"is missing, goes {step['branch']}"
            elif step.get("categories") is not None:
                text = (
                    f"= {label(step['value'])} {step['operator']} "
                    f"{category_set(step['categories'])}, goes {step['branch']}"
                )
            elif step.get("threshold") is None:
                text = (
                    f"= {fmt(step['value'])} {step['operator']}, goes {step['branch']}"
                )
            else:
                text = (
                    f"= {fmt(step['value'])} {step['operator']} "
                    f"{fmt(step['threshold'])}, goes {step['branch']}"
                )
            lines.append(f"  {i}. {step['expression']} {text}")
        return "\n".join(lines)
