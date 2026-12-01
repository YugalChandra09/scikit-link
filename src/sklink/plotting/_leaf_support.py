"""Compare the training and supplied row shares of a relational tree's leaves."""

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import numpy as np

from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import count, esc, fmt, rows_text, tag, truncate
from sklink.plotting._tree import share_text

__all__ = ["LeafSupportDisplay"]

_WIDTH = 784.0
_MARGIN = 20.0
_AXIS_X = 254.0
_AXIS_W = 266.0
_ROW_H = 47.0
_TRAIN_X, _SUPPLIED_X, _DIFFERENCE_X = 592.0, 663.0, 764.0

_SVG_CSS = (
    "{s} .training{{fill:var(--pattern-soft);stroke:var(--pattern)}}"
    "{s} .supplied{{fill:none;stroke:var(--ink);stroke-width:1.5}}"
    "{s} .leaf-label{{font-weight:600;fill:var(--ink)}}"
    "{s} .leaf-detail{{font-size:11px;fill:var(--muted)}}"
)


class _Leaf(TypedDict):
    id: int
    label: str
    train_count: int
    sample_count: int


def _text(
    value: str, x: float, y: float, css_class: str, *, anchor: str = "start"
) -> str:
    return tag(
        "text",
        {"x": x, "y": y, "class_": css_class, "text_anchor": anchor},
        esc(value),
    )


def _mark(kind: str, x: float, y: float, width: float) -> str:
    return tag("rect", {"class_": kind, "x": x, "y": y, "width": width, "height": 9})


class LeafSupportDisplay(Display):
    """Compare the shares of training rows and supplied rows reaching each leaf.

    The two shares use the same leaf order and an axis from 0% to 100%. The
    signed difference is the supplied share minus the training share, in
    percentage points. Every row counts once, including duplicate population
    rows. Training support comes from the unweighted counts stored in the
    tree, which exclude rows dropped during fit because of zero weight.

    Parameters
    ----------
    leaves : sequence of dict
        Rows with ``id``, ``label``, ``train_count`` and ``sample_count``.
        Pass all leaves of the fitted tree, including those that no supplied
        row reaches. The sums of the two counts are the share denominators.
    top : int or None, default=20
        Maximum number of individually displayed leaves. Select those with
        the largest absolute share differences, breaking ties by leaf id,
        and draw them in ascending leaf id order. The remaining leaves are
        combined in one row. ``None`` draws every leaf individually.

    See Also
    --------
    TreeDisplay : The whole tree, node by node.
    """

    _kind = "leaf-support"

    def __init__(
        self, leaves: Sequence[Mapping[str, Any]], *, top: int | None = 20
    ) -> None:
        from sklink.inspection._common import check_int

        check_int(top, "top", 1)
        self.top = None if top is None else int(top)
        records: list[_Leaf] = []
        for row in leaves:
            fields = ("id", "train_count", "sample_count")
            if any(row.get(field) is None for field in fields) or not isinstance(
                row.get("label"), str
            ):
                raise ValueError(
                    "Each leaf must have an id, string label, train_count and "
                    "sample_count."
                )
            for field in fields:
                check_int(row[field], f"leaf {field}", 0)
            records.append(
                {
                    "id": int(row["id"]),
                    "label": row["label"],
                    "train_count": int(row["train_count"]),
                    "sample_count": int(row["sample_count"]),
                }
            )
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("Leaf ids must be unique.")
        self.leaves = sorted(records, key=lambda r: r["id"])
        self._n_train = sum(r["train_count"] for r in records)
        self._n_supplied = sum(r["sample_count"] for r in records)
        if not self._n_train or not self._n_supplied:
            raise ValueError(
                "At least one training row and one supplied row are required."
            )

    @classmethod
    def from_estimator(
        cls, estimator: Any, X: Any, *, top: int | None = 20
    ) -> "LeafSupportDisplay":
        """Compare the fitted tree's training rows with a supplied population.

        Parameters
        ----------
        estimator : relational tree
            A fitted relational decision tree or clustering tree, a
            :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted
            search whose ``best_estimator_`` is one. To inspect a tree of an
            ensemble, pass that tree individually.
        X : DataFrame or array-like
            Non-empty population table with the same columns as in ``fit``.
        top : int or None, default=20
            Number of leaves displayed individually. ``None`` shows all.

        Returns
        -------
        display : LeafSupportDisplay
        """
        from sklearn.base import is_classifier, is_clusterer

        from sklink.inspection._common import TREES, resolve

        model, before = resolve(estimator, TREES, "LeafSupportDisplay")
        for step in before:
            X = step.transform(X)
        tree = model.tree_
        sample_counts = np.bincount(model.apply(X), minlength=tree.node_count)
        leaves = np.flatnonzero(tree.children_left < 0)
        if is_classifier(model):
            labels = [
                f"class {model.classes_[tree.value[i, 0].argmax()]}" for i in leaves
            ]
        elif is_clusterer(model):
            labels = [f"cluster {model.leaf_to_cluster_[i]}" for i in leaves]
        else:
            labels = [f"prediction {fmt(tree.value[i, 0, 0])}" for i in leaves]
        return cls(
            [
                {
                    "id": int(i),
                    "label": prediction,
                    "train_count": int(tree.n_node_samples[i]),
                    "sample_count": int(sample_counts[i]),
                }
                for i, prediction in zip(leaves, labels, strict=True)
            ],
            top=top,
        )

    def _view(self) -> dict[str, Any]:
        return {"leaves": self.leaves, "top": self.top}

    def _summary(self) -> str:
        n = len(self.leaves)
        return f"{n} {'leaf' if n == 1 else 'leaves'}"

    def _delta_numerator(self, train: int, supplied: int) -> int:
        # All differences share a denominator. Compare integer numerators so
        # leaves with equal differences tie exactly.
        return supplied * self._n_train - train * self._n_supplied

    def _difference(self, train: int, supplied: int) -> str:
        points = (
            100
            * self._delta_numerator(train, supplied)
            / (self._n_train * self._n_supplied)
        )
        return f"{points:+.1f}" if round(points, 1) else "0.0"

    def _rows(self) -> list[tuple[str, str, int, int]]:
        leaves = self.leaves
        if self.top is not None and self.top < len(leaves):
            selected = sorted(
                leaves,
                key=lambda r: (
                    -abs(self._delta_numerator(r["train_count"], r["sample_count"])),
                    r["id"],
                ),
            )[: self.top]
            leaves = sorted(selected, key=lambda r: r["id"])
        rows = [
            (f"Leaf {r['id']}", r["label"], r["train_count"], r["sample_count"])
            for r in leaves
        ]
        if len(leaves) < len(self.leaves):
            rows.append(
                (
                    f"Other leaves ({len(self.leaves) - len(leaves)})",
                    "",
                    self._n_train - sum(r["train_count"] for r in leaves),
                    self._n_supplied - sum(r["sample_count"] for r in leaves),
                )
            )
        return rows

    def _legend(self) -> tuple[str, str]:
        return (
            f"Training ({rows_text(self._n_train)})",
            f"Supplied X ({rows_text(self._n_supplied)})",
        )

    def _note(self) -> str:
        if self.top is None or self.top >= len(self.leaves):
            return ""
        return (
            f"{self.top} of {len(self.leaves)} leaves shown individually, "
            "selected by absolute share difference."
        )

    def _row_text(self, heading: str, detail: str, train: int, supplied: int) -> str:
        title = f"{heading} · {detail}" if detail else heading
        return (
            f"{title} · Training {count(train)}/{count(self._n_train)} "
            f"({share_text(train / self._n_train)}) · "
            f"Supplied X {count(supplied)}/{count(self._n_supplied)} "
            f"({share_text(supplied / self._n_supplied)}) · "
            f"X minus training {self._difference(train, supplied)} pp"
        )

    def to_text(self) -> str:
        """Return the shares, row counts and percentage-point differences."""
        lines = [f"Leaf support · {' · '.join(self._legend())}"]
        lines.extend(self._row_text(*row) for row in self._rows())
        if note := self._note():
            lines.append(note)
        return "\n".join(lines)

    def _figure(self, uid: str) -> Figure:
        rows = self._rows()
        train_label, supplied_label = self._legend()
        first_y = 62.0
        last_y = first_y + len(rows) * _ROW_H
        parts = [
            tag("desc", None, esc(self.to_text())),
            _mark("training", _MARGIN, 10, 14),
            _text(train_label, _MARGIN + 22, 19, "m"),
            _mark("supplied", _AXIS_X, 10, 14),
            _text(supplied_label, _AXIS_X + 22, 19, "m"),
            _text("Training", _TRAIN_X, 52, "lbl", anchor="end"),
            _text("Supplied X", _SUPPLIED_X, 52, "lbl", anchor="end"),
            _text("X - train (pp)", _DIFFERENCE_X, 52, "lbl", anchor="end"),
        ]
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = _AXIS_X + share * _AXIS_W
            parts.append(_text(f"{share:.0%}", x, 52, "lbl", anchor="middle"))
            parts.append(
                tag(
                    "line",
                    {"class_": "rule", "x1": x, "x2": x, "y1": first_y, "y2": last_y},
                )
            )
        for index, row in enumerate(rows):
            heading, detail, train, supplied = row
            y = first_y + index * _ROW_H
            train_share = train / self._n_train
            supplied_share = supplied / self._n_supplied
            parts.append(
                tag(
                    "g",
                    {"class_": "leaf-support-row"},
                    tag("title", None, esc(self._row_text(*row))),
                    _text(heading, _MARGIN, y + 19, "m leaf-label"),
                    _text(truncate(detail, 31), _MARGIN, y + 34, "m leaf-detail"),
                    _mark("training", _AXIS_X, y + 10, train_share * _AXIS_W),
                    _mark("supplied", _AXIS_X, y + 25, supplied_share * _AXIS_W),
                    _text(share_text(train_share), _TRAIN_X, y + 26, "m", anchor="end"),
                    _text(
                        share_text(supplied_share),
                        _SUPPLIED_X,
                        y + 26,
                        "m",
                        anchor="end",
                    ),
                    _text(
                        self._difference(train, supplied),
                        _DIFFERENCE_X,
                        y + 26,
                        "m",
                        anchor="end",
                    ),
                )
            )
        if note := self._note():
            parts.append(_text(note, _MARGIN, last_y + 14, "lbl"))
        return Figure(
            width=_WIDTH,
            height=last_y + (24 if note else 8),
            body="".join(parts),
            label=(
                f"Leaf support for {self._summary()} · {train_label} · {supplied_label}"
            ),
            kicker="Relational tree",
            title="Which leaves do samples reach?",
            svg_css=_SVG_CSS,
            natural_size=True,
        )
