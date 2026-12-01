"""Draw missing values by expression for a fitted relational featurizer."""

from collections.abc import Mapping
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import count, esc, percent, tag, text_width, wrap

__all__ = ["FeatureCoverageDisplay"]

if TYPE_CHECKING:
    from sklink.feature_extraction import RelationalFeaturizer

_PAD = 12.0
_BAR_WIDTH = 160.0
_LINE_HEIGHT = 15.0
_SVG_CSS = "{s} .track{{fill:var(--line)}}{s} .missing{{fill:var(--pattern-soft)}}"


def _integer(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}.")
    return int(value)


def _missing_counts(values: Any) -> list[int]:
    """Count missing cells in each output column in order."""
    if isinstance(values, np.ndarray):
        return [int(n) for n in np.count_nonzero(np.isnan(values), axis=0)]
    if hasattr(values, "isna"):
        return [int(n) for n in values.isna().sum()]
    # Polars represents missing categories and booleans as null, and missing
    # numeric values as NaN. A float column can count both without overlap.
    return [
        int(
            column.null_count()
            + (column.is_nan().sum() if column.dtype.is_float() else 0)
        )
        for column in values.get_columns()
    ]


class FeatureCoverageDisplay(Display):
    """Which expressions produce missing values for a supplied population.

    The figure ranks expressions by the share of samples with missing values,
    breaking ties by canonical name. Expressions with complete coverage stay
    in the data returned by :meth:`to_dict`. Use :meth:`from_estimator` to
    evaluate the fitted expressions and count missing values.

    Parameters
    ----------
    missing_counts : mapping of str to int
        Number of missing samples by canonical expression name. Include zero
        counts for expressions whose values are all present.
    n_samples : int
        Number of rows in the population, including duplicate rows.
    top : int, default=10
        Maximum number of expressions with missing values to draw.

    Raises
    ------
    ValueError
        If ``top`` is not a positive integer, ``n_samples`` is not a
        nonnegative integer, or any count is outside ``[0, n_samples]``.

    See Also
    --------
    sklink.feature_extraction.RelationalFeaturizer : Evaluate relational features.
    sklink.inspection.describe_expressions : What each output column reads.
    """

    _kind = "feature_coverage"

    def __init__(
        self, missing_counts: Mapping[str, int], n_samples: int, *, top: int = 10
    ) -> None:
        self.n_samples = _integer("n_samples", n_samples, 0)
        self.top = _integer("top", top, 1)
        self.missing_counts = {}
        for name, value in missing_counts.items():
            missing = _integer(f"Missing count for {name!r}", value, 0)
            if missing > self.n_samples:
                raise ValueError(f"Missing count for {name!r} exceeds n_samples.")
            self.missing_counts[name] = missing

    @classmethod
    def from_estimator(
        cls, estimator: "RelationalFeaturizer", X: Any, *, top: int = 10
    ) -> "FeatureCoverageDisplay":
        """Draw coverage on ``X`` using a fitted relational featurizer.

        Parameters
        ----------
        estimator : RelationalFeaturizer
            Fitted featurizer. Its NumPy, pandas or Polars output is counted
            with its fitted vocabularies. The figure uses canonical expression
            names even when output columns have safe aliases.
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Nonempty population table accepted by ``estimator.transform``.
            Each sample contributes once, including duplicates.
        top : int, default=10
            Maximum number of expressions with missing values to draw.

        Returns
        -------
        display : FeatureCoverageDisplay

        Raises
        ------
        TypeError
            If ``estimator`` is not a
            :class:`~sklink.feature_extraction.RelationalFeaturizer`.
        sklearn.exceptions.NotFittedError
            If ``estimator`` is not fitted.
        """
        from sklink.feature_extraction import RelationalFeaturizer

        if not isinstance(estimator, RelationalFeaturizer):
            raise TypeError("estimator must be a fitted RelationalFeaturizer.")
        values = estimator.transform(X)
        names = (expression.name for expression in estimator.expressions_)
        missing = dict(zip(names, _missing_counts(values), strict=True))
        return cls(missing, values.shape[0], top=top)

    def _view(self) -> dict[str, Any]:
        return {
            "missing_counts": self.missing_counts,
            "n_samples": self.n_samples,
            "top": self.top,
        }

    def _summary(self) -> str:
        if not self.n_samples:
            return "No samples to evaluate."
        if not self.missing_counts:
            return "No expressions to evaluate."
        n_missing = sum(n > 0 for n in self.missing_counts.values())
        samples = f"{count(self.n_samples)} sample{'s' * (self.n_samples != 1)}"
        if not n_missing:
            return f"No expression has missing values in {samples}."
        summary = (
            f"{count(n_missing)} of {count(len(self.missing_counts))} expressions "
            f"with missing values in {samples}"
        )
        if n_missing > self.top:
            summary += f" · showing {count(self.top)}"
        return summary

    def _rows(self) -> list[tuple[str, int]]:
        return sorted(
            ((name, n) for name, n in self.missing_counts.items() if n > 0),
            key=lambda row: (-row[1], row[0]),
        )[: self.top]

    def _reading(self, n: int) -> str:
        return f"{count(n)} / {count(self.n_samples)} ({percent(n / self.n_samples)})"

    def to_text(self) -> str:
        """Return the missing counts and rates for the displayed expressions."""
        return "\n".join(
            [self._summary()]
            + [f"{name}  {self._reading(n)} missing" for name, n in self._rows()]
        )

    def _figure(self, uid: str) -> Figure:
        summary = self._summary()
        width = text_width(summary, 11) + 2 * _PAD
        parts = [
            tag("desc", None, esc(self.to_text())),
            tag("text", {"class_": "lbl", "x": _PAD, "y": 18}, esc(summary)),
        ]
        rows = [(name, wrap(name, 48), n, self._reading(n)) for name, n in self._rows()]
        y = 42.0
        if rows:
            left = max(
                text_width(line, 12) for _, lines, _, _ in rows for line in lines
            )
            bar_x = left + 2 * _PAD
            readings = max(text_width(reading, 11) for _, _, _, reading in rows)
            right = bar_x + _BAR_WIDTH + _PAD + readings
            width = max(width, right + _PAD)
            for name, lines, n, reading in rows:
                bar = {"x": bar_x, "y": y - 9, "height": 10, "rx": 2}
                parts.append(
                    tag(
                        "g",
                        None,
                        tag("title", None, esc(f"{name} · {reading} missing")),
                        *(
                            tag(
                                "text",
                                {
                                    "class_": "m ink",
                                    "x": _PAD,
                                    "y": y + i * _LINE_HEIGHT,
                                },
                                esc(line),
                            )
                            for i, line in enumerate(lines)
                        ),
                        tag("rect", {**bar, "class_": "track", "width": _BAR_WIDTH}),
                        tag(
                            "rect",
                            {
                                **bar,
                                "class_": "missing",
                                "width": _BAR_WIDTH * n / self.n_samples,
                            },
                        ),
                        tag(
                            "text",
                            {"class_": "lbl", "x": right, "y": y, "text_anchor": "end"},
                            esc(reading),
                        ),
                    )
                )
                y += len(lines) * _LINE_HEIGHT + 10
        return Figure(
            width=width,
            height=y - 8,
            body="".join(parts),
            label=f"Missing values by expression. {summary}",
            kicker="Feature coverage",
            title="Which expressions produce missing values?",
            svg_css=_SVG_CSS,
            natural_size=True,
        )
