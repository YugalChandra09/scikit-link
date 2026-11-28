"""Impurity criteria on aggregated node statistics.

Statistics are arrays whose last axis holds the channels of a criterion:
class weights for classification, ``(w, w*y, w*y**2)`` for regression. Every
function works on any leading shape so that all candidate splits of a node are
scored at once.
"""

from typing import Protocol

import numpy as np
import numpy.typing as npt

__all__ = ["CRITERIA", "Criterion"]

Array = npt.NDArray[np.float64]


class Criterion(Protocol):
    """Impurity of node statistics."""

    def weight(self, stats: Array) -> Array:
        """Total sample weight of each node."""

    def impurity(self, stats: Array) -> Array:
        """Impurity of each node (``0`` for empty nodes)."""

    def cost(self, stats: Array) -> Array:
        """Weight times impurity of each node, computed without fractions."""

    def leaf_value(self, sums: Array) -> Array:
        """Prediction stored in a leaf whose statistics sum to ``sums``.

        ``sums`` has one entry per channel; the result has one entry per output
        value (class fractions, or the mean target).
        """

    def leaf_values(self, sums: Array) -> Array:
        """:meth:`leaf_value` of every row of ``sums``, shape ``(n_nodes, n_values)``.

        Each row gets exactly the value :meth:`leaf_value` gives it alone, so
        that a tree can compute the values of all its nodes at the end.
        """


class _Classification:
    def weight(self, stats: Array) -> Array:
        return stats.sum(axis=-1)

    def leaf_value(self, sums: Array) -> Array:
        total = sums.sum()
        return sums / total if total > 0 else sums

    def leaf_values(self, sums: Array) -> Array:
        total = sums.sum(axis=-1, keepdims=True)
        return np.divide(sums, total, out=sums.copy(), where=total > 0)

    def _fractions(self, stats: Array) -> Array:
        total = stats.sum(axis=-1, keepdims=True)
        return np.divide(stats, total, out=np.zeros_like(stats), where=total > 0)


class Gini(_Classification):
    """Gini impurity ``1 - sum(p_k ** 2)``."""

    def impurity(self, stats: Array) -> Array:
        p = self._fractions(stats)
        return 1.0 - np.sum(p * p, axis=-1)

    def cost(self, stats: Array) -> Array:
        w = stats.sum(axis=-1)
        squares = np.asarray(np.einsum("...k,...k->...", stats, stats))
        np.divide(squares, np.where(w > 0, w, 1.0), out=squares)
        return np.subtract(w, squares, out=squares)


class Entropy(_Classification):
    """Shannon entropy in bits, as scikit-learn's ``entropy`` and ``log_loss``."""

    def impurity(self, stats: Array) -> Array:
        p = self._fractions(stats)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
        return -np.sum(terms, axis=-1)

    def cost(self, stats: Array) -> Array:
        w = stats.sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(
                stats > 0, stats * np.log2(np.where(stats > 0, stats, 1.0)), 0.0
            )
            total = np.where(w > 0, w * np.log2(np.where(w > 0, w, 1.0)), 0.0)
        return total - terms.sum(axis=-1)  # type: ignore[no-any-return]


class SquaredError:
    """Weighted variance of the target."""

    def weight(self, stats: Array) -> Array:
        return stats[..., 0]

    def leaf_value(self, sums: Array) -> Array:
        w = sums[0]
        return np.array([sums[1] / w if w > 0 else 0.0])

    def leaf_values(self, sums: Array) -> Array:
        w = sums[:, 0]
        mean = np.divide(sums[:, 1], w, out=np.zeros(len(w)), where=w > 0)
        return mean[:, None]

    def impurity(self, stats: Array) -> Array:
        w = stats[..., 0]
        safe = np.where(w > 0, w, 1.0)
        mean = stats[..., 1] / safe
        out = stats[..., 2] / safe - mean * mean
        return np.where(w > 0, np.maximum(out, 0.0), 0.0)

    def cost(self, stats: Array) -> Array:
        w = stats[..., 0]
        out = stats[..., 2] - stats[..., 1] ** 2 / np.where(w > 0, w, 1.0)
        return np.maximum(out, 0.0)


CRITERIA: dict[str, Criterion] = {
    "gini": Gini(),
    "entropy": Entropy(),
    "log_loss": Entropy(),
    "squared_error": SquaredError(),
}
