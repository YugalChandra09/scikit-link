"""Thresholds and integer codes of numeric values for histogram split search.

``code = searchsorted(edges, x, side="left")`` gives ``x <= edges[k]`` exactly
when ``code <= k``, so a split found on codes is the same split on values.
Present values get codes ``0..len(edges)`` and missing values ``len(edges) + 1``.
"""

import numpy as np
import numpy.typing as npt

__all__ = ["bin_values", "make_edges"]


def make_edges(values: np.ndarray, max_bins: int) -> npt.NDArray[np.float64]:
    """Split points between the distinct values, at most ``max_bins - 1`` of them.

    With at most ``max_bins`` distinct values the split points are the midpoints
    between consecutive distinct values, which reproduces exact CART thresholds.
    Otherwise they are midpoints between distinct values chosen at quantiles.
    """
    present = values[~np.isnan(values)]
    distinct = np.unique(present)
    if distinct.size <= 1:
        return np.empty(0)
    if distinct.size > max_bins:
        probabilities = np.linspace(0, 1, max_bins + 1)[1:-1]
        quantiles = np.quantile(present, probabilities, method="inverted_cdf")
        index = np.unique(np.searchsorted(distinct, quantiles))
        index = index[(index > 0) & (index < distinct.size)]
        lower, upper = distinct[index - 1], distinct[index]
    else:
        lower, upper = distinct[:-1], distinct[1:]
    edges = lower + (upper - lower) / 2.0
    # Guard against rounding the midpoint up to the upper value.
    edges = np.where(edges >= upper, lower, edges)
    return np.unique(edges)


def bin_values(values: np.ndarray, edges: np.ndarray) -> npt.NDArray[np.uint16]:
    """Codes ``0..len(edges)`` for present values and ``len(edges) + 1`` for NaN."""
    codes = np.searchsorted(edges, values, side="left").astype(np.uint16)
    codes[np.isnan(values)] = len(edges) + 1
    return codes
