"""Thresholds and integer codes of numeric values for histogram split search.

``code = searchsorted(edges, x, side="left")`` gives ``x <= edges[k]`` exactly
when ``code <= k``, so a split found on codes is the same split on values.
Present values get codes ``0..len(edges)`` and missing values ``len(edges) + 1``.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "bin_values",
    "code_dtype",
    "make_edges",
    "short_threshold",
    "short_threshold_sorted",
]


def code_dtype(n_codes: int) -> type[np.unsignedinteger[Any]]:
    """Smallest unsigned integer type that holds codes ``0..n_codes - 1``."""
    if n_codes <= np.iinfo(np.uint8).max + 1:
        return np.uint8
    return np.uint16 if n_codes <= np.iinfo(np.uint16).max + 1 else np.uint32


def make_edges(
    values: np.ndarray,
    max_bins: int,
    weights: np.ndarray | None = None,
    *,
    distinct: np.ndarray | None = None,
) -> npt.NDArray[np.float64]:
    """Split points between the distinct values, at most ``max_bins - 1`` of them.

    With at most ``max_bins`` distinct values the split points are the midpoints
    between consecutive distinct values, which reproduces exact CART thresholds.
    Otherwise they are midpoints between distinct values chosen at quantiles,
    weighted by ``weights`` when given, so that integer weights give the same
    edges as repeating values. ``distinct``, the sorted distinct values other
    than NaN, saves sorting them again when the caller has them.
    """
    keep = ~np.isnan(values)
    present = values[keep]
    if distinct is None:
        distinct = np.unique(present)
    if distinct.size <= 1:
        return np.empty(0)
    if distinct.size > max_bins:
        probabilities = np.linspace(0, 1, max_bins + 1)[1:-1]
        quantiles = np.quantile(
            present,
            probabilities,
            method="inverted_cdf",
            weights=None if weights is None else weights[keep],
        )
        index = np.unique(np.searchsorted(distinct, quantiles))
        index = index[(index > 0) & (index < distinct.size)]
        # When every quantile selects the minimum, the first gap still
        # separates two nonempty bins. Leave every other quantile grid intact.
        if index.size == 0:
            index = np.array([1])
        lower, upper = distinct[index - 1], distinct[index]
    else:
        lower, upper = distinct[:-1], distinct[1:]
    edges = lower + (upper - lower) / 2.0
    # Guard against rounding the midpoint up to the upper value.
    edges = np.where(edges >= upper, lower, edges)
    return np.unique(edges)


def bin_values(
    values: np.ndarray, edges: np.ndarray
) -> npt.NDArray[np.unsignedinteger[Any]]:
    """Codes ``0..len(edges)`` for present values and ``len(edges) + 1`` for NaN."""
    dtype = code_dtype(len(edges) + 2)
    codes = np.searchsorted(edges, values, side="left").astype(dtype)
    codes[np.isnan(values)] = len(edges) + 1
    return codes


def short_threshold(threshold: float, values: np.ndarray) -> float:
    """Shortest decimal that splits ``values`` exactly like ``threshold``.

    Returns the number with the fewest decimals ``t`` such that
    ``x <= t`` iff ``x <= threshold`` for every ``x`` in ``values``, so learned
    rules read ``amount > 100.0`` rather than ``amount > 100.00999999999999``.
    """
    if not np.isfinite(threshold):
        return threshold
    present = values[~np.isnan(values)]
    below = present[present <= threshold]
    above = present[present > threshold]
    if below.size == 0 or above.size == 0:
        return threshold
    return _shortest_between(float(below.max()), float(above.min()), threshold)


def short_threshold_sorted(threshold: float, distinct: np.ndarray) -> float:
    """:func:`short_threshold` given the sorted distinct present values."""
    if not np.isfinite(threshold):
        return threshold
    i = int(np.searchsorted(distinct, threshold, side="right"))
    if i == 0 or i == distinct.size:
        return threshold
    return _shortest_between(float(distinct[i - 1]), float(distinct[i]), threshold)


def _shortest_between(lo: float, hi: float, threshold: float) -> float:
    """Fewest-decimals number in ``[lo, hi)``, else ``threshold``."""
    middle = lo + (hi - lo) / 2.0
    for digits in range(-12, 18):
        candidate = float(np.round(middle, digits))
        if lo <= candidate < hi:
            return candidate
    return threshold
