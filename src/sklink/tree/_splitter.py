"""Split search on binned blocks of candidate features.

A *block* is a matrix of integer codes, one column per candidate feature and
one row per sample of the node. Numeric columns hold bin codes (``code <= k``
means ``value <= edges[k]``) with a per-column missing code; categorical
columns hold category codes. Every candidate threshold of every column is
scored at once from histograms of the node statistics.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sklink.tree._criteria import Criterion

__all__ = [
    "NodeStats",
    "SplitResult",
    "best_categorical_split",
    "best_numeric_splits",
    "exact_split",
    "numeric_histograms",
    "score_numeric",
    "score_values",
]

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class NodeStats:
    """Statistics of the samples of one node.

    ``stats`` has one row per sample and the channels of the criterion;
    ``counts`` is 1 for samples with positive weight.
    """

    stats: Array
    counts: Array
    labels: np.ndarray | None  # class code per sample (classification) or None
    n_channels: int


@dataclass(frozen=True)
class SplitResult:
    """Best split of one column."""

    gain: float
    bin: int  # numeric: left is code <= bin; categorical: unused
    missing_left: bool
    left_categories: tuple[int, ...] = ()
    n_left: float = 0.0
    n_right: float = 0.0


def _histograms(codes: np.ndarray, n_bins: int, node: NodeStats) -> tuple[Array, Array]:
    """Weighted statistics ``(J, n_bins, C)`` and counts ``(J, n_bins)``."""
    n, n_columns = codes.shape
    flat = (np.arange(n_columns, dtype=np.int64) * n_bins)[None, :] + codes.astype(
        np.int64
    )
    size = n_columns * n_bins
    counts = np.bincount(
        flat.ravel(), weights=np.repeat(node.counts, n_columns), minlength=size
    )
    if node.labels is not None:
        k = node.n_channels
        index = flat * k + node.labels[:, None]
        weights = np.repeat(node.stats[np.arange(n), node.labels], n_columns)
        hist = np.bincount(index.ravel(), weights=weights, minlength=size * k).reshape(
            n_columns, n_bins, k
        )
    else:
        hist = np.empty((n_columns, n_bins, node.n_channels))
        for c in range(node.n_channels):
            hist[:, :, c] = np.bincount(
                flat.ravel(),
                weights=np.repeat(node.stats[:, c], n_columns),
                minlength=size,
            ).reshape(n_columns, n_bins)
    return hist, counts.reshape(n_columns, n_bins)


def _children_cost(criterion: Criterion, left: Array, right: Array) -> Array:
    return criterion.cost(left) + criterion.cost(right)


def _set_gains(
    out: Array, ok: npt.NDArray[np.bool_], parent_cost: float, cost: Array
) -> None:
    """``out[ok] = parent_cost - cost[ok]``; ``out`` holds ``-inf`` elsewhere."""
    np.subtract(parent_cost, cost, out=cost)
    np.copyto(out, cost, where=ok)


def _valid(
    criterion: Criterion,
    left: Array,
    right: Array,
    n_left: Array,
    n_right: Array,
    min_samples_leaf: float,
    min_weight_leaf: float,
) -> npt.NDArray[np.bool_]:
    ok = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    ok &= (n_left > 0) & (n_right > 0)
    if min_weight_leaf > 0:
        ok &= (criterion.weight(left) >= min_weight_leaf) & (
            criterion.weight(right) >= min_weight_leaf
        )
    return ok


def numeric_histograms(
    codes: np.ndarray, missing_codes: np.ndarray, n_bins: int, node: NodeStats
) -> tuple[Array, Array]:
    """Histograms of a block with missing values moved to the last bin.

    ``n_bins`` must be at least ``missing_codes.max() + 1``. Histograms of
    disjoint sample chunks add up, so large nodes are processed in pieces.
    """
    block = codes.astype(np.int64)
    block = np.where(block == missing_codes[None, :], n_bins - 1, block)
    return _histograms(block, n_bins, node)


def score_numeric(
    hist: Array,
    counts: Array,
    missing_codes: np.ndarray,
    criterion: Criterion,
    parent_cost: float,
    *,
    min_samples_leaf: float,
    min_weight_leaf: float,
) -> tuple[Array, np.ndarray, np.ndarray, Array, Array]:
    """Best threshold of every column from its histogram.

    Returns
    -------
    gain, bin, missing_left, n_left, n_right : ndarrays of shape (n_columns,)
        ``gain`` is ``-inf`` where no valid split exists. Left is
        ``code <= bin``; ``bin == missing_codes - 1`` with ``missing_left=False``
        is the split "present versus missing".
    """
    n_columns, n_bins = counts.shape
    present_hist, missing_hist = hist[:, :-1, :], hist[:, -1, :]
    present_counts, missing_counts = counts[:, :-1], counts[:, -1]
    left = np.cumsum(present_hist, axis=1)
    left_n = np.cumsum(present_counts, axis=1)
    total = left[:, -1:, :]
    total_n = left_n[:, -1:]
    miss = missing_hist[:, None, :]
    miss_n = missing_counts[:, None]
    gains = np.full((2, n_columns, n_bins - 1), -np.inf)
    # Missing values to the right.
    right_n = total_n - left_n
    nr1 = right_n + miss_n
    right = total - left
    r1 = right + miss
    ok1 = _valid(criterion, left, r1, left_n, nr1, min_samples_leaf, min_weight_leaf)
    _set_gains(gains[0], ok1, parent_cost, _children_cost(criterion, left, r1))
    del r1
    # Missing values to the left, scored only for the columns that have any.
    has_missing = missing_counts > 0
    if np.any(has_missing):
        every = bool(np.all(has_missing))
        rows: slice | np.ndarray = slice(None) if every else np.flatnonzero(has_missing)
        l2 = left[rows] + miss[rows]
        r2 = right[rows]
        nl2 = left_n[rows] + miss_n[rows]
        nr2 = right_n[rows]
        ok2 = _valid(criterion, l2, r2, nl2, nr2, min_samples_leaf, min_weight_leaf)
        sub = gains[1] if every else np.full((l2.shape[0], n_bins - 1), -np.inf)
        _set_gains(sub, ok2, parent_cost, _children_cost(criterion, l2, r2))
        if not every:
            gains[1][rows] = sub
    # Restrict thresholds to the column's own bins.
    limit = np.arange(n_bins - 1)[None, :] < missing_codes[:, None]
    gains[:, ~limit] = -np.inf
    flat = gains.transpose(1, 0, 2).reshape(n_columns, -1)
    best = np.argmax(flat, axis=1)
    columns = np.arange(n_columns)
    best_gain = flat[columns, best]
    side = best // (n_bins - 1)
    bins = best % (n_bins - 1)
    chosen_left = left_n[columns, bins]
    chosen_right = right_n[columns, bins]
    n_left = np.where(side == 0, chosen_left, chosen_left + missing_counts)
    n_right = np.where(side == 0, chosen_right + missing_counts, chosen_right)
    return best_gain, bins, side == 1, n_left, n_right


def best_numeric_splits(
    codes: np.ndarray,
    missing_codes: np.ndarray,
    node: NodeStats,
    criterion: Criterion,
    parent_cost: float,
    *,
    min_samples_leaf: float,
    min_weight_leaf: float,
) -> tuple[Array, np.ndarray, np.ndarray, Array, Array]:
    """Best threshold of every numeric column of a block (see :func:`score_numeric`).

    Parameters
    ----------
    codes : ndarray of shape (n_node, n_columns)
        Bin codes; ``missing_codes[j]`` marks missing values of column ``j``.
    missing_codes : ndarray of shape (n_columns,)
        Code used for missing values in each column (also its number of
        present bins).
    """
    n_bins = int(missing_codes.max()) + 1 if codes.shape[1] else 1
    hist, counts = numeric_histograms(codes, missing_codes, n_bins, node)
    return score_numeric(
        hist,
        counts,
        missing_codes,
        criterion,
        parent_cost,
        min_samples_leaf=min_samples_leaf,
        min_weight_leaf=min_weight_leaf,
    )


def score_values(
    values: Array,
    node: NodeStats,
    criterion: Criterion,
    parent_cost: float,
    *,
    min_samples_leaf: float,
    min_weight_leaf: float,
) -> tuple[Array, Array, np.ndarray]:
    """Exact best threshold of every column of a small value matrix.

    Sorting is cheaper than histograms when the node has fewer samples than
    bins. Missing values (NaN) are tried on both sides.

    Parameters
    ----------
    values : ndarray of shape (n_node, n_columns)
        Values of each candidate column for the node's samples.

    Returns
    -------
    gain, threshold, missing_left : ndarrays of shape (n_columns,)
        ``threshold`` is a midpoint between consecutive distinct values, or
        ``inf`` for "present versus missing"; ``gain`` is ``-inf`` where no
        valid split exists.
    """
    m, q = values.shape
    if m < 2:
        return np.full(q, -np.inf), np.full(q, np.inf), np.zeros(q, dtype=bool)
    missing = np.isnan(values)
    filled = np.where(missing, np.inf, values)
    order = np.argsort(filled, axis=0, kind="stable")
    sorted_values = np.take_along_axis(filled, order, axis=0)
    stats = node.stats[order]  # (m, q, C)
    counts = node.counts[order]  # (m, q)
    left = np.cumsum(stats, axis=0)[:-1]
    left_n = np.cumsum(counts, axis=0)[:-1]
    total = stats.sum(axis=0)[None]
    total_n = counts.sum(axis=0)[None]
    miss_mask = np.take_along_axis(missing, order, axis=0)
    miss = (stats * miss_mask[:, :, None]).sum(axis=0)[None]
    miss_n = (counts * miss_mask).sum(axis=0)[None]
    cut = sorted_values[1:] > sorted_values[:-1]
    cut &= np.isfinite(sorted_values[:-1])
    gains = np.full((2, m - 1, q), -np.inf)
    right = total - left
    right_n = total_n - left_n
    ok = cut & _valid(
        criterion, left, right, left_n, right_n, min_samples_leaf, min_weight_leaf
    )
    gains[0] = np.where(
        ok, parent_cost - _children_cost(criterion, left, right), -np.inf
    )
    if np.any(miss_n > 0):
        # Missing values join the left side; cuts at the missing boundary are
        # the same split as above.
        l2, n2 = left + miss, left_n + miss_n
        r2, rn2 = total - l2, total_n - n2
        ok2 = cut & np.isfinite(sorted_values[1:]) & (miss_n > 0)
        ok2 &= _valid(criterion, l2, r2, n2, rn2, min_samples_leaf, min_weight_leaf)
        gains[1] = np.where(
            ok2, parent_cost - _children_cost(criterion, l2, r2), -np.inf
        )
    flat = gains.transpose(2, 0, 1).reshape(q, -1)
    best = np.argmax(flat, axis=1)
    columns = np.arange(q)
    gain = flat[columns, best]
    side = best // (m - 1)
    position = best % (m - 1)
    lo = sorted_values[position, columns]
    hi = sorted_values[position + 1, columns]
    with np.errstate(invalid="ignore"):
        threshold = np.where(np.isfinite(hi), lo + (hi - lo) / 2.0, np.inf)
        threshold = np.where(np.isfinite(hi) & (threshold >= hi), lo, threshold)
    return gain, threshold, side == 1


def best_categorical_split(
    codes: np.ndarray,
    n_categories: int,
    node: NodeStats,
    criterion: Criterion,
    parent_cost: float,
    *,
    min_samples_leaf: float,
    min_weight_leaf: float,
    classification: bool,
) -> SplitResult:
    """Best subset split of one categorical column (missing code ``n_categories``).

    Categories are ordered by a target statistic and split as a prefix of that
    order, which is exact for binary classification and regression. For
    multiclass targets each class gives one order (one-versus-rest).
    """
    hist, counts = _histograms(
        codes.reshape(-1, 1).astype(np.int64), n_categories + 1, node
    )
    hist, counts = hist[0], counts[0]
    cats, miss = hist[:-1], hist[-1]
    cat_n, miss_n = counts[:-1], counts[-1]
    present = np.flatnonzero(cat_n > 0)
    if present.size < 1 or (present.size < 2 and miss_n == 0):
        return SplitResult(-np.inf, 0, False)
    weights = criterion.weight(cats[present])
    if classification:
        fractions = cats[present] / np.where(weights > 0, weights, 1.0)[:, None]
        scores = [fractions[:, k] for k in range(fractions.shape[1])]
        if len(scores) == 2:
            scores = scores[1:]
    else:
        scores = [cats[present, 1] / np.where(weights > 0, weights, 1.0)]
    best = SplitResult(-np.inf, 0, False)
    for score in scores:
        order = present[np.lexsort((present, score))]
        left = np.cumsum(cats[order], axis=0)
        left_n = np.cumsum(cat_n[order])
        total, total_n = left[-1], left_n[-1]
        candidates = []
        for side in (False, True):
            ln = left_n + (miss_n if side else 0.0)
            lh = left + (miss if side else 0.0)
            rh = total + miss - lh
            rn = total_n + miss_n - ln
            ok = _valid(criterion, lh, rh, ln, rn, min_samples_leaf, min_weight_leaf)
            if side:
                ok &= miss_n > 0
            gain = np.where(
                ok, parent_cost - _children_cost(criterion, lh, rh), -np.inf
            )
            candidates.append((gain, side, ln, rn))
        for gain, side, ln, rn in candidates:
            m = int(np.argmax(gain))
            if gain[m] > best.gain:
                left_set = tuple(sorted(int(c) for c in order[: m + 1]))
                best = SplitResult(
                    float(gain[m]), 0, bool(side), left_set, float(ln[m]), float(rn[m])
                )
    return best


def exact_split(
    values: Array,
    node: NodeStats,
    criterion: Criterion,
    parent_cost: float,
    *,
    min_samples_leaf: float,
    min_weight_leaf: float,
) -> tuple[float, float, bool]:
    """Exact CART threshold of one numeric column with missing values.

    Returns
    -------
    gain, threshold, missing_left
        ``threshold`` is the midpoint between consecutive distinct values;
        ``inf`` means "present to the left, missing to the right".
    """
    missing = np.isnan(values)
    present = np.flatnonzero(~missing)
    order = present[np.argsort(values[present], kind="stable")]
    sorted_values = values[order]
    stats = node.stats[order]
    counts = node.counts[order]
    left = np.cumsum(stats, axis=0)
    left_n = np.cumsum(counts)
    miss = node.stats[missing].sum(axis=0)
    miss_n = float(node.counts[missing].sum())
    total, total_n = (
        left[-1] if len(left) else np.zeros(node.stats.shape[1]),
        left_n[-1] if len(left_n) else 0.0,
    )
    # Candidate cut after position i, where the value changes.
    change = np.flatnonzero(sorted_values[1:] > sorted_values[:-1])
    best = (-np.inf, np.inf, False)
    for side in (False, True):
        if side and miss_n == 0:
            continue
        lh = left[change] + (miss if side else 0.0)
        ln = left_n[change] + (miss_n if side else 0.0)
        rh = total + miss - lh
        rn = total_n + miss_n - ln
        ok = _valid(criterion, lh, rh, ln, rn, min_samples_leaf, min_weight_leaf)
        gain = np.where(ok, parent_cost - _children_cost(criterion, lh, rh), -np.inf)
        if gain.size:
            i = int(np.argmax(gain))
            if gain[i] > best[0]:
                lo, hi = sorted_values[change[i]], sorted_values[change[i] + 1]
                threshold = lo + (hi - lo) / 2.0
                if threshold >= hi:
                    threshold = lo
                best = (float(gain[i]), float(threshold), side)
    if miss_n > 0 and present.size:
        lh, rh = total[None, :], miss[None, :]
        ok = _valid(
            criterion,
            lh,
            rh,
            np.array([total_n]),
            np.array([miss_n]),
            min_samples_leaf,
            min_weight_leaf,
        )
        if ok[0]:
            single = float(parent_cost - _children_cost(criterion, lh, rh)[0])
            if single > best[0]:
                best = (single, np.inf, False)
    return best
