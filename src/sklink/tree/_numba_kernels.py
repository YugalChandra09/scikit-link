"""Numba versions of the hottest tree loops; imported only when Numba is used.

Each kernel performs the same floating-point operations, in the same order,
as the NumPy code it replaces, so that both give the same bits:

* histograms add the samples of a bin in sample order, as ``np.bincount``;
* cumulative sums run along the bins, as ``np.cumsum``;
* the criteria are evaluated only where their NumPy formula has one exact
  order of operations (see
  :func:`sklink.tree._splitter.numba_criterion`).

Nothing is compiled with ``fastmath``, and Numba does not fuse multiplications
and additions (``fma``) unless asked to. ``cache=True`` keeps the compiled
code on disk, next to this file or else in the user's cache directory (see
Numba's ``NUMBA_CACHE_DIR``), so the compilation cost (a few seconds) is paid
once per environment; without a writable location it is paid per process.

See :func:`sklink.tree._splitter.best_numeric_blocks` and
:meth:`sklink.tree._builder.RelationalTree.apply` for the NumPy versions.
"""

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from sklink._numba import numba_available

GINI = 0
SQUARED_ERROR = 1
# The squared error with an L2 penalty on the leaf values (the kernels take
# the penalty ``l2``; see ``sklink.tree._criteria.RegularizedSquaredError``).
REGULARIZED_SQUARED_ERROR = 2


def _jit[F: Callable[..., Any]](function: F) -> F:
    """Compile ``function``; the compiled function keeps its signature.

    Doctest collection imports every module, this one included, also where
    Numba is missing or unsupported (free-threaded builds). The kernels are
    never called there (see :func:`sklink._numba.use_numba`), so they are
    left as plain Python functions instead of failing the import.
    """
    if not numba_available():  # pragma: no cover - only without numba
        return function
    import numba

    try:
        return cast(F, numba.njit(cache=True, nogil=True)(function))
    except RuntimeError:
        # No writable cache directory: neither next to this file (read-only
        # site-packages) nor in the user's cache (NUMBA_CACHE_DIR or the home
        # directory). Compile in every process instead of failing every fit.
        return cast(F, numba.njit(nogil=True)(function))


@_jit
def _weight(x: np.ndarray, criterion: int) -> float:
    if criterion != GINI:
        return float(x[0])
    # np.sum of a short row: the first value plus the sum of the others.
    rest = 0.0
    for c in range(1, x.shape[0]):
        rest += x[c]
    return float(x[0] + rest)


@_jit
def _cost(x: np.ndarray, criterion: int, l2: float) -> float:
    """``Criterion.cost`` of one row, as ``sklink.tree._criteria`` computes it."""
    if criterion == SQUARED_ERROR:
        w = x[0]
        out = x[2] - (x[1] * x[1]) / (w if w > 0 else 1.0)
        return float(0.0 if out < 0 else out)
    if criterion == REGULARIZED_SQUARED_ERROR:
        w = x[0]
        out = x[2] - (x[1] * x[1]) / (w + l2 if w > 0 else 1.0)
        return float(0.0 if out < 0 else out)
    w = _weight(x, criterion)
    squares = 0.0
    for c in range(x.shape[0]):
        squares += x[c] * x[c]
    return float(w - squares / (w if w > 0 else 1.0))


@_jit
def _valid(
    left: np.ndarray,
    right: np.ndarray,
    n_left: float,
    n_right: float,
    min_samples_leaf: float,
    min_weight_leaf: float,
    criterion: int,
) -> bool:
    if not (n_left >= min_samples_leaf and n_right >= min_samples_leaf):
        return False
    if not (n_left > 0 and n_right > 0):
        return False
    return not min_weight_leaf > 0 or (
        _weight(left, criterion) >= min_weight_leaf
        and _weight(right, criterion) >= min_weight_leaf
    )


@_jit
def _score_slot(
    hist: np.ndarray,
    counts: np.ndarray,
    n_present: int,
    limit: int,
    parent_cost: float,
    min_samples_leaf: float,
    min_weight_leaf: float,
    criterion: int,
    left: np.ndarray,
    right: np.ndarray,
    total: np.ndarray,
    l2: float,
) -> tuple[float, int, bool]:
    """Best threshold of one column, as ``score_numeric`` scores one row.

    ``hist`` and ``counts`` have the ``n_present`` present bins first and the
    missing bin last; they are overwritten by their cumulative sums.
    Thresholds ``t < limit`` are tried. Returns the gain, the threshold bin
    and whether missing values go left.
    """
    k = hist.shape[1]
    missing = hist.shape[0] - 1
    for i in range(1, n_present):
        counts[i] += counts[i - 1]
        for c in range(k):
            hist[i, c] += hist[i - 1, c]
    miss_n = counts[missing]
    total_n = counts[n_present - 1]
    for c in range(k):
        total[c] = hist[n_present - 1, c]
    best = -np.inf
    best_index = 0
    found_nan = False
    for side in range(2):
        if side == 1 and not miss_n > 0:
            break
        for t in range(limit):
            if t > 0 and counts[t] == counts[t - 1]:
                # An empty bin: the same split as the threshold before, so
                # neither a better gain nor a first NaN.
                continue
            n_l = counts[t]
            n_r = total_n - n_l
            for c in range(k):
                r = total[c] - hist[t, c]
                if side == 0:
                    left[c] = hist[t, c]
                    right[c] = r + hist[missing, c]
                else:
                    left[c] = hist[t, c] + hist[missing, c]
                    right[c] = r
            if side == 0:
                n_r = n_r + miss_n
            else:
                n_l = n_l + miss_n
            if not _valid(
                left, right, n_l, n_r, min_samples_leaf, min_weight_leaf, criterion
            ):
                continue
            g = parent_cost - (_cost(left, criterion, l2) + _cost(right, criterion, l2))
            if g != g:  # np.argmax returns the first NaN
                if not found_nan:
                    found_nan = True
                    best = g
                    best_index = side * limit + t
            elif not found_nan and g > best:
                best = g
                best_index = side * limit + t
    if limit == 0:
        return best, 0, False
    return best, best_index % limit, best_index >= limit


@_jit
def score_histograms(
    hist: np.ndarray,
    counts: np.ndarray,
    limits: np.ndarray,
    parent_cost: float,
    min_samples_leaf: float,
    min_weight_leaf: float,
    criterion: int,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``score_numeric`` of histograms ``(n_columns, n_bins, C)``, not modified."""
    n_columns, n_bins, k = hist.shape
    gain = np.full(n_columns, -np.inf)
    best_bin = np.zeros(n_columns, dtype=np.int64)
    missing_left = np.zeros(n_columns, dtype=np.bool_)
    left = np.empty(k)
    right = np.empty(k)
    total = np.empty(k)
    # Scratch copies, reused: _score_slot overwrites them.
    slot_hist = np.empty((n_bins, k))
    slot_counts = np.empty(n_bins)
    for s in range(n_columns):
        if n_bins < 2:
            continue
        slot_hist[:, :] = hist[s]
        slot_counts[:] = counts[s]
        g, t, side = _score_slot(
            slot_hist,
            slot_counts,
            n_bins - 1,
            min(limits[s], n_bins - 1),
            parent_cost,
            min_samples_leaf,
            min_weight_leaf,
            criterion,
            left,
            right,
            total,
            l2,
        )
        gain[s] = g
        best_bin[s] = t
        missing_left[s] = side
    return gain, best_bin, missing_left


@_jit
def score_values(
    values: np.ndarray,
    stats: np.ndarray,
    counts: np.ndarray,
    parent_cost: float,
    min_samples_leaf: float,
    min_weight_leaf: float,
    criterion: int,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact best threshold of every column, as ``_splitter.score_values``.

    Each column is sorted (stably, NaN last) and its statistics are added up
    in that order, as NumPy does along the first axis.
    """
    m, q = values.shape
    k = stats.shape[1]
    gain = np.full(q, -np.inf)
    threshold = np.full(q, np.inf)
    missing_left = np.zeros(q, dtype=np.bool_)
    if m < 2:
        return gain, threshold, missing_left
    left = np.empty((m, k))
    left_n = np.empty(m)
    miss = np.empty(k)
    a = np.empty(k)
    b = np.empty(k)
    filled = np.empty(m)
    is_missing = np.empty(m, dtype=np.bool_)
    for j in range(q):
        miss_n = 0.0
        for i in range(m):
            x = values[i, j]
            is_missing[i] = x != x
            filled[i] = np.inf if x != x else x
        order = np.argsort(filled, kind="mergesort")
        for i in range(m):
            r = order[i]
            flag = 1.0 if is_missing[r] else 0.0
            for c in range(k):
                v = stats[r, c]
                left[i, c] = v if i == 0 else left[i - 1, c] + v
                miss[c] = v * flag if i == 0 else miss[c] + v * flag
            left_n[i] = counts[r] if i == 0 else left_n[i - 1] + counts[r]
            miss_n_i = counts[r] * flag
            miss_n = miss_n_i if i == 0 else miss_n + miss_n_i
        total_n = left_n[m - 1]
        best = -np.inf
        best_index = 0
        found_nan = False
        for side in range(2):
            if side == 1 and not miss_n > 0:
                break
            for t in range(m - 1):
                lo = filled[order[t]]
                hi = filled[order[t + 1]]
                if not (hi > lo and np.isfinite(lo)):
                    continue
                if side == 1 and not np.isfinite(hi):
                    continue
                if side == 0:
                    n_l = left_n[t]
                    n_r = total_n - n_l
                    for c in range(k):
                        a[c] = left[t, c]
                        b[c] = left[m - 1, c] - left[t, c]
                else:
                    n_l = left_n[t] + miss_n
                    n_r = total_n - n_l
                    for c in range(k):
                        a[c] = left[t, c] + miss[c]
                        b[c] = left[m - 1, c] - a[c]
                if not _valid(
                    a, b, n_l, n_r, min_samples_leaf, min_weight_leaf, criterion
                ):
                    continue
                g = parent_cost - (_cost(a, criterion, l2) + _cost(b, criterion, l2))
                if g != g:
                    if not found_nan:
                        found_nan = True
                        best = g
                        best_index = side * (m - 1) + t
                elif not found_nan and g > best:
                    best = g
                    best_index = side * (m - 1) + t
        gain[j] = best
        t = best_index % (m - 1)
        missing_left[j] = best_index >= m - 1
        lo = filled[order[t]]
        hi = filled[order[t + 1]]
        if np.isfinite(hi):
            cut = lo + (hi - lo) / 2.0
            threshold[j] = lo if cut >= hi else cut
        else:
            threshold[j] = np.inf
    return gain, threshold, missing_left


@_jit
def score_blocks(
    codes: np.ndarray,
    code_start: np.ndarray,
    n_rows: np.ndarray,
    n_columns: np.ndarray,
    sample_start: np.ndarray,
    slot_start: np.ndarray,
    missing_codes: np.ndarray,
    compressed: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    parent_cost: np.ndarray,
    min_samples_leaf: np.ndarray,
    min_weight_leaf: np.ndarray,
    criterion: int,
    n_channels: int,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best split of every column of every block (see ``best_numeric_blocks``).

    ``codes`` holds the row-major codes of every block; ``labels`` (class
    codes, classification) and ``stats`` (the weight of the class of each
    sample, or the regression channels) the samples of every block in order.
    """
    n_slots = missing_codes.shape[0]
    gain = np.full(n_slots, -np.inf)
    best_bin = np.zeros(n_slots, dtype=np.int64)
    missing_left = np.zeros(n_slots, dtype=np.bool_)
    k = n_channels
    left = np.empty(k)
    right = np.empty(k)
    total = np.empty(k)
    for b in range(code_start.shape[0]):
        m = n_rows[b]
        width = n_columns[b]
        for j in range(width):
            s = slot_start[b] + j
            missing_code = missing_codes[s]
            column = np.empty(m, dtype=np.int64)
            for i in range(m):
                column[i] = codes[code_start[b] + i * width + j]
            if compressed[b]:
                # Bins over the distinct present codes of the column.
                ordered = np.unique(column)
                n_present = ordered.shape[0]
                if n_present and ordered[n_present - 1] == missing_code:
                    n_present -= 1
                present = ordered[:n_present]
                bins = np.searchsorted(present, column)
                for i in range(m):
                    if column[i] == missing_code:
                        bins[i] = n_present
            else:
                n_present = missing_code
                present = np.arange(n_present)
                bins = column
            n_bins = n_present + 1
            hist = np.zeros((n_bins, k))
            counts = np.zeros(n_bins)
            first = sample_start[b]
            for i in range(m):
                bin_ = bins[i]
                counts[bin_] += 1.0
                if labels.shape[0]:
                    hist[bin_, labels[first + i]] += stats[first + i, 0]
                else:
                    for c in range(k):
                        hist[bin_, c] += stats[first + i, c]
            if n_present == 0:
                continue
            g, t, side = _score_slot(
                hist,
                counts,
                n_present,
                n_present,
                parent_cost[b],
                min_samples_leaf[b],
                min_weight_leaf[b],
                criterion,
                left,
                right,
                total,
                l2,
            )
            gain[s] = g
            best_bin[s] = present[t]
            missing_left[s] = side
    return gain, best_bin, missing_left


@_jit
def descend(
    values: np.ndarray,
    columns: np.ndarray,
    children_left: np.ndarray,
    children_right: np.ndarray,
    expression: np.ndarray,
    threshold: np.ndarray,
    missing_go_to_left: np.ndarray,
    is_categorical: np.ndarray,
    category_start: np.ndarray,
    category_codes: np.ndarray,
) -> np.ndarray:
    """Leaf of every sample; ``values[:, columns[e]]`` is expression ``e``.

    A categorical node sends left the codes in its slice of
    ``category_codes`` (sorted), as ``np.isin`` does.
    """
    n = values.shape[0]
    leaves = np.empty(n, dtype=np.int64)
    for i in range(n):
        node = 0
        while children_left[node] != -1:
            x = values[i, columns[expression[node]]]
            if x != x:
                go_left = missing_go_to_left[node]
            elif is_categorical[node]:
                code = np.int64(x)
                lo = category_start[node]
                hi = category_start[node + 1]
                position = lo + np.searchsorted(category_codes[lo:hi], code)
                go_left = position < hi and category_codes[position] == code
            else:
                go_left = x <= threshold[node]
            node = children_left[node] if go_left else children_right[node]
        leaves[i] = node
    return leaves


@_jit
def outer_histograms(
    matrix: np.ndarray,
    edges: np.ndarray,
    codes: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    n_bins: int,
    n_channels: int,
    table: np.ndarray,
    skip: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Histograms ``(q, n_bins, C)`` and counts ``(q, n_bins)`` of a condition scan.

    The bin of each value of ``matrix`` (shape ``(m, q)``) is
    ``np.searchsorted(edges, value)``, NaN in the last bin: the number of
    edges below the value. When ``codes`` is not empty it holds these bins
    already; when ``table`` is not empty the values are counts (whole and not
    negative) and ``table[k]`` is the bin of ``k``, every count past the table
    above all edges. As ``np.bincount`` over the row-major codes, every bin
    adds its samples in sample order. ``labels``/``stats`` are as for
    :func:`score_blocks`.

    ``skip`` 1 leaves out the values 0 and 2 the NaN values, which most
    samples of a condition hold, and gives their bin the node's totals minus
    the other bins. Only for statistics of whole numbers whose sums are exact
    (the caller checks), so that every sum is the same in any order.
    """
    use_codes = codes.shape[0] > 0
    use_table = table.shape[0] > 0
    n_edges = edges.shape[0]
    m = codes.shape[0] if use_codes else matrix.shape[0]
    q = codes.shape[1] if use_codes else matrix.shape[1]
    hist = np.zeros((q, n_bins, n_channels))
    counts = np.zeros((q, n_bins))
    classification = labels.shape[0] > 0
    skipping = skip > 0 and not use_codes
    skip_bin = n_bins - 1
    if skip == 1:
        if use_table:
            skip_bin = table[0]
        else:
            skip_bin = 0
            for e in range(n_edges):
                skip_bin += edges[e] < 0.0
    for i in range(m):
        for j in range(q):
            if use_codes:
                bin_ = codes[i, j]
            else:
                x = matrix[i, j]
                if skipping and (x == 0.0 if skip == 1 else x != x):
                    continue
                if x != x:
                    bin_ = n_bins - 1
                elif use_table:
                    k = int(x)
                    bin_ = table[k] if k < table.shape[0] else n_edges
                else:
                    # A count of comparisons, which compilers vectorize: far
                    # faster than a binary search over a few dozen edges.
                    bin_ = 0
                    for e in range(n_edges):
                        bin_ += edges[e] < x
            counts[j, bin_] += 1.0
            if classification:
                hist[j, bin_, labels[i]] += stats[i, 0]
            else:
                for c in range(n_channels):
                    hist[j, bin_, c] += stats[i, c]
    if skipping:
        total = np.zeros(n_channels)
        for i in range(m):
            if classification:
                total[labels[i]] += stats[i, 0]
            else:
                for c in range(n_channels):
                    total[c] += stats[i, c]
        for j in range(q):
            # The skipped bin also holds the other values that fall in it.
            rest = 0.0
            for b in range(n_bins):
                if b != skip_bin:
                    rest += counts[j, b]
            counts[j, skip_bin] = m - rest
            for c in range(n_channels):
                rest = 0.0
                for b in range(n_bins):
                    if b != skip_bin:
                        rest += hist[j, b, c]
                hist[j, skip_bin, c] = total[c] - rest
    return hist, counts


@_jit
def fill_condition_matrix(
    hist: np.ndarray,
    offsets: np.ndarray,
    n_codes: np.ndarray,
    modes: np.ndarray,
    q: int,
) -> np.ndarray:
    """Per-sample totals of rows matching every condition, one column each.

    ``hist`` holds one row per sample and the code counts of every column
    side by side, column ``c`` at ``offsets[c]`` with ``n_codes[c]`` present
    codes and then the missing code. ``modes[c]``: 0 for ``==`` (the counts
    of the codes), 1 for ``<=`` (their cumulative sums), 2 for ``>`` (the
    present total minus them), 3 for ``<=`` then ``>``. The sums run along
    the codes as ``np.cumsum``, the total as ``le[-1] + hist[last]``.
    """
    m = hist.shape[0]
    out = np.empty((m, q))
    for i in range(m):
        at = 0
        for c in range(offsets.shape[0]):
            o = offsets[c]
            k = n_codes[c]
            mode = modes[c]
            if mode == 0:
                for t in range(k):
                    out[i, at + t] = hist[i, o + t]
                at += k
                continue
            n = k - 1
            s = 0.0
            if mode != 2:
                for t in range(n):
                    s += hist[i, o + t]
                    out[i, at + t] = s
                if mode == 1:
                    at += n
                    continue
                total = out[i, at + n - 1] + hist[i, o + n] if n else hist[i, o + n]
                for t in range(n):
                    out[i, at + n + t] = total - out[i, at + t]
                at += 2 * n
                continue
            for t in range(n):
                s += hist[i, o + t]
            total = s + hist[i, o + n] if n else hist[i, o + n]
            s = 0.0
            for t in range(n):
                s += hist[i, o + t]
                out[i, at + t] = total - s
            at += n
    return out
