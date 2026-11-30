"""Split search on binned blocks of candidate features.

A *block* is a matrix of integer codes, one column per candidate feature and
one row per sample of the node. Numeric columns hold bin codes (``code <= k``
means ``value <= edges[k]``) with a per-column missing code; categorical
columns hold category codes. Every candidate threshold of every column is
scored at once from histograms of the node statistics.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink.tree._criteria import (
    Criterion,
    Gini,
    RegularizedSquaredError,
    SquaredError,
)

__all__ = [
    "NodeStats",
    "NumericBlock",
    "SplitResult",
    "best_categorical_split",
    "best_numeric_blocks",
    "best_numeric_splits",
    "exact_split",
    "numba_criterion",
    "numba_l2",
    "numeric_histograms",
    "score_numeric",
    "score_values",
]

Array = npt.NDArray[np.float64]

# Size a category of a node needs to be ordered in a categorical split (see
# best_categorical_split), as MIN_CAT_SUPPORT in scikit-learn's
# HistGradientBoosting.
_MIN_CATEGORY_SIZE = 10.0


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

    def class_labels(self) -> npt.NDArray[np.int64]:
        """Class code of each sample (classification only)."""
        assert self.labels is not None
        return np.asarray(self.labels, dtype=np.int64)

    def label_weights(self) -> Array:
        """Weight of each sample: its statistic in the channel of its class."""
        labels = self.class_labels()
        return self.stats[np.arange(len(labels)), labels]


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
    out: Array, ok: npt.NDArray[np.bool_], parent_cost: float | Array, cost: Array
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
    min_samples_leaf: float | Array,
    min_weight_leaf: float | Array,
) -> npt.NDArray[np.bool_]:
    """Mark the splits whose children both reach the minimum size and weight.

    The limits may be arrays that broadcast against the counts (one row per
    column of a batch); a row whose weight limit is 0 is not checked for
    weight, as when it is scored alone.
    """
    ok = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    ok &= (n_left > 0) & (n_right > 0)
    if isinstance(min_weight_leaf, np.ndarray):
        if np.any(min_weight_leaf > 0):
            heavy = (criterion.weight(left) >= min_weight_leaf) & (
                criterion.weight(right) >= min_weight_leaf
            )
            ok &= heavy | (min_weight_leaf <= 0)
    elif min_weight_leaf > 0:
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
    parent_cost: float | Array,
    *,
    min_samples_leaf: float | Array,
    min_weight_leaf: float | Array,
) -> tuple[Array, np.ndarray, np.ndarray, Array, Array]:
    """Best threshold of every column from its histogram.

    ``parent_cost`` and the two limits are numbers, or arrays of shape
    ``(n_columns, 1)`` when the columns come from different nodes (see
    :func:`best_numeric_blocks`). Every column is scored on its own, so a
    column gets the same result alone or in a batch.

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
        ok2 = _valid(
            criterion,
            l2,
            r2,
            nl2,
            nr2,
            _rows(min_samples_leaf, rows),
            _rows(min_weight_leaf, rows),
        )
        sub = gains[1] if every else np.full((l2.shape[0], n_bins - 1), -np.inf)
        _set_gains(
            sub, ok2, _rows(parent_cost, rows), _children_cost(criterion, l2, r2)
        )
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


def _rows(value: float | Array, rows: slice | np.ndarray) -> float | Array:
    """Take the rows ``rows`` of a per-column parameter; a number applies to all."""
    return value[rows] if isinstance(value, np.ndarray) else value


@dataclass(frozen=True)
class NumericBlock:
    """Numeric base columns of one node, to be scored by :func:`best_numeric_blocks`.

    ``codes`` has one row per sample of the node and one column per feature;
    ``missing_codes`` is the code of the missing values of each column (also
    its number of present bins). The other fields are those of
    :func:`score_numeric`.
    """

    codes: np.ndarray
    missing_codes: npt.NDArray[np.int64]
    node: NodeStats
    parent_cost: float
    min_samples_leaf: float
    min_weight_leaf: float


# A batch of blocks is binned at once while it holds at most this many codes
# and histogram entries, so that its index arrays and the histograms scored
# from them (a few arrays of the histogram's size) stay a few tens of
# megabytes, whatever the number of classes.
_BATCH_ELEMENTS = 1 << 21


def best_numeric_blocks(
    blocks: Sequence[NumericBlock], criterion: Criterion, *, numba: bool = False
) -> list[tuple[Array, npt.NDArray[np.int64], npt.NDArray[np.bool_]]]:
    """Best threshold of every column of several nodes, nodes batched together.

    Returns, per block, the ``gain``, the bin code and the missing side of
    the best split of each column, as :func:`score_numeric` gives them for
    the block alone: left is ``code <= bin``.

    A node costs a few dozen NumPy calls whatever its size, which dominates
    the growth of small nodes; scoring the nodes of many trees together (see
    :func:`~sklink.tree._builder.grow_trees`) pays these calls once per
    batch. Every bin of a batched histogram receives the samples of one
    column of one node, in the order of the node alone, so its sums are the
    same, and every column is scored on its own. A node with fewer samples
    than half its bins is binned over its own distinct codes, which gives the
    same splits on far fewer bins; a node too large for one batch is binned
    in chunks, as on its own.

    With ``numba=True`` the batches are scored by a compiled kernel that gives
    the same results, when the criterion allows it (see :func:`numba_criterion`).
    """
    results: list[Any] = [None] * len(blocks)
    code = -1
    if numba and blocks:
        code = numba_criterion(
            criterion, blocks[0].node.n_channels, [b.node.stats for b in blocks]
        )
    small: list[int] = []
    full: list[int] = []
    for i, block in enumerate(blocks):
        m, n_columns = block.codes.shape
        n_bins = int(block.missing_codes.max()) + 1
        if 2 * m < n_bins:
            small.append(i)
        elif m > max(1, _BATCH_ELEMENTS // n_columns):
            results[i] = _score_chunked(block, criterion)
        else:
            full.append(i)
    if code >= 0:
        # The kernel bins each node on its own; the batches only bound the
        # memory of the codes and statistics gathered for it.
        compressed_blocks = set(small)
        group: list[int] = []
        group_size = 0
        for i in small + full:
            elements = _batch_elements(blocks[i], i in compressed_blocks)
            if group and group_size + elements > _BATCH_ELEMENTS:
                _score_batch_numba(blocks, code, results, group, numba_l2(criterion))
                group, group_size = [], 0
            group.append(i)
            group_size += elements
        if group:
            _score_batch_numba(blocks, code, results, group, numba_l2(criterion))
        return results
    for members in (small, full):
        compressed = members is small
        batch: list[int] = []
        size = 0
        for i in members:
            elements = _batch_elements(blocks[i], compressed)
            if batch and size + elements > _BATCH_ELEMENTS:
                _score_batch(blocks, batch, criterion, compressed, results)
                batch, size = [], 0
            batch.append(i)
            size += elements
        if batch:
            _score_batch(blocks, batch, criterion, compressed, results)
    return results


def _batch_elements(block: NumericBlock, compressed: bool) -> int:
    """Count what a block adds to a batch: its codes, or its histogram if larger.

    Counting codes alone, a batch of the nodes of many trees with many
    classes would hold histograms many times as large as one node's.
    """
    m, n_columns = block.codes.shape
    n_bins = int(block.missing_codes.max()) + 1
    if compressed:  # bins over the node's own codes, missing last
        n_bins = min(n_bins, m + 2)
    return int(max(block.codes.size, n_columns * n_bins * block.node.n_channels))


def numba_criterion(
    criterion: Criterion, n_channels: int, weights: Sequence[Array]
) -> int:
    """Code of ``criterion`` for the Numba kernels, or -1 to stay with NumPy.

    The kernels add the channels of a row in one fixed order. NumPy sums two
    channels in the only possible order, and regression costs read single
    channels, so these always give the same bits. The Gini cost of three or
    more classes goes through ``np.einsum``, whose order of additions depends
    on the CPU; any order gives the same bits when the class ``weights`` of
    the samples are integers small enough to be added exactly. ``weights``
    holds the statistics of each node (or histogram) scored on its own.
    Entropy uses NumPy's own logarithm and always stays with NumPy. The
    squared error with an L2 penalty takes its penalty from :func:`numba_l2`.
    """
    from sklink.tree import _numba_kernels as kernels

    if isinstance(criterion, SquaredError):
        return kernels.SQUARED_ERROR
    if isinstance(criterion, RegularizedSquaredError):
        return kernels.REGULARIZED_SQUARED_ERROR
    if not isinstance(criterion, Gini):
        return -1
    if n_channels <= 2:
        return kernels.GINI
    exact = all(
        bool(np.all(w == np.floor(w))) and float(w.sum()) < 2.0**26 for w in weights
    )
    return kernels.GINI if exact else -1


def numba_l2(criterion: Criterion) -> float:
    """Return the L2 penalty of ``criterion`` for the Numba kernels (0 without one)."""
    if isinstance(criterion, RegularizedSquaredError):
        return criterion.l2
    return 0.0


def _score_batch_numba(
    blocks: Sequence[NumericBlock],
    code: int,
    results: list[Any],
    indices: list[int],
    l2: float,
) -> None:
    """Score the blocks ``indices`` with the Numba kernel."""
    from sklink.tree import _numba_kernels as kernels

    chosen = [blocks[i] for i in indices]
    n_rows = np.asarray([b.codes.shape[0] for b in chosen], dtype=np.int64)
    n_columns = np.asarray([b.codes.shape[1] for b in chosen], dtype=np.int64)
    sizes = n_rows * n_columns
    code_start = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    sample_start = np.concatenate(([0], np.cumsum(n_rows)[:-1])).astype(np.int64)
    slot_start = np.concatenate(([0], np.cumsum(n_columns))).astype(np.int64)
    # Kept in their own (small unsigned) dtype: the kernel reads any integers.
    codes = np.concatenate([b.codes.ravel() for b in chosen])
    missing_codes = np.concatenate([b.missing_codes for b in chosen]).astype(np.int64)
    compressed = np.asarray(
        [2 * b.codes.shape[0] < int(b.missing_codes.max()) + 1 for b in chosen]
    )
    first = chosen[0].node
    if first.labels is not None:
        labels = np.concatenate([b.node.class_labels() for b in chosen])
        stats = np.concatenate([b.node.label_weights() for b in chosen])[:, None]
    else:
        labels = np.empty(0, dtype=np.int64)
        stats = np.ascontiguousarray(np.concatenate([b.node.stats for b in chosen]))
    gain, bins, missing_left = kernels.score_blocks(
        codes,
        code_start,
        n_rows,
        n_columns,
        sample_start,
        slot_start,
        missing_codes,
        compressed,
        labels,
        np.ascontiguousarray(stats, dtype=np.float64),
        np.asarray([b.parent_cost for b in chosen], dtype=np.float64),
        np.asarray([b.min_samples_leaf for b in chosen], dtype=np.float64),
        np.asarray([b.min_weight_leaf for b in chosen], dtype=np.float64),
        code,
        first.n_channels,
        l2,
    )
    for k, i in enumerate(indices):
        lo, hi = slot_start[k], slot_start[k + 1]
        results[i] = (gain[lo:hi], bins[lo:hi], missing_left[lo:hi])


def _score_chunked(
    block: NumericBlock, criterion: Criterion
) -> tuple[Array, npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Score a large node from histograms of chunks of its samples, added up."""
    m, n_columns = block.codes.shape
    n_bins = int(block.missing_codes.max()) + 1
    step = max(1, _BATCH_ELEMENTS // n_columns)
    node = block.node
    hist: Array | None = None
    counts: Array | None = None
    for lo in range(0, m, step):
        part = slice(lo, lo + step)
        h, c = numeric_histograms(
            block.codes[part],
            block.missing_codes,
            n_bins,
            NodeStats(
                node.stats[part],
                node.counts[part],
                None if node.labels is None else node.labels[part],
                node.n_channels,
            ),
        )
        hist = h if hist is None else hist + h
        counts = c if counts is None else counts + c
    assert hist is not None
    assert counts is not None
    gain, bins, missing_left, _, _ = score_numeric(
        hist,
        counts,
        block.missing_codes,
        criterion,
        block.parent_cost,
        min_samples_leaf=block.min_samples_leaf,
        min_weight_leaf=block.min_weight_leaf,
    )
    return gain, bins.astype(np.int64), missing_left


def _score_batch(
    blocks: Sequence[NumericBlock],
    members: list[int],
    criterion: Criterion,
    compressed: bool,
    results: list[Any],
) -> None:
    """Score the blocks ``members`` with one histogram and one scoring pass.

    Every column of every block is one row (a *slot*) of the batch.
    """
    chosen = [blocks[i] for i in members]
    widths = np.asarray([b.codes.shape[1] for b in chosen], dtype=np.int64)
    first_slot = np.concatenate(([0], np.cumsum(widths)))
    n_slots = int(first_slot[-1])
    missing_codes = np.concatenate([b.missing_codes for b in chosen])
    stride = int(missing_codes.max()) + 1
    uniq = start = None
    if compressed:
        # Slot of every code, in the row-major order of each block.
        slot = np.concatenate(
            [
                np.broadcast_to(
                    np.arange(first_slot[k], first_slot[k + 1]), b.codes.shape
                ).ravel()
                for k, b in enumerate(chosen)
            ]
        )
        codes = np.concatenate([b.codes.ravel() for b in chosen]).astype(np.int64)
        # Rank of every code among the distinct codes of its slot; the
        # missing code is the largest of its column, so it ranks last.
        keys = slot * stride + codes
        uniq, inverse = np.unique(keys, return_inverse=True)
        start = np.searchsorted(uniq // stride, np.arange(n_slots))
        n_distinct = np.diff(np.append(start, uniq.size))
        last = uniq[np.maximum(start + n_distinct - 1, 0)] % stride
        has_missing = (n_distinct > 0) & (last == missing_codes)
        present = n_distinct - has_missing
        n_bins = int(present.max(initial=0)) + 2
        missing = codes == missing_codes[slot]
        codes = inverse.reshape(-1) - start[slot]
        codes[missing] = n_bins - 1
        limits = present.astype(np.int64)
        flat = slot * n_bins + codes
    else:
        n_bins = stride
        limits = missing_codes
        # Pack each block directly into its section of the bincount input.
        # Broadcasting the column offsets keeps the sample order intact.
        flat = np.empty(sum(b.codes.size for b in chosen), dtype=np.int64)
        cursor = 0
        for k, block in enumerate(chosen):
            stop = cursor + block.codes.size
            target = flat[cursor:stop].reshape(block.codes.shape)
            offsets = np.arange(first_slot[k], first_slot[k + 1]) * n_bins
            np.add(block.codes, offsets, out=target)
            np.copyto(
                target,
                offsets + (n_bins - 1),
                where=block.codes == block.missing_codes,
            )
            cursor = stop
    size = n_slots * n_bins
    counts = np.bincount(flat, minlength=size).astype(np.float64)
    k = chosen[0].node.n_channels
    if chosen[0].node.labels is not None:
        labels = np.concatenate(
            [np.repeat(b.node.class_labels(), b.codes.shape[1]) for b in chosen]
        )
        weights = np.concatenate(
            [np.repeat(b.node.label_weights(), b.codes.shape[1]) for b in chosen]
        )
        flat *= k
        flat += labels
        hist = np.bincount(flat, weights=weights, minlength=size * k).reshape(
            n_slots, n_bins, k
        )
    else:
        hist = np.empty((n_slots, n_bins, k))
        for c in range(k):
            weights = np.concatenate(
                [np.repeat(b.node.stats[:, c], b.codes.shape[1]) for b in chosen]
            )
            hist[:, :, c] = np.bincount(flat, weights=weights, minlength=size).reshape(
                n_slots, n_bins
            )

    def per_slot(values: list[float]) -> Array:
        return np.repeat(np.asarray(values, dtype=np.float64), widths)[:, None]

    gain, bins, missing_left, _, _ = score_numeric(
        hist,
        counts.reshape(n_slots, n_bins),
        limits,
        criterion,
        per_slot([b.parent_cost for b in chosen]),
        min_samples_leaf=per_slot([b.min_samples_leaf for b in chosen]),
        min_weight_leaf=per_slot([b.min_weight_leaf for b in chosen]),
    )
    bins = bins.astype(np.int64)
    if compressed:
        assert uniq is not None
        assert start is not None
        # Back from ranks to the codes of the columns (only valid bins).
        valid = bins < limits
        position = np.where(valid, start + bins, 0)
        bins = np.where(valid, uniq[position] % stride, bins)
    for k_block, i in enumerate(members):
        lo, hi = first_slot[k_block], first_slot[k_block + 1]
        results[i] = (gain[lo:hi], bins[lo:hi], missing_left[lo:hi])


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
    sizes: Array | None = None,
    sparse: npt.NDArray[np.bool_] | None = None,
) -> SplitResult:
    """Best subset split of one categorical column (missing code ``n_categories``).

    Categories are ordered by a target statistic and split as a prefix of that
    order, which is exact for binary classification and regression. For
    multiclass targets each class gives one order (one-versus-rest).

    With ``sizes`` (how many samples each sample stands for, see
    ``TrainingData.weight_unit``), a category of the
    node whose samples stand for fewer than ``_MIN_CATEGORY_SIZE`` is not
    ordered: it goes right, as the categories absent from the node do.
    Ordered by their own targets, categories of a sample or two each would
    otherwise give a split that sorts the samples by their target and only
    memorizes them, such as the merchant most of a customer's orders are at.
    The categories that ``sparse`` marks, which too few training entities
    reach (see ``TrainingData.sparse_categories``), go right too.
    """
    hist, counts = _histograms(
        codes.reshape(-1, 1).astype(np.int64), n_categories + 1, node
    )
    hist, counts = hist[0], counts[0]
    cats, miss = hist[:-1], hist[-1]
    cat_n, miss_n = counts[:-1], counts[-1]
    rare = np.zeros(cats.shape[1])
    rare_n = 0.0
    if sizes is not None:
        support = np.bincount(
            codes.astype(np.int64), weights=sizes, minlength=n_categories + 1
        )[:-1]
        # A relative margin: sizes summed in another order must not move a
        # category across the limit.
        few = (cat_n > 0) & (support < _MIN_CATEGORY_SIZE * (1 - 1e-9))
    else:
        few = np.zeros(n_categories, dtype=bool)
    if sparse is not None:
        few |= (cat_n > 0) & sparse
    if few.any():
        rare, rare_n = cats[few].sum(axis=0), float(cat_n[few].sum())
        cat_n = np.where(few, 0.0, cat_n)
    present = np.flatnonzero(cat_n > 0)
    if present.size < 1 or (present.size < 2 and miss_n == 0 and rare_n == 0):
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
        total, total_n = left[-1] + rare, left_n[-1] + rare_n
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
