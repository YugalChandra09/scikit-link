"""Leaf weights of related rows: a small tree over the rows of one path.

Relboost-style candidates of gradient boosting. For one path, a tree of depth
``depth`` is fitted on the rows the samples reach: each row carries the working
response of its sample, and its leaves split the rows on the condition columns
of that path. The value of a sample is then the sum (or the mean) of the leaf
values of its rows, which is the linear combination
``sum_l value_l * count(path[conditions of leaf l])`` (divided by
``count(path)`` for the mean): a :class:`~sklink.expressions.LeafSum`. Rows
missing on a column the tree splits on match neither side, as for a learned
condition, and add nothing; so do the rows of a category without a code of
its own (beyond ``max_categories``): the side opposite to ``== label`` is
``in`` the other coded labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sklink.expressions import Aggregate, Condition, LeafSum
from sklink.tree._data import CondColumn, Family

# (column index, op, bin code) as the builder's learned conditions, plus "!="
# (the other coded categories).
_Split = tuple[int, str, int]


@dataclass(frozen=True)
class RowTree:
    """Leaves of a tree over the rows of one family: conditions and values."""

    leaves: tuple[tuple[tuple[_Split, ...], float], ...]
    n_splits: int


def fit_row_tree(
    family: Family,
    rows: npt.NDArray[np.int64],
    target: npt.NDArray[np.float64],
    weight: npt.NDArray[np.float64],
    sizes: npt.NDArray[np.float64],
    depth: int,
    min_rows: float,
) -> RowTree | None:
    """Fit a least-squares tree of ``depth`` on ``rows`` (``None``: no split).

    ``target``, ``weight`` and ``sizes`` (how many rows each one stands for,
    as repeated samples would repeat it) are per row; a leaf holds at least
    ``min_rows`` of those sizes. Leaf values are centred on the
    weighted mean of all the rows, so that a sample whose rows look like the
    others' gets about 0 from the sum.
    """
    usable = [c for c, column in enumerate(family.cond) if column.n_codes >= 2]
    if not usable or rows.size == 0:
        return None
    total_w = float(weight.sum())
    if total_w <= 0:
        return None
    mean = float(np.dot(weight, target)) / total_w
    leaves: list[tuple[tuple[_Split, ...], float]] = []
    n_splits = 0

    def grow(index: np.ndarray, path: tuple[_Split, ...], level: int) -> None:
        nonlocal n_splits
        w = weight[index]
        sw = float(w.sum())
        if sw <= 0:
            return
        # Six significant digits: the name of the expression holds them all.
        value = float(f"{float(np.dot(w, target[index])) / sw - mean:.6g}")
        best = None
        if level < depth and float(sizes[index].sum()) >= 2 * min_rows:
            best = _best_split(
                family, rows[index], target[index], w, sizes[index], usable, min_rows
            )
        if best is None:
            leaves.append((path, value))
            return
        split, complement = best
        n_splits += 1
        codes = family.cond[split[0]].codes[rows[index]].astype(np.int64)
        for side in (split, complement):
            grow(
                index[_side_mask(family.cond[side[0]], side, codes)],
                (*path, side),
                level + 1,
            )

    grow(np.arange(rows.size), (), 0)
    if n_splits == 0:
        return None
    return RowTree(tuple(leaves), n_splits)


def _side_mask(
    column: CondColumn, split: _Split, codes: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    _, op, k = split
    present = codes < column.n_codes
    if op == "==":
        return codes == k  # type: ignore[no-any-return]
    if op == "!=":
        return (codes != k) & present  # type: ignore[no-any-return]
    if op == "<=":
        return codes <= k
    return (codes > k) & present


def _best_split(
    family: Family,
    rows: npt.NDArray[np.int64],
    target: npt.NDArray[np.float64],
    weight: npt.NDArray[np.float64],
    sizes: npt.NDArray[np.float64],
    usable: list[int],
    min_rows: float,
) -> tuple[_Split, _Split] | None:
    """Best split of the rows by least squares, on the present rows of a column."""
    best_gain = 1e-12
    best: tuple[_Split, _Split] | None = None
    wz = weight * target
    for c in usable:
        column = family.cond[c]
        n = column.n_codes
        codes = column.codes[rows].astype(np.int64)
        cnt = np.bincount(codes, weights=sizes, minlength=n + 1)[:n]
        sw = np.bincount(codes, weights=weight, minlength=n + 1)[:n]
        sz = np.bincount(codes, weights=wz, minlength=n + 1)[:n]
        tw, tz, tc = sw.sum(), sz.sum(), cnt.sum()
        if tw <= 0:
            continue
        if column.categorical:
            lw, lz, lc = sw, sz, cnt
        else:
            lw, lz, lc = np.cumsum(sw)[:-1], np.cumsum(sz)[:-1], np.cumsum(cnt)[:-1]
        rw, rz, rc = tw - lw, tz - lz, tc - lc
        ok = (lc >= min_rows) & (rc >= min_rows) & (lw > 0) & (rw > 0)
        if not ok.any():
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = lz**2 / lw + rz**2 / rw - tz**2 / tw
        gain = np.where(ok, gain, -np.inf)
        k = int(np.argmax(gain))
        if gain[k] > best_gain:
            best_gain = float(gain[k])
            if column.categorical:
                best = ((c, "==", k), (c, "!=", k))
            else:
                best = ((c, "<=", k), (c, ">", k))
    return best


def leaf_values(
    family: Family,
    tree: RowTree,
    samples: npt.NDArray[np.int64],
    mean: bool,
) -> npt.NDArray[np.float64]:
    """Return the value of ``samples``: their rows' leaf values, in leaf order.

    Computed as ``sum_l value_l * count_l`` in the order of the leaves, as
    :func:`sklink.engine._leafsum.evaluate_groups_with_leaf_sums` does from
    the counts of the database, so that fit and predict give the same
    numbers.
    """
    from sklink.tree._builder import _gather

    rows, local = _gather(family.offsets, samples)
    m = len(samples)
    out = np.zeros(m)
    for conds, value in tree.leaves:
        mask = np.ones(rows.size, dtype=bool)
        for split in conds:
            column = family.cond[split[0]]
            mask &= _side_mask(column, split, column.codes[rows].astype(np.int64))
        counts = np.bincount(local[mask], minlength=m).astype(np.float64)
        out = out + value * counts
    if mean:
        total = family.total_rows[samples]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(total > 0, out / total, np.nan)
    return out


def leaf_expression(family: Family, tree: RowTree, mean: bool) -> LeafSum:
    """Return the expression of a row tree, from the bins of its conditions."""
    terms = []
    for conds, value in tree.leaves:
        where = tuple(_condition(family.cond[c], op, k) for c, op, k in conds)
        terms.append((Aggregate("count", family.path, None, where), float(value)))
    return LeafSum("mean" if mean else "sum", family.path, tuple(terms))


def _condition(column: CondColumn, op: str, k: int) -> Condition:
    if column.categorical:
        labels = [v.item() if isinstance(v, np.generic) else v for v in column.edges]
        if op == "!=":
            # The other labels with a code: rows of the others match neither side.
            others = tuple(v for i, v in enumerate(labels) if i != int(k))
            if len(others) == 1:
                return Condition(column.name, "==", others[0], column.lookup)
            return Condition(column.name, "in", others, column.lookup)
        return Condition(column.name, "==", labels[int(k)], column.lookup)
    threshold = float(column.edges[int(k)])
    if column.ranked is not None:
        return column.ranked_condition(op, threshold)
    return Condition(column.name, op, threshold, column.lookup)  # type: ignore[arg-type]
