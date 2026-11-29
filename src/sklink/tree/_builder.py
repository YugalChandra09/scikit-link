"""Growth of a relational decision tree on prepared training data.

Every node scores three kinds of questions with the same criterion:

* base features (columns of ``X``, attributes and unconditioned aggregates),
  from histograms on bin codes computed once in ``fit``;
* conditioned aggregates of every one-to-many path: for every candidate
  condition on a column of the last table, or of a table its rows look up
  through many-to-one hops, ``count``, ``proportion``, ``sum``
  and ``mean`` of the matching rows of each sample are obtained at once from a
  per-sample histogram of condition codes and its cumulative sum, then scored
  on a grid of outer thresholds;
* a second condition, searched for the best few first conditions (beam).

The best few conditioned candidates are then refined: numeric conditions move to
the best cut between the neighbouring grid points, and the outer threshold is
the exact CART threshold of the resulting per-sample values.
"""

import contextlib
import functools
import hashlib
import heapq
import json
import math
import zlib
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, TypeVar

import numpy as np
import numpy.typing as npt
import scipy.sparse

from sklink._numba import use_numba
from sklink.expressions import Aggregate, Condition, Expression, SampleFeature
from sklink.tree._binning import make_edges, short_threshold, short_threshold_sorted
from sklink.tree._criteria import (
    Criterion,
    Entropy,
    RegularizedSquaredError,
    SquaredError,
)
from sklink.tree._data import CondColumn, Family, TrainingData
from sklink.tree._splitter import (
    NodeStats,
    NumericBlock,
    best_categorical_split,
    best_numeric_blocks,
    exact_split,
    numba_criterion,
    numba_l2,
    score_numeric,
    score_values,
)

__all__ = [
    "GrowParams",
    "NodeObserver",
    "RelationalTree",
    "SplitCandidates",
    "grow_tree",
    "grow_trees",
]

Array = npt.NDArray[np.float64]
_EPSILON = float(np.finfo(np.float64).eps)
_CHUNK_ELEMENTS = 1 << 21
# Below this many samples a node scores conditioned aggregates by sorting their
# values instead of binning them, which is exact and cheaper. A node is small
# when both its samples and their total size weight are below the limit, so
# that integer weights take the same path as repeated rows.
_SORT_LIMIT = 96
# Sibling subtraction keeps first-scan histograms while nodes wait (see
# _HistogramStore): best-first growth for the nodes in its heap, depth-first
# growth for the sibling pairs on its stack (one pair per level of the current
# path). This caps their total size in either mode; nodes beyond it compute
# their histograms directly (same result).
_HELD_HISTOGRAM_BYTES = 64 << 20
# Proportions are binned through a table of every (total, count) pair of a
# family, which grows with the square of its largest number of rows per sample;
# a family whose table would exceed this many entries (2 MiB of codes, a few
# more while it is built) bins them directly (same result).
_PROPORTION_TABLE_ENTRIES = 1 << 18
TREE_LEAF = -1
# ``categories_left`` of the nodes without categories: one shared, read-only
# array, which a pickle of the tree (from a worker, or saved) stores once
# instead of once per node.
_NO_CATEGORIES = np.empty(0, dtype=np.int64)
_NO_CATEGORIES.flags.writeable = False

_T = TypeVar("_T")
# The search of a node is a generator: it yields the numeric base columns of
# each node it scores, receives their best splits (see ``best_numeric_blocks``)
# and returns its result. The driver of a growth (``_drive``) can then score
# the nodes of several trees in one batch.
_Search = Generator[
    NumericBlock,
    tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.bool_]],
    _T,
]


# --------------------------------------------------------------------- tree
@dataclass
class SplitCandidates:
    """Best questions scored at the split nodes of a tree, the chosen one first.

    The candidates of node ``i`` are entries ``offsets[i]`` to
    ``offsets[i + 1] - 1`` of the per-candidate arrays; a leaf has none. The
    first entry of a split node is the question the node asks, with exactly its
    threshold or categories, missing side and ``improvement``; the others
    follow by decreasing ``improvement``. With ``condition_penalty``, the node
    asks the best question net of the cost of its conditions, so another may
    show a larger improvement. No two entries of a node ask the same question
    (same expression and threshold or categories). The table pickles
    compressed, so that it adds little to the size of a saved tree.

    Attributes
    ----------
    offsets : ndarray of shape (node_count + 1,)
        Start of the candidates of each node in the per-candidate arrays.
    expression : ndarray of shape (n_candidates,)
        Index in ``names`` of the question of each candidate.
    is_categorical : ndarray of shape (n_candidates,)
        Whether the candidate is a category subset.
    threshold : ndarray of shape (n_candidates,)
        Numeric threshold (go left when ``value <= threshold``); NaN for
        categorical candidates.
    category_offsets : ndarray of shape (n_candidates + 1,)
        Start of the left category codes of each candidate in
        ``category_codes`` (none for numeric candidates).
    category_codes : ndarray of shape (n_codes,)
        Left category codes, into ``vocabularies[expression[j]]``.
    missing_go_to_left : ndarray of shape (n_candidates,)
        Side of the missing values. For the chosen question it is the side the
        node uses; for the others, the side found while scoring them.
    improvement : ndarray of shape (n_candidates,)
        Weighted impurity decrease, on the scale of ``RelationalTree.improvement``.
    refined : ndarray of shape (n_candidates,)
        Whether the gain comes from the refinement step, which moves the
        conditions of an aggregate and its threshold to their exact best cuts.
        ``False`` for questions scored only in the first, binned pass.
    names : tuple of str
        Canonical names of the distinct questions of the candidates;
        ``expression`` indexes it. Names, not expression objects, keep the
        table small; :func:`sklink.expressions.parse` reads a relational one
        back, and a name that is a column of ``X`` is that column.
    vocabularies : tuple of ndarray or None
        Category labels of each entry of ``names`` (``None`` if numeric).

    See Also
    --------
    sklink.tree.RelationalTree : The fitted structure that holds this table in
        ``candidates``.
    sklink.plotting.SearchDisplay : Draw the questions scored at one node.
    """

    offsets: npt.NDArray[np.int64]
    expression: npt.NDArray[np.int64]
    is_categorical: npt.NDArray[np.bool_]
    threshold: Array
    category_offsets: npt.NDArray[np.int64]
    category_codes: npt.NDArray[np.int64]
    missing_go_to_left: npt.NDArray[np.bool_]
    improvement: Array
    refined: npt.NDArray[np.bool_]
    names: tuple[str, ...]
    vocabularies: tuple[np.ndarray | None, ...]

    # Arrays pickled as raw little-endian bytes, in this order.
    _PACKED = (
        ("offsets", "<i8"),
        ("expression", "<i8"),
        ("is_categorical", "|b1"),
        ("threshold", "<f8"),
        ("category_offsets", "<i8"),
        ("category_codes", "<i8"),
        ("missing_go_to_left", "|b1"),
        ("improvement", "<f8"),
        ("refined", "|b1"),
    )

    def __getstate__(self) -> dict[str, Any]:
        # Long, similar names and small integers compress several times over.
        # The vocabularies stay apart: they are the tree's own (shared in its
        # pickle) and may hold any label.
        arrays = [np.asarray(getattr(self, f), dtype=d) for f, d in self._PACKED]
        header = json.dumps({"sizes": [a.size for a in arrays], "names": self.names})
        body = b"".join(a.tobytes() for a in arrays)
        packed = zlib.compress(header.encode() + b"\n" + body)
        return {"packed": packed, "vocabularies": self.vocabularies}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A JSON header holds no raw newline: the first one ends it.
        header, _, body = zlib.decompress(state["packed"]).partition(b"\n")
        meta = json.loads(header)
        start = 0
        for (name, dtype), size in zip(self._PACKED, meta["sizes"], strict=True):
            array = np.frombuffer(body, dtype=dtype, count=size, offset=start)
            start += array.nbytes
            setattr(self, name, array.astype(np.dtype(dtype).newbyteorder("=")))
        self.names = tuple(meta["names"])
        self.vocabularies = state["vocabularies"]

    def of_node(self, node: int) -> range:
        """Positions of the candidates of ``node`` in the per-candidate arrays.

        Parameters
        ----------
        node : int
            Node id.

        Returns
        -------
        positions : range
            Empty for leaves.
        """
        return range(int(self.offsets[node]), int(self.offsets[node + 1]))

    def categories(self, j: int) -> npt.NDArray[np.int64]:
        """Left category codes of candidate ``j`` (empty for numeric ones).

        Parameters
        ----------
        j : int
            Position of the candidate.

        Returns
        -------
        codes : ndarray of int
            Codes into ``vocabularies[expression[j]]``.
        """
        lo, hi = self.category_offsets[j], self.category_offsets[j + 1]
        return self.category_codes[lo:hi]


@dataclass
class RelationalTree:
    """Fitted tree structure as parallel arrays, one entry per node.

    ``expression[i]`` indexes the estimator's ``expressions_``; leaves have
    ``children_left[i] == children_right[i] == -1``. A sample goes left when the
    value is ``<= threshold[i]`` (numeric) or its category code is in
    ``categories_left[i]`` (categorical); missing values go left when
    ``missing_go_to_left[i]``. ``value`` holds class fractions (classification)
    or the mean target (regression), with shape ``(node_count, 1, n_values)``.

    Attributes
    ----------
    children_left, children_right : ndarray of shape (node_count,)
        Child node ids, ``-1`` for leaves.
    expression : ndarray of shape (node_count,)
        Index in ``expressions_`` of the question of each node, ``-2`` for
        leaves.
    threshold : ndarray of shape (node_count,)
        Threshold of each numeric node; the first left category code of a
        categorical node and ``-2`` for leaves.
    is_categorical : ndarray of shape (node_count,)
        Whether the question of each node is a category subset.
    categories_left : list of ndarray
        Category codes that go left, per node (empty for numeric questions).
    missing_go_to_left : ndarray of shape (node_count,)
        Side of the samples whose value is missing, per node.
    impurity : ndarray of shape (node_count,)
        Impurity of each node.
    n_node_samples : ndarray of shape (node_count,)
        Training samples with positive weight that reach each node.
    weighted_n_node_samples : ndarray of shape (node_count,)
        Their total weight.
    value : ndarray of shape (node_count, 1, n_values)
        Class fractions or mean target of each node.
    improvement : ndarray of shape (node_count,)
        Weighted impurity decrease of the split of each node (``0`` for leaves).
    candidates : SplitCandidates or None
        Best questions scored at each split node, or ``None`` when the tree
        was grown with ``record_candidates=0``.

    See Also
    --------
    sklink.tree.SplitCandidates : The questions scored at each split node.
    sklink.inspection.export_dict : The same structure as a dictionary, with
        the canonical name of each question.
    sklink.plotting.TreeDisplay : Draw the tree node by node.
    """

    children_left: npt.NDArray[np.int64]
    children_right: npt.NDArray[np.int64]
    expression: npt.NDArray[np.int64]
    threshold: Array
    is_categorical: npt.NDArray[np.bool_]
    categories_left: list[npt.NDArray[np.int64]]
    missing_go_to_left: npt.NDArray[np.bool_]
    impurity: Array
    n_node_samples: npt.NDArray[np.int64]
    weighted_n_node_samples: Array
    value: Array
    improvement: Array
    candidates: SplitCandidates | None = None

    @property
    def node_count(self) -> int:
        """Number of nodes."""
        return len(self.children_left)

    @property
    def feature(self) -> npt.NDArray[np.int64]:
        """Alias of ``expression``, named as in scikit-learn's trees."""
        return self.expression

    @property
    def n_leaves(self) -> int:
        """Number of leaves."""
        return int(np.count_nonzero(self.children_left == TREE_LEAF))

    @property
    def max_depth(self) -> int:
        """Depth of the deepest leaf (the root has depth 0)."""
        depth = np.zeros(self.node_count, dtype=np.int64)
        for i in range(self.node_count):
            for child in (self.children_left[i], self.children_right[i]):
                if child != TREE_LEAF:
                    depth[child] = depth[i] + 1
        return int(depth.max()) if self.node_count else 0

    def go_left(self, node: int, values: Array) -> npt.NDArray[np.bool_]:
        """Which samples go to the left child of ``node``.

        Parameters
        ----------
        node : int
            Id of a split node.
        values : ndarray of shape (n_samples,)
            Value of the node's expression for each sample; categorical values
            are codes, missing values NaN.

        Returns
        -------
        left : ndarray of shape (n_samples,)
            ``True`` for the samples that go left.
        """
        missing = np.isnan(values)
        if self.is_categorical[node]:
            codes = np.where(missing, -1, values).astype(np.int64)
            left = np.isin(codes, self.categories_left[node])
        else:
            left = values <= self.threshold[node]
        return np.where(missing, self.missing_go_to_left[node], left)

    def apply(self, values: Array) -> npt.NDArray[np.int64]:
        """Leaf of every sample.

        Parameters
        ----------
        values : ndarray of shape (n_samples, n_expressions)
            ``values[:, j]`` is expression ``j`` of ``expressions_``.

        Returns
        -------
        leaves : ndarray of shape (n_samples,)
            Node id of the leaf of each sample.
        """
        if use_numba():
            from sklink.tree import _numba_kernels as kernels

            nodes = np.flatnonzero(self.is_categorical)
            sizes = np.zeros(self.node_count + 1, dtype=np.int64)
            sizes[nodes + 1] = [len(self.categories_left[i]) for i in nodes]
            codes = [np.sort(np.asarray(self.categories_left[i])) for i in nodes]
            return kernels.descend(
                np.asarray(values, dtype=np.float64),
                np.arange(values.shape[1], dtype=np.int64),
                self.children_left,
                self.children_right,
                self.expression,
                self.threshold,
                self.missing_go_to_left,
                self.is_categorical,
                np.cumsum(sizes),
                np.concatenate(codes).astype(np.int64)
                if codes
                else np.empty(0, dtype=np.int64),
            )
        leaf, _ = self._descend(values, record=False)
        return leaf

    def decision_path(
        self, values: Array
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Nodes visited by every sample.

        Parameters
        ----------
        values : ndarray of shape (n_samples, n_expressions)
            ``values[:, j]`` is expression ``j`` of ``expressions_``.

        Returns
        -------
        samples, nodes : ndarray of shape (n_visits,)
            Visited ``(sample, node)`` pairs, sorted by sample then node.
        """
        _, visits = self._descend(values, record=True)
        return visits

    def _descend(
        self, values: Array, *, record: bool
    ) -> tuple[
        npt.NDArray[np.int64], tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]
    ]:
        # All samples move down one level at a time, whatever node they are
        # at: the work per level is a few array operations over the samples
        # still moving, not one Python step per split node. Each sample takes
        # the same comparison as :meth:`go_left`, so the leaves are the same.
        n = values.shape[0]
        node = np.zeros(n, dtype=np.int64)
        samples: list[np.ndarray] = [np.arange(n)] if record else []
        nodes: list[np.ndarray] = [node.copy()] if record else []
        active = np.flatnonzero(self.children_left[node] != TREE_LEAF)
        membership = _CategoryMembership(self) if active.size else None
        while active.size:
            current = node[active]
            x = values[active, self.expression[current]]
            missing = np.isnan(x)
            with np.errstate(invalid="ignore"):
                left = x <= self.threshold[current]
            assert membership is not None
            membership.apply(current, x, missing, left)
            np.copyto(left, self.missing_go_to_left[current], where=missing)
            next_node = np.where(
                left, self.children_left[current], self.children_right[current]
            )
            node[active] = next_node
            if record:
                samples.append(active)
                nodes.append(next_node)
            active = active[self.children_left[next_node] != TREE_LEAF]
        if record:
            s = np.concatenate(samples)
            v = np.concatenate(nodes)
            order = np.lexsort((v, s))
            return node, (s[order], v[order])
        return node, (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))


class _CategoryMembership:
    """Left categories of every categorical node of a tree, as one sorted table.

    :meth:`RelationalTree.go_left` tests one node at a time with ``np.isin``.
    To send the samples of many nodes down at once, every pair (node, left
    code) becomes one integer key, and a sample goes left when the key of its
    node and code is in the table.
    """

    def __init__(self, tree: "RelationalTree") -> None:
        nodes = np.flatnonzero(tree.is_categorical)
        self.any = nodes.size > 0
        if not self.any:
            return
        codes = [np.asarray(tree.categories_left[i], dtype=np.int64) for i in nodes]
        sizes = np.asarray([c.size for c in codes], dtype=np.int64)
        flat = np.concatenate(codes) if codes else np.empty(0, dtype=np.int64)
        # Codes are at least 0; ``stride - 1`` stands for any code that is in
        # no table, so that keys of different nodes never collide.
        self.stride = int(flat.max(initial=-1)) + 2
        keys = np.repeat(nodes, sizes) * self.stride + flat
        self.keys = np.sort(keys)
        self.is_categorical = tree.is_categorical

    def apply(
        self,
        nodes: np.ndarray,
        values: Array,
        missing: npt.NDArray[np.bool_],
        left: npt.NDArray[np.bool_],
    ) -> None:
        """Set ``left`` for the samples at categorical nodes (missing ones aside)."""
        if not self.any:
            return
        at = np.flatnonzero(self.is_categorical[nodes])
        if at.size == 0:
            return
        # As in ``go_left``: the code of a value is its integer part.
        codes = np.where(missing[at], -1, values[at]).astype(np.int64)
        outside = (codes < 0) | (codes >= self.stride - 1)
        codes[outside] = self.stride - 1
        keys = nodes[at] * self.stride + codes
        position = np.searchsorted(self.keys, keys)
        found = position < self.keys.size
        found[found] = self.keys[position[found]] == keys[found]
        left[at] = found


# ------------------------------------------------------------- parameters
@dataclass(frozen=True)
class GrowParams:
    """Stopping rules and search settings, already resolved to numbers."""

    criterion: Criterion
    classification: bool
    n_channels: int
    max_depth: float
    min_samples_split: int
    # A float when scaled to the share of a screened node's samples.
    min_samples_leaf: float
    min_weight_leaf: float
    max_features: int | None
    max_leaf_nodes: int | None
    min_impurity_decrease: float
    total_weight: float
    max_conditions: int
    # Gain a learned condition must pay (see _Builder.condition_cost).
    condition_penalty: float = 0.0
    # Search the conditions of a larger node on this many of its samples, then
    # score the best questions found on all of them (0: all samples).
    screen_samples: int = 0
    beam_width: int = 4
    n_refine: int = 3
    refine_bins: int = 64
    record_candidates: int = 0
    # Depth of the trees over related rows whose leaf weights are candidates
    # (0: none; see _Builder.leaf_candidates), fitted on half of the samples.
    leaf_weights: int = 0
    leaf_honest: bool = True
    # Score nodes with the Numba kernels (same results; see sklink._numba).
    numba: bool = False


class NodeObserver(Protocol):
    """Follows the growth of a tree node by node, and can stop it.

    ``begin`` is called before node ``i`` is created and searched, for
    ``i = 0, 1, ...``; ``end(i)`` once the node is final: split, or a leaf for
    good. A true return of ``end`` stops the growth: no node is searched any
    more and every node not yet split stays a leaf. The nodes that have begun
    still end (their return is then ignored); the others get no call.
    """

    def begin(self) -> None:
        """Node ``i`` (the next id) is about to be created and searched."""

    def end(self, node: int) -> bool:
        """Node ``node`` is final; return ``True`` to stop the growth."""


# ------------------------------------------------------------- candidates
_Cond = tuple[int, str, float]  # condition column index, operator, edge index or value


@dataclass(frozen=True)
class _ColumnSpec:
    """Codes of one condition column and the conditions scored on them."""

    codes: np.ndarray
    n_codes: int
    ops: list[str]
    conds: list[_Cond]
    # Codes of the scanned rows only, in their order, instead of all rows.
    positional: bool = False

    def take(self, rows: np.ndarray, r0: int, r1: int) -> np.ndarray:
        """Codes of the scanned rows ``r0:r1``."""
        return self.codes[r0:r1] if self.positional else self.codes[rows[r0:r1]]


def _column_spec(column: CondColumn, c: int) -> _ColumnSpec:
    n_codes = column.n_codes
    if column.categorical:
        conds: list[_Cond] = [(c, "==", float(k)) for k in range(n_codes)]
        return _ColumnSpec(column.codes, n_codes, ["=="], conds)
    n_edges = n_codes - 1
    conds = [(c, "<=", float(k)) for k in range(n_edges)]
    conds += [(c, ">", float(k)) for k in range(n_edges)]
    return _ColumnSpec(column.codes, n_codes, ["<=", ">"], conds)


@dataclass
class _Candidate:
    """A scored question; ``compute`` gives its exact value per node sample."""

    gain: float
    depth: int
    n_conditions: int
    # The canonical name (None: formatted from the expression when first
    # read) and the expression or what builds it when first read. Conditions
    # on many categories are long to build and to name, and most candidates
    # are neither chosen nor compared by name.
    _name: str | None
    threshold: float
    missing_left: bool
    _expression: Expression | Callable[[], Expression]
    compute: Callable[[], Array]
    categorical: bool = False
    left_categories: tuple[int, ...] = ()
    family: int | None = None
    prim: str = ""
    agg: int | None = None
    conds: tuple[_Cond, ...] = ()
    binned: bool = False
    refined: bool = False
    # Cost of its learned conditions (see _Builder.condition_cost), taken off
    # ``gain`` for the choice; ``gain + penalty`` is the impurity decrease.
    penalty: float = 0.0

    @property
    def expression(self) -> Expression:
        if not isinstance(self._expression, Expression):
            self._expression = self._expression()
        return self._expression

    @property
    def name(self) -> str:
        if self._name is None:
            self._name = self.expression.name
        return self._name

    def order(self) -> tuple[Any, ...]:
        return (self.depth, self.n_conditions, self.name, self.threshold)


def _better(a: _Candidate, b: _Candidate | None, tol: float) -> bool:
    if b is None:
        return True
    if a.gain > b.gain + tol:
        return True
    if a.gain < b.gain - tol:
        return False
    return a.order() < b.order()


def _leading(
    gains: Sequence[float],
    k: int,
    tol: float,
    key: Callable[[int], Any] | None = None,
) -> list[int]:
    """Return the indices of the ``k`` largest gains, largest first.

    Gains within ``tol`` of the largest remaining one are tied, because gains
    equal in exact arithmetic differ by rounding, which depends on the order
    of the sums (weighted samples against repeated ones, NumPy against Numba
    kernels). The first tied index wins, or the one with the smallest
    ``key(index)``.
    """
    chosen: list[int] = []
    left = list(range(len(gains)))
    while left and len(chosen) < k:
        top = max(gains[i] for i in left)
        tied = [i for i in left if gains[i] >= top - tol]
        pick = tied[0] if key is None or len(tied) == 1 else min(tied, key=key)
        chosen.append(pick)
        left.remove(pick)
    return chosen


def _top_index(gain: np.ndarray, tol: float) -> int:
    """Index of the largest gain, the first of those within ``tol`` of it.

    Returns the first index when no gain is finite.
    """
    finite = np.isfinite(gain)
    if not finite.any():
        return 0
    top = float(gain[finite].max())
    return int(np.flatnonzero(finite & (gain >= top - tol))[0])


# A recorded candidate: canonical name, threshold, left codes, missing side,
# improvement and whether it was refined.
_Record = tuple[str, float, tuple[int, ...] | None, bool, float, bool]


@dataclass
class _Split:
    candidate: _Candidate
    values: Array
    left: npt.NDArray[np.bool_]
    ranked: list[_Record] | None = None
    # Statistics of the two children, summed once for the missing side and
    # reused when the children are created.
    sums: tuple[Array, Array] | None = None


@dataclass(eq=False)  # compared by identity: keys of the histogram store
class _Node:
    samples: npt.NDArray[np.int64]
    depth: int
    parent: int
    is_left: bool
    weight: float
    impurity: float
    sums: Array
    cost: float  # weight times impurity, as the criterion scores a split
    split: _Split | None = None
    improvement: float = 0.0
    id: int = -1
    reported: bool = False  # began as a subtask of the observer, not yet ended


@dataclass(frozen=True)
class _Screen:
    """Samples a large node searches its related rows on (see ``screening``).

    Empty (``params`` is ``None``) when the node searches on all its samples.
    """

    params: "GrowParams | None" = None
    node: "_Node | None" = None
    stats: "NodeStats | None" = None
    cost: float = 0.0


def _independent_stream(
    rng: np.random.Generator | np.random.RandomState,
) -> np.random.Generator:
    """Return a generator seeded by ``rng``'s state, without drawing from it."""
    if isinstance(rng, np.random.RandomState):
        state: Any = rng.get_state(legacy=False)
    else:
        state = rng.bit_generator.state
    digest = hashlib.sha256(repr(_state_words(state)).encode()).digest()
    return np.random.default_rng(np.frombuffer(digest, dtype=np.uint32))


def _state_words(state: Any) -> Any:
    """Return a generator state as nested tuples of Python ints and strings."""
    if isinstance(state, dict):
        return tuple((k, _state_words(state[k])) for k in sorted(state))
    if isinstance(state, np.ndarray):
        return tuple(state.ravel().tolist())
    if isinstance(state, np.generic):
        return state.item()
    return state


# A primitive of a family: ``(prim, aggregated column or None)``.
_Key = tuple[str, int | None]
# Outer histograms of a condition scan, per primitive: statistics
# ``(q, n_bins, C)`` and counts ``(q, n_bins)``, one row per condition.
_Hists = dict[_Key, tuple[Array, Array]]
# Scores of a condition scan, per primitive: gain, threshold and missing
# direction of the best cut under each condition.
_Scores = dict[_Key, tuple[Array, Array, np.ndarray]]


@dataclass
class _Scan:
    """Conditions of a scan, their scores and the histograms they come from.

    ``hists`` is ``None`` for a small node, which is scored by sorting.
    """

    conds: list[_Cond]
    scores: _Scores
    hists: _Hists | None = None


class _HistogramStore:
    """Owner of the outer histograms kept for sibling subtraction.

    The first condition scan of a node bins every primitive of a family into
    outer histograms. With integer statistics a child's histograms are exactly
    its parent's minus its sibling's, so a node's own histograms are kept, per
    family, for two readers: its children, which receive them as their parent's
    when it splits, and its sibling, which subtracts them while its own search
    is pending. The histograms waiting in a growth are capped at ``budget``
    bytes (see ``_HELD_HISTOGRAM_BYTES``); nodes beyond it compute theirs
    directly, with the same result.
    """

    def __init__(self, enabled: bool, budget: int) -> None:
        self.enabled = enabled
        self.budget = budget
        self.held = 0  # bytes charged against the budget
        self._own: dict[_Node, dict[int, _Hists]] = {}
        self._parent: dict[_Node, dict[int, _Hists]] = {}
        self._sibling: dict[_Node, _Node] = {}
        self._lent: set[_Node] = set()  # done, kept only for the sibling
        self._charged: dict[_Node, int] = {}

    def first(
        self,
        node: _Node,
        f: int,
        prims: Sequence[_Key],
        sibling_hists: Callable[[_Node], _Hists],
    ) -> _Hists | None:
        """Histograms of the first scan of ``node`` on family ``f``, if known.

        Either the node's own, computed by its sibling, or its parent's minus
        its sibling's. The sibling's are computed with ``sibling_hists`` when
        missing and the sibling is no larger. ``None``: compute them directly.
        """
        own = self._own.get(node, {}).get(f)
        if own is not None:
            return own
        parent = self._parent.get(node, {}).pop(f, None)
        sibling = self._sibling.get(node)
        if parent is None or sibling is None:
            return None
        other = self._own.get(sibling, {}).get(f)
        if other is None:
            if len(sibling.samples) > len(node.samples):
                return None
            other = sibling_hists(sibling)
            if sibling.id < 0:  # not searched yet: it reads them as its own
                self.keep(sibling, f, other)
        if any(key not in parent or key not in other for key in prims):
            return None
        return {
            key: (parent[key][0] - other[key][0], parent[key][1] - other[key][1])
            for key in prims
        }

    def keep(self, node: _Node, f: int, hists: _Hists) -> None:
        """Keep the first-scan histograms of ``node`` on family ``f``."""
        self._own.setdefault(node, {})[f] = hists

    def searched(self, node: _Node) -> None:
        """Spend the parent's histograms of a searched node.

        Once both of a pair are searched, the sibling's own go too if it is done.
        """
        self._release(node)
        self._parent.pop(node, None)
        sibling = self._sibling.get(node)
        if sibling is not None and 0 <= sibling.id < node.id:
            del self._sibling[node], self._sibling[sibling]
            if sibling in self._lent:
                self._lent.discard(sibling)
                self._own.pop(sibling, None)

    def split(self, node: _Node, left: _Node, right: _Node) -> None:
        """Give the histograms of ``node`` to its children as their parent's."""
        own = self._own.get(node)
        if own:
            self._parent[left] = dict(own)
            self._parent[right] = dict(own)
            self._sibling[left], self._sibling[right] = right, left

    def done(self, node: _Node) -> None:
        """Drop the histograms of a node split or a leaf for good.

        They are only lent while its sibling's search is pending.
        """
        self._release(node)
        if node in self._sibling:
            self._lent.add(node)
        else:
            self._own.pop(node, None)

    def hold(self, node: _Node) -> None:
        """Keep the histograms of a node waiting in a best-first heap.

        Beyond the budget they are only lent to the sibling, if its search is
        pending, and the children compute theirs directly.
        """
        size = _histograms_nbytes(self._own.get(node, {}))
        if self.held + size <= self.budget:
            self._charge(node, size)
        elif node in self._sibling:
            self._lent.add(node)
        else:
            self._own.pop(node, None)

    def hold_pair(self, left: _Node, right: _Node) -> None:
        """Keep the parent's histograms of a pair waiting on a depth-first stack.

        Until ``right`` is searched they stay, and so do ``left``'s own: about
        twice as much. Beyond the budget the pair is unlinked.
        """
        parent = self._parent.get(right)
        if not parent:
            return
        size = 2 * _histograms_nbytes(parent)
        if self.held + size > self.budget:
            for child in (left, right):
                self._parent.pop(child, None)
                self._sibling.pop(child, None)
        else:
            self._charge(right, size)

    def _charge(self, node: _Node, size: int) -> None:
        self._charged[node] = self._charged.get(node, 0) + size
        self.held += size

    def _release(self, node: _Node) -> None:
        self.held -= self._charged.pop(node, 0)


@dataclass
class _Builder:
    data: TrainingData
    stats: Array  # (n_samples, n_channels)
    counts: Array  # 1 for samples with positive weight
    labels: npt.NDArray[np.int64] | None
    params: GrowParams
    rng: np.random.Generator | np.random.RandomState
    entity: str | None
    sizes: Array  # multiplicity of each sample (see grow_tree)
    histograms: _HistogramStore
    expressions: dict[str, int] = field(default_factory=dict)
    expression_list: list[Expression] = field(default_factory=list)
    _orders: list[tuple[int, int, str]] | None = None
    _distinct: dict[int, np.ndarray] = field(default_factory=dict)
    _n_conditions: dict[int, int] = field(default_factory=dict)
    _node_cost: "tuple[_Node, float] | None" = None
    _priority: np.ndarray | None = None
    _row_trees: dict[int, Any] = field(default_factory=dict)
    _leaf_values: dict[tuple[int, bool], np.ndarray] = field(default_factory=dict)
    _proportion_tables: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    # node arrays
    left: list[int] = field(default_factory=list)
    right: list[int] = field(default_factory=list)
    feature: list[int] = field(default_factory=list)
    threshold: list[float] = field(default_factory=list)
    categorical: list[bool] = field(default_factory=list)
    categories_left: list[npt.NDArray[np.int64]] = field(default_factory=list)
    missing_left: list[bool] = field(default_factory=list)
    impurity: list[float] = field(default_factory=list)
    n_samples: list[int] = field(default_factory=list)
    weighted: list[float] = field(default_factory=list)
    value: list[Array] = field(default_factory=list)
    improvement: list[float] = field(default_factory=list)
    observer: NodeObserver | None = None
    # set once the observer asks to stop: no node is searched any more
    stopped: bool = False
    # recorded candidates of the split nodes, by node id
    recorded: dict[int, list[_Record]] = field(default_factory=dict)
    _small: tuple[np.ndarray, bool] | None = None
    _groups: list[tuple[Any, ...]] | None = None
    _categorical: list[bool] | None = None

    # ------------------------------------------------------------ helpers

    def is_small(self, samples: np.ndarray) -> bool:
        """Whether a node is scored exactly by sorting (see ``_SORT_LIMIT``).

        Both its distinct samples (repeated rows count once) and their total
        size must be within the limit, so that integer weights and repeated
        rows, and weights of any scale, take the same path.
        """
        # Asked several times per node: the answer for the last node is kept.
        last = self._small
        if last is not None and last[0] is samples:
            return last[1]
        # A relative margin: sizes in units of the mean weight (see grow_tree)
        # summed in another order must not move a node across the limit.
        small = float(self.sizes[samples].sum()) <= _SORT_LIMIT * (1 + 1e-9)
        if small and len(samples) > _SORT_LIMIT:
            groups = self.data.sample_groups
            small = groups is not None and (
                np.unique(groups[samples]).size <= _SORT_LIMIT
            )
        self._small = (samples, small)
        return small

    def node_stats(self, samples: np.ndarray) -> NodeStats:
        return NodeStats(
            self.stats[samples],
            self.counts[samples],
            None if self.labels is None else self.labels[samples],
            self.params.n_channels,
        )

    def make_node(
        self, samples: np.ndarray, depth: int, parent: int, is_left: bool
    ) -> _Node:
        sums = self.stats[samples].sum(axis=0)
        crit = self.params.criterion
        weight = float(crit.weight(sums[None, :])[0])
        impurity = float(crit.impurity(sums[None, :])[0])
        cost = float(crit.cost(sums[None, :])[0])
        return _Node(samples, depth, parent, is_left, weight, impurity, sums, cost)

    def make_children(
        self, node: _Node, left: npt.NDArray[np.bool_], sums: tuple[Array, Array]
    ) -> tuple[_Node, _Node]:
        """Both children of a split, with the statistics already summed.

        The criterion works row by row, so scoring both children in one call
        gives each the value it would get on its own, in half the calls.
        """
        crit = self.params.criterion
        both = np.stack(sums)
        w = crit.weight(both).tolist()
        impurity = crit.impurity(both).tolist()
        cost = crit.cost(both).tolist()
        depth, i = node.depth + 1, node.id
        right = np.logical_not(left)
        samples = node.samples
        return (
            _Node(samples[left], depth, i, True, w[0], impurity[0], sums[0], cost[0]),
            _Node(samples[right], depth, i, False, w[1], impurity[1], sums[1], cost[1]),
        )

    def add_node(self, node: _Node) -> int:
        node_id = len(self.left)
        node.id = node_id
        if node.parent >= 0:
            if node.is_left:
                self.left[node.parent] = node_id
            else:
                self.right[node.parent] = node_id
        self.left.append(TREE_LEAF)
        self.right.append(TREE_LEAF)
        self.feature.append(-2)
        self.threshold.append(-2.0)
        self.categorical.append(False)
        self.categories_left.append(_NO_CATEGORIES)
        self.missing_left.append(False)
        self.impurity.append(node.impurity)
        # Every sample of a node has positive weight: it counts 1.
        self.n_samples.append(len(node.samples))
        self.weighted.append(node.weight)
        self.value.append(node.sums)  # turned into leaf values in ``tree``
        self.improvement.append(0.0)
        return node_id

    def _base_orders(self) -> list[tuple[int, int, str]]:
        if self._orders is None:
            self._orders = [
                (_depth(f.expression), _n_conditions(f.expression), f.expression.name)
                for f in self.data.base
            ]
        return self._orders

    def register(self, expression: Expression) -> int:
        name = expression.name
        if name not in self.expressions:
            self.expressions[name] = len(self.expression_list)
            self.expression_list.append(expression)
        return self.expressions[name]

    def is_leaf(self, node: _Node) -> bool:
        p = self.params
        n = float(len(node.samples))  # each sample of a node counts 1
        return (
            node.depth >= p.max_depth
            or n < p.min_samples_split
            or n < 2 * p.min_samples_leaf
            or node.weight < 2 * p.min_weight_leaf
            or node.impurity <= _EPSILON
        )

    # ------------------------------------------------------------- search
    def find_split(self, node: _Node) -> "_Search[None]":
        try:
            yield from self._find_split(node)
        finally:
            self.histograms.searched(node)

    def _find_split(self, node: _Node) -> "_Search[None]":
        if self.stopped or self.is_leaf(node):
            return
        p = self.params
        samples = node.samples
        stats = self.node_stats(samples)
        parent_cost = node.cost
        tol = 1e-12 * max(1.0, abs(parent_cost))
        best: _Candidate | None = None
        pool: list[_Candidate] | None = [] if p.record_candidates else None
        # As in scikit-learn, the search goes on beyond max_features groups
        # until at least one valid split is found.
        for groups in self.group_batches():
            if pool is not None:
                pool.clear()
            best = yield from self.best_candidate(
                node, stats, parent_cost, tol, groups, pool
            )
            if best is not None:
                break
        if best is None:
            return
        # The impurity decrease itself, before the cost of the conditions.
        improvement = max(best.gain + best.penalty, 0.0) / p.total_weight
        if improvement + _EPSILON < p.min_impurity_decrease:
            return
        values = best.compute()
        left = self._go_left(best, values)
        n_left = int(np.count_nonzero(left))  # each sample counts 1
        if n_left == 0 or n_left == len(samples):
            return
        sums = (
            self.stats[samples[left]].sum(axis=0),
            self.stats[samples[~left]].sum(axis=0),
        )
        if not np.isnan(values).any():
            # No missing values here during training: send them to the heavier side.
            w_left, w_right = p.criterion.weight(np.stack(sums)).tolist()
            best.missing_left = w_left > w_right
        ranked = None if pool is None else self.rank(best, pool)
        node.split = _Split(best, values, left, ranked, sums)
        node.improvement = improvement

    def rank(self, best: _Candidate, pool: list[_Candidate]) -> list[_Record]:
        """Record the chosen question, then the best other distinct questions."""
        total = self.params.total_weight

        def record(c: _Candidate) -> tuple[Any, _Record]:
            codes = tuple(int(k) for k in c.left_categories) if c.categorical else None
            threshold = np.nan if c.categorical else float(c.threshold)
            key = (c.name, codes) if c.categorical else (c.name, threshold)
            # The same arithmetic as the node improvement in apply_split.
            improvement = max(c.gain + c.penalty, 0.0) / total * total
            entry = (c.name, threshold, codes, bool(c.missing_left))
            return key, (*entry, improvement, c.refined)

        key, chosen = record(best)
        seen = {key}
        out = [chosen]
        others = [c for c in pool if c is not best and np.isfinite(c.gain)]
        others.sort(key=lambda c: (-(c.gain + c.penalty), c.order()))
        for candidate in others:
            if len(out) >= self.params.record_candidates:
                break
            key, entry = record(candidate)
            if key not in seen:
                seen.add(key)
                out.append(entry)
        return out

    def best_candidate(
        self,
        node: _Node,
        stats: NodeStats,
        parent_cost: float,
        tol: float,
        groups: dict[tuple[Any, ...], set[Any] | None],
        pool: list[_Candidate] | None = None,
    ) -> "_Search[_Candidate | None]":
        """Best valid question among the candidate groups (empty: all groups).

        ``pool``, when given, receives every scored question: the refined
        candidates replace the binned ones they come from.
        """
        p = self.params
        samples = node.samples
        best: _Candidate | None = None
        folded, extra = yield from self.base_candidates(
            samples,
            stats,
            parent_cost,
            groups,
            tol,
            0 if pool is None else p.record_candidates,
        )
        for candidate in folded:
            if pool is not None:
                pool.append(candidate)
            if _better(candidate, best, tol):
                best = candidate
        if pool is not None:
            pool.extend(extra)
        derived: list[_Candidate] = []
        screen: _Screen | None = None
        for f, family in enumerate(self.data.families):
            allowed = groups.get(("family", f))
            if groups and allowed is None:
                continue
            if screen is None:
                screen = self.screening(node)
            if screen.params is None:
                found = self.family_candidates(
                    f, family, node, stats, parent_cost, allowed
                )
            else:
                assert screen.node is not None
                assert screen.stats is not None
                full, self.params = self.params, screen.params
                try:
                    found = self.family_candidates(
                        f,
                        family,
                        screen.node,
                        screen.stats,
                        screen.cost,
                        allowed,
                        screening=True,
                    )
                finally:
                    self.params = full
            derived.extend(found)
        screened = screen is not None and screen.params is not None
        n_refine = 1 if self.is_small(samples) else p.n_refine
        chosen = _leading(
            [c.gain for c in derived], n_refine, tol, lambda i: derived[i].order()
        )
        for candidate in (derived[i] for i in chosen):
            refined = self.refine(candidate, samples, stats, parent_cost)
            refined.penalty = candidate.penalty
            if screened and candidate.family is not None:
                # The cost at this node, not at its screened samples.
                family = self.data.families[candidate.family]
                cost = self.condition_cost(family, node)
                refined.penalty = cost * len(refined.conds)
            refined.gain -= refined.penalty
            if refined.penalty > 0.0 and not refined.gain > tol:
                # Conditions that do not pay for themselves make no question.
                refined.gain = -np.inf
            if pool is not None:
                pool.append(refined)
            if _better(refined, best, tol):
                best = refined
        for candidate in self.leaf_candidates(node, stats, parent_cost, groups, tol):
            if pool is not None:
                pool.append(candidate)
            if _better(candidate, best, tol):
                best = candidate
        if pool is not None and not screened:
            # Screened questions were scored on some samples only: not recorded.
            refined_ones = set(chosen)
            # Like the refined ones, questions whose conditions do not pay for
            # themselves are not recorded: they could not be asked.
            pool.extend(
                c
                for i, c in enumerate(derived)
                if i not in refined_ones and (c.penalty == 0.0 or c.gain > tol)
            )
        if best is None or not np.isfinite(best.gain):
            return None
        return best

    def leaf_candidates(
        self,
        node: _Node,
        stats: NodeStats,
        parent_cost: float,
        groups: dict[tuple[Any, ...], set[Any] | None],
        tol: float,
    ) -> list[_Candidate]:
        """Return the sums and means of leaf weights of related rows (``_leafsum``).

        A tree over the rows of each path is fitted once per tree, at the
        first node that searches that path (the root unless ``max_features``
        leaves the path out there), and its questions are offered at every
        node from then on.
        """
        p = self.params
        if p.leaf_weights <= 0:
            return []
        from sklink.tree import _leafsum

        out: list[_Candidate] = []
        samples = node.samples
        for f, family in enumerate(self.data.families):
            if groups and groups.get(("family", f)) is None:
                continue
            if f not in self._row_trees:
                self._row_trees[f] = self._fit_row_tree(family, samples)
            tree = self._row_trees[f]
            if tree is None:
                continue
            cost = self.condition_cost(family, node) * tree.n_splits
            if (f, False) not in self._leaf_values:
                # A sample's value does not depend on the node: computed once
                # for all the samples, then read at each node.
                total = _leafsum.leaf_values(
                    family, tree, np.arange(self.data.n_samples), False
                )
                self._leaf_values[f, False] = total
                rows = family.total_rows
                with np.errstate(divide="ignore", invalid="ignore"):
                    self._leaf_values[f, True] = np.where(
                        rows > 0, total / rows, np.nan
                    )
            for mean in (False, True):
                every = self._leaf_values[f, mean]
                values = every[samples]
                gain, threshold, missing_left = exact_split(
                    values,
                    stats,
                    p.criterion,
                    parent_cost,
                    min_samples_leaf=p.min_samples_leaf,
                    min_weight_leaf=p.min_weight_leaf,
                )
                if not np.isfinite(gain):
                    continue
                threshold = short_threshold(threshold, values)
                candidate = _Candidate(
                    gain - cost,
                    family.path.depth,
                    tree.n_splits,
                    None,
                    threshold,
                    missing_left,
                    functools.partial(_leafsum.leaf_expression, family, tree, mean),
                    functools.partial(np.take, every, samples),
                    refined=True,
                    penalty=cost,
                )
                if cost > 0.0 and not candidate.gain > tol:
                    continue
                out.append(candidate)
        return out

    def _fit_row_tree(self, family: Family, samples: np.ndarray) -> Any:
        """Row tree of ``family`` on the working responses of half of ``samples``.

        The half is drawn per group of identical samples (repeated rows),
        from a stream of its own, so that integer weights and repeated rows
        give the same tree; rows weigh as much as their sample and count as
        many rows as it stands for.
        """
        from sklink.tree import _leafsum

        p = self.params
        groups = self.data.sample_groups
        ids = samples if groups is None else groups[samples]
        if p.leaf_honest and np.unique(ids).size >= 4:
            # Not the stream of ``screening``, whose priorities set the
            # screened samples: a seed drawn from it goes through SeedSequence.
            seed = _independent_stream(self.rng).integers(2**63, size=2)
            coin = np.random.default_rng(seed).random(int(ids.max()) + 1) < 0.5
            samples = samples[coin[ids]]
        rows, local = _gather(family.offsets, samples)
        if rows.size == 0:
            return None
        s0 = self.stats[samples, 0]
        s1 = self.stats[samples, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(s0 > 0, s1 / s0, 0.0)
        n_rows = np.bincount(local, minlength=len(samples)).astype(np.float64)
        weight = (s0 / np.maximum(n_rows, 1.0))[local]
        sizes = self.sizes[samples][local].astype(np.float64)
        min_rows = max(20.0, float(sizes.sum()) / 100)
        return _leafsum.fit_row_tree(
            family, rows, z[local], weight, sizes, p.leaf_weights, min_rows
        )

    def screening(self, node: _Node) -> "_Screen":
        """Return the samples a large node searches its learned conditions on.

        Every tree draws one random priority per sample, from a stream of its
        own so that the other random draws of the tree do not move, and a node
        searches its aggregates with learned conditions on its
        ``screen_samples`` (``max_search_samples``) samples of smallest
        priority, so that this search costs the same at any size of the data.
        The leaf limits shrink to the share of the samples (and of their
        weight) searched on. The best questions found are then scored on all
        the node's samples. A node small enough to search on all its samples
        gets an empty screen.
        """
        p = self.params
        cap = p.screen_samples
        samples = node.samples
        if cap <= 0 or len(samples) <= cap:
            return _Screen()
        if self._priority is None:
            # Drawn from a stream of its own: the other draws of the tree
            # (``max_features``) stay those of a tree that does not screen.
            stream = _independent_stream(self.rng)
            self._priority = stream.random(len(self.counts))
        priority = self._priority[samples]
        sub = np.sort(samples[np.argpartition(priority, cap)[:cap]])
        sub_node = self.make_node(sub, node.depth, node.parent, node.is_left)
        sub_stats = self.node_stats(sub)
        weight_share = sub_node.weight / node.weight if node.weight > 0 else 0.0
        params = replace(
            p,
            min_samples_leaf=p.min_samples_leaf * len(sub) / len(samples),
            min_weight_leaf=p.min_weight_leaf * weight_share,
        )
        return _Screen(params, sub_node, sub_stats, sub_node.cost)

    def _go_left(self, candidate: _Candidate, values: Array) -> npt.NDArray[np.bool_]:
        missing = np.isnan(values)
        if candidate.categorical:
            codes = np.where(missing, -1, values).astype(np.int64)
            left = np.isin(codes, np.asarray(candidate.left_categories, dtype=np.int64))
        else:
            left = values <= candidate.threshold
        return np.where(missing, candidate.missing_left, left)

    def group_batches(self) -> Iterator[dict[tuple[Any, ...], set[Any] | None]]:
        """Candidate groups tried at a node, ``max_features`` at a time.

        The first batch is a random draw of ``max_features`` groups; the next
        ones, drawn only when the previous batches hold no valid split, cover
        the remaining groups in random order. An empty batch means all groups.
        """
        p = self.params
        groups = self._groups
        if groups is None:
            groups = [("base", j) for j in range(len(self.data.base))]
            for f, family in enumerate(self.data.families):
                groups.append(("family", f, "rows"))
                groups.extend(("family", f, a) for a in range(len(family.aggs)))
            self._groups = groups
        k = p.max_features
        if k is None or k >= len(groups):
            yield {}
            return
        chosen = self.rng.choice(len(groups), size=k, replace=False)
        yield _group_batch(groups, chosen)
        rest = np.setdiff1d(np.arange(len(groups)), chosen)
        rest = rest[self.rng.permutation(len(rest))]
        for lo in range(0, len(rest), k):
            yield _group_batch(groups, rest[lo : lo + k])

    def base_candidates(
        self,
        samples: np.ndarray,
        stats: NodeStats,
        parent_cost: float,
        groups: dict[tuple[Any, ...], set[Any] | None],
        tol: float,
        n_extra: int,
    ) -> "_Search[tuple[list[_Candidate], list[_Candidate]]]":
        """Base-feature questions of a node.

        Returns the questions to fold with ``_better``, in column order, and
        ``n_extra`` more numeric ones (the best by gain after the winner) that
        only matter for the recorded candidates. Of the numeric columns only the
        winner is folded: base names are distinct, so folding it alone gives the
        same result as folding every column.
        """
        p = self.params
        data = self.data
        extra: list[_Candidate] = []
        if self._categorical is None:
            self._categorical = [f.categorical for f in data.base]
        categorical = self._categorical
        # The keys of a batch are in group order: base columns in their order.
        columns = (
            [g[1] for g in groups if g[0] == "base"]
            if groups
            else range(len(data.base))
        )
        numeric = [j for j in columns if not categorical[j]]
        out: list[_Candidate] = []
        if numeric:
            # Scored by the driver of the growth, possibly with other nodes.
            gain, bins, missing_left = yield NumericBlock(
                data.codes[np.ix_(samples, numeric)],
                data.missing_codes[numeric],
                stats,
                parent_cost,
                float(p.min_samples_leaf),
                p.min_weight_leaf,
            )
            orders = self._base_orders()
            # The same fold as ``_better``, on Python floats: cheaper than
            # indexing the arrays element by element.
            gains = gain.tolist()
            win = -1
            wg = -math.inf
            for i, g in enumerate(gains):
                if not math.isfinite(g):
                    continue
                if (
                    win < 0
                    or g > wg + tol
                    or (g >= wg - tol and orders[numeric[i]] < orders[numeric[win]])
                ):
                    win, wg = i, g

            def numeric_candidate(i: int) -> _Candidate:
                j = numeric[i]
                feature = data.base[j]
                b = int(bins[i])
                column = data.values[samples, j]
                if b >= len(feature.edges):
                    threshold = np.inf
                else:
                    threshold = _node_midpoint(column, float(feature.edges[b]))
                return _Candidate(
                    float(gain[i]),
                    orders[j][0],
                    orders[j][1],
                    orders[j][2],
                    threshold,
                    bool(missing_left[i]),
                    feature.expression,
                    _constant(column),
                )

            if win >= 0:
                out.append(numeric_candidate(win))
                if n_extra > 0:
                    rest = [
                        i
                        for i in range(len(numeric))
                        if i != win and np.isfinite(gain[i])
                    ]
                    rest.sort(key=lambda i: (-float(gain[i]), orders[numeric[i]]))
                    extra = [numeric_candidate(i) for i in rest[:n_extra]]
        for j in columns:
            if not categorical[j]:
                continue
            feature = data.base[j]
            column = data.values[samples, j]
            codes = data.codes[samples, j]
            result = best_categorical_split(
                codes,
                len(feature.vocabulary),
                stats,
                p.criterion,
                parent_cost,
                min_samples_leaf=p.min_samples_leaf,
                min_weight_leaf=p.min_weight_leaf,
                classification=p.classification,
                sizes=self.sizes[samples],
                sparse=(data.sparse_categories[j] if data.sparse_categories else None),
            )
            if not np.isfinite(result.gain):
                continue
            out.append(
                _Candidate(
                    result.gain,
                    _depth(feature.expression),
                    _n_conditions(feature.expression),
                    feature.expression.name,
                    float(result.left_categories[0])
                    if result.left_categories
                    else -1.0,
                    result.missing_left,
                    feature.expression,
                    _constant(column),
                    categorical=True,
                    left_categories=result.left_categories,
                )
            )
        return out, extra

    # ------------------------------------------------------- families
    def family_candidates(
        self,
        f: int,
        family: Family,
        node: _Node,
        stats: NodeStats,
        parent_cost: float,
        allowed: set[Any] | None,
        *,
        screening: bool = False,
    ) -> list[_Candidate]:
        p = self.params
        samples = node.samples
        rows, local = _gather(family.offsets, samples)
        prims = _prim_keys(family, allowed)
        if not prims or rows.size == 0:
            return []
        # Gains closer than this are tied (see _leading).
        tol = 1e-12 * max(1.0, abs(parent_cost))
        best: dict[
            tuple[str, int | None], tuple[float, tuple[_Cond, ...], float, bool]
        ] = {}
        # Best gain of every first condition and the primitives that reach it.
        first: dict[_Cond, list[tuple[float, tuple[str, int | None]]]] = {}
        specs = [_column_spec(column, c) for c, column in enumerate(family.cond)]
        cost = self.condition_cost(family, node)
        if specs:
            # Sibling subtraction needs every primitive and the binned scan.
            store = self.histograms
            keep = (
                store.enabled
                and allowed is None
                and not screening
                and not self.is_small(samples)
            )

            def sibling_hists(sibling: _Node) -> _Hists:
                other_rows, other_local = _gather(family.offsets, sibling.samples)
                return self.outer_hists(
                    family, other_rows, other_local, sibling.samples, specs, prims
                )

            scan = self.scan(
                family,
                rows,
                local,
                samples,
                parent_cost,
                specs,
                prims,
                hists=store.first(node, f, prims, sibling_hists) if keep else None,
            )
            if keep and scan.hists is not None:
                store.keep(node, f, scan.hists)
            conds = scan.conds
            for key, (gain, cuts, missing_left) in scan.scores.items():
                i = _top_index(gain, tol)
                if np.isfinite(gain[i]) and (key not in best or gain[i] > best[key][0]):
                    best[key] = (
                        float(gain[i]),
                        (conds[i],),
                        float(cuts[i]),
                        bool(missing_left[i]),
                    )
                if p.max_conditions >= 2:
                    for g, cond in zip(gain, conds, strict=True):
                        if np.isfinite(g):
                            first.setdefault(cond, []).append((float(g), key))
        if p.max_conditions >= 2 and first:
            candidates = list(first.items())
            width = 1 if self.is_small(samples) else p.beam_width
            beam = _leading([max(g for g, _ in s) for _, s in candidates], width, tol)
            for cond1, scored in (candidates[b] for b in beam):
                # The second condition is searched for the primitives that did best
                # with the first one, plus count (which also gives exists).
                top = [scored[t][1] for t in _leading([g for g, _ in scored], 2, tol)]
                keys = list(dict.fromkeys([*top, ("count", None)]))
                keys = [k for k in keys if k in prims]
                mask = _condition_mask(family.cond[cond1[0]], cond1, rows)
                sub_rows, sub_local = rows[mask], local[mask]
                if specs:
                    scan = self.scan(
                        family, sub_rows, sub_local, samples, parent_cost, specs, keys
                    )
                    conds = scan.conds
                    repeated = np.array([cond == cond1 for cond in conds], dtype=bool)
                    for key, (gain, cuts, missing_left) in scan.scores.items():
                        second = np.where(repeated, -np.inf, gain)
                        i = _top_index(second, tol)
                        if not np.isfinite(second[i]):
                            continue
                        # A pair replaces a condition alone only for a clearly
                        # larger gain, not for a rounding difference, that
                        # also pays for its second condition.
                        extra = cost * (2 - len(best[key][1])) if key in best else 0.0
                        if key not in best or gain[i] - extra > best[key][0] + tol:
                            best[key] = (
                                float(gain[i]),
                                tuple(sorted((cond1, conds[i]))),
                                float(cuts[i]),
                                bool(missing_left[i]),
                            )
        out = []
        for (prim, agg), (top_gain, top_conds, threshold, top_missing) in best.items():
            candidate = self.family_candidate(
                f,
                family,
                samples,
                prim,
                agg,
                top_conds,
                top_gain,
                threshold,
                top_missing,
            )
            candidate.penalty = cost * len(top_conds)
            candidate.gain -= candidate.penalty
            out.append(candidate)
        return out

    def condition_cost(self, family: Family, node: _Node) -> float:
        """Cost of one learned condition of ``family`` at ``node``.

        The best of ``K`` conditions gains by chance alone about ``2 log K``
        times the noise scale of the node: its impurity for the Gini index
        and the squared error, a constant for the entropy, all per unit of
        sample weight. So a question pays ``condition_penalty`` times that
        scale, the mean weight per row and ``log K`` for each of its
        conditions, a Bonferroni-style correction of the selection among many
        conditions (as in CHAID). Without it, conditions win on small nodes
        by the number of tries.
        """
        pen = self.params.condition_penalty
        if pen <= 0.0 or not family.cond:
            return 0.0
        n_conds = self._n_conditions.get(id(family))
        if n_conds is None:
            n_conds = sum(
                len(_column_spec(column, c).conds)
                for c, column in enumerate(family.cond)
            )
            self._n_conditions[id(family)] = n_conds
        if self._node_cost is None or self._node_cost[0] is not node:
            self._node_cost = (node, self._noise_scale(node))
        return pen * self._node_cost[1] * math.log(max(n_conds, 2))

    def _noise_scale(self, node: _Node) -> float:
        """Chance gain of one degree of freedom at ``node``, times the mean weight."""
        # Weight per row counted (sizes: repeated rows and integer weights alike).
        rows = float(self.sizes[node.samples].sum())
        if rows <= 0.0:
            return 0.0
        unit = node.weight / rows
        criterion = self.params.criterion
        if isinstance(criterion, Entropy):
            # The G-test: the chance gain in bits is chi2 / (2 ln 2), whatever
            # the class balance, with a degree of freedom per class beyond one.
            n_classes = int(np.count_nonzero(np.asarray(node.sums) > 0))
            return unit * max(n_classes - 1, 1) / (2.0 * math.log(2.0))
        if isinstance(criterion, RegularizedSquaredError):
            # Leaf values shrink by w / (w + l2), and so does the chance gain.
            variance = float(SquaredError().impurity(node.sums[None, :])[0])
            return unit * variance * node.weight / (node.weight + criterion.l2)
        return unit * node.impurity

    def family_candidate(
        self,
        f: int,
        family: Family,
        samples: np.ndarray,
        prim: str,
        agg: int | None,
        conds: tuple[_Cond, ...],
        gain: float,
        threshold: float,
        missing_left: bool,
        *,
        binned: bool = True,
    ) -> _Candidate:
        def expression() -> Expression:
            return self.family_expression(family, prim, agg, conds, binned=binned)

        def compute() -> Array:
            return _family_values(family, samples, prim, agg, conds, binned=binned)

        return _Candidate(
            gain,
            family.path.depth,
            len(conds),
            None,
            threshold,
            missing_left,
            expression,
            compute,
            family=f,
            prim=prim,
            agg=agg,
            conds=conds,
            binned=binned,
        )

    def family_expression(
        self,
        family: Family,
        prim: str,
        agg: int | None,
        conds: tuple[_Cond, ...],
        *,
        binned: bool,
    ) -> Aggregate:
        where = []
        for c, op, k in conds:
            column = family.cond[c]
            if column.categorical:
                value: Any = column.edges[int(k)]
                if isinstance(value, np.generic):
                    value = value.item()
            else:
                value = float(column.edges[int(k)]) if binned else float(k)
                if column.ranked is not None:
                    where.append(column.ranked_condition(op, value))
                    continue
            where.append(Condition(column.name, op, value, column.lookup))  # type: ignore[arg-type]
        column_name = family.aggs[agg].name if agg is not None else None
        return Aggregate(prim, family.path, column_name, tuple(where))

    def scan(
        self,
        family: Family,
        rows: np.ndarray,
        local: np.ndarray,
        samples: np.ndarray,
        parent_cost: float,
        columns: Sequence["_ColumnSpec"],
        prims: Sequence[_Key],
        *,
        hists: _Hists | None = None,
    ) -> _Scan:
        """Score every condition on several columns for every primitive at once.

        The condition codes of all columns share one per-sample histogram, so a
        node costs one ``bincount`` per aggregated quantity, not one per column.
        A small node is scored exactly by sorting; any other node from its outer
        histograms, which ``hists`` gives when they are known already.
        """
        conds: list[_Cond] = [cond for spec in columns for cond in spec.conds]
        if not conds:
            return _Scan(conds, {})
        if self.is_small(samples):
            scores = self._sorted_scores(
                family, rows, local, samples, parent_cost, columns, prims
            )
            return _Scan(conds, scores)
        if hists is None:
            hists = self.outer_hists(family, rows, local, samples, columns, prims)
        return _Scan(conds, self._binned_scores(family, hists, parent_cost), hists)

    def _sorted_scores(
        self,
        family: Family,
        rows: np.ndarray,
        local: np.ndarray,
        samples: np.ndarray,
        parent_cost: float,
        columns: Sequence["_ColumnSpec"],
        prims: Sequence[_Key],
    ) -> _Scores:
        """Exact scores of a small node, from the sorted values of each condition."""
        p = self.params
        scores: _Scores = {}
        for part, matrices in self._condition_matrices(
            family, rows, local, samples, columns, prims, small=True
        ):
            node = self.node_stats(part)
            code = (
                numba_criterion(p.criterion, p.n_channels, [node.stats])
                if p.numba
                else -1
            )
            for key, matrix in matrices.items():
                if code >= 0:
                    from sklink.tree import _numba_kernels as kernels

                    scores[key] = kernels.score_values(
                        np.ascontiguousarray(matrix, dtype=np.float64),
                        np.ascontiguousarray(node.stats),
                        np.ascontiguousarray(node.counts),
                        parent_cost,
                        float(p.min_samples_leaf),
                        p.min_weight_leaf,
                        code,
                        numba_l2(p.criterion),
                    )
                    continue
                scores[key] = score_values(
                    matrix,
                    node,
                    p.criterion,
                    parent_cost,
                    min_samples_leaf=p.min_samples_leaf,
                    min_weight_leaf=p.min_weight_leaf,
                )
        return scores

    def outer_hists(
        self,
        family: Family,
        rows: np.ndarray,
        local: np.ndarray,
        samples: np.ndarray,
        columns: Sequence["_ColumnSpec"],
        prims: Sequence[_Key],
    ) -> _Hists:
        """Histograms of each primitive's outer bins, one row per condition."""
        q = sum(len(spec.conds) for spec in columns)
        unit = self._unit_weights(samples)
        hists: _Hists = {}
        for part, matrices in self._condition_matrices(
            family, rows, local, samples, columns, prims, small=False
        ):
            node = self.node_stats(part)
            hist_weights = _HistWeights(node, q, unit)
            for key, matrix in matrices.items():
                edges = _outer_edges(family, *key)
                n_out = len(edges) + 2
                if self.params.numba:
                    h, cnt = _numba_outer_histograms(
                        self, family, key, edges, matrix, node, part
                    )
                    if key in hists:
                        total_h, total_cnt = hists[key]
                        total_h += h
                        total_cnt += cnt
                    else:
                        hists[key] = (h, cnt)
                    continue
                if key[0] == "count":
                    lut = np.searchsorted(
                        edges, np.arange(int(matrix.max(initial=0)) + 1), side="left"
                    )
                    codes = lut[matrix.astype(np.int64)]
                elif key[0] == "proportion":
                    codes = self._proportion_codes(
                        family, edges, matrix, family.total_rows[part]
                    )
                else:
                    codes = np.searchsorted(edges, matrix, side="left")
                    codes[np.isnan(matrix)] = n_out - 1
                h, cnt = hist_weights.histograms(codes, n_out)
                if key in hists:
                    total_h, total_cnt = hists[key]
                    total_h += h
                    total_cnt += cnt
                else:
                    hists[key] = (h, cnt)
            del matrices  # free this chunk before the next one
        return hists

    def _binned_scores(
        self, family: Family, hists: _Hists, parent_cost: float
    ) -> _Scores:
        """Best outer cut of every condition, from its outer histograms."""
        p = self.params
        scores: _Scores = {}
        for key, (h, cnt) in hists.items():
            edges = _outer_edges(family, *key)
            missing_codes = np.full(len(h), len(edges) + 1, dtype=np.int64)
            code = numba_criterion(p.criterion, p.n_channels, [h]) if p.numba else -1
            if code >= 0:
                from sklink.tree import _numba_kernels as kernels

                gain, bins, missing_left = kernels.score_histograms(
                    np.ascontiguousarray(h),
                    np.ascontiguousarray(cnt),
                    missing_codes,
                    parent_cost,
                    float(p.min_samples_leaf),
                    p.min_weight_leaf,
                    code,
                    numba_l2(p.criterion),
                )
                padded = np.append(edges, np.inf)
                threshold = padded[np.minimum(bins, len(edges))]
                scores[key] = (gain, threshold, missing_left)
                continue
            gain, bins, missing_left, _, _ = score_numeric(
                h,
                cnt,
                missing_codes,
                p.criterion,
                parent_cost,
                min_samples_leaf=p.min_samples_leaf,
                min_weight_leaf=p.min_weight_leaf,
            )
            padded = np.append(edges, np.inf)
            threshold = padded[np.minimum(bins, len(edges))]
            scores[key] = (gain, threshold, missing_left)
        return scores

    def _condition_matrices(
        self,
        family: Family,
        rows: np.ndarray,
        local: np.ndarray,
        samples: np.ndarray,
        columns: Sequence["_ColumnSpec"],
        prims: Sequence[_Key],
        *,
        small: bool,
    ) -> Iterator[tuple[np.ndarray, dict[_Key, Array]]]:
        """Per-sample value of every primitive under every condition, by chunk.

        Yields the samples of each chunk and, per primitive, a matrix with one
        row per sample and one column per condition. A small node comes in one
        chunk, with its proportions divided out; otherwise proportions stay
        counts, binned later through a table.
        """
        q = sum(len(spec.conds) for spec in columns)
        m = len(samples)
        widths = np.asarray([spec.n_codes + 1 for spec in columns], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(widths)[:-1]))
        total_width = int(widths.sum())
        n_columns = len(columns)
        step = m if small else max(1, _CHUNK_ELEMENTS // max(total_width, q * 2))
        # Column ``i`` of the condition matrix of every chunk: which histogram
        # columns it reads and how.
        layout = _matrix_layout(columns, offsets)

        modes = _layout_modes(layout) if self.params.numba else None

        def matrix_of(hist: Array) -> Array:
            if modes is None:
                return _fill_condition_matrix(hist, layout, q)
            from sklink.tree import _numba_kernels as kernels

            return kernels.fill_condition_matrix(
                np.ascontiguousarray(hist, dtype=np.float64), *modes, q
            )

        for lo in range(0, m, step):
            hi = min(m, lo + step)
            r0, r1 = np.searchsorted(local, [lo, hi])
            chunk_rows = rows[r0:r1]
            base = local[r0:r1] - lo
            index: np.ndarray | None = None
            if n_columns == 1:
                index = columns[0].take(rows, r0, r1).astype(np.int64)
                index += base * total_width
            elif (r1 - r0) * n_columns <= _CHUNK_ELEMENTS:
                index = np.empty((r1 - r0, n_columns), dtype=np.int64)
                for c, spec in enumerate(columns):
                    index[:, c] = spec.take(rows, r0, r1)
                index += offsets[None, :]
                index += (base * total_width)[:, None]
                index = index.ravel()
            histogram = functools.partial(
                _chunk_histogram,
                columns=columns,
                rows=rows,
                bounds=(r0, r1),
                base=base,
                offsets=offsets,
                shape=(hi - lo, total_width),
                index=index,
            )
            count = matrix_of(histogram(None))
            part = samples[lo:hi]
            matrices: dict[_Key, Array] = {}
            sums_of: dict[int, Array] = {}
            for key in prims:
                prim, agg = key
                if prim == "count":
                    matrices[key] = count
                elif prim == "proportion":
                    if small:
                        total = family.total_rows[part][:, None]
                        with np.errstate(invalid="ignore", divide="ignore"):
                            matrices[key] = np.where(
                                total > 0,
                                count / np.where(total > 0, total, 1.0),
                                np.nan,
                            )
                    else:
                        matrices[key] = count
                else:
                    assert agg is not None
                    column_agg = family.aggs[agg]
                    if agg not in sums_of:
                        sums_of[agg] = matrix_of(histogram(column_agg.take(chunk_rows)))
                    sums = sums_of[agg]
                    if prim == "sum":
                        matrices[key] = sums
                    else:
                        present = matrix_of(
                            histogram(
                                column_agg.take_present(chunk_rows).astype(np.float64)
                            )
                        )
                        zero = present == 0
                        present[zero] = 1.0
                        with np.errstate(invalid="ignore", divide="ignore"):
                            mean = np.divide(sums, present)
                        mean[zero] = np.nan
                        matrices[key] = mean
            yield part, matrices
            # Free this chunk before building the next one.
            del count, matrices, sums_of, histogram, index, base

    def _short_condition(self, column: CondColumn, threshold: float) -> float:
        """``short_threshold`` of the column's values, from its distinct values."""
        distinct = self._distinct.get(id(column))
        if distinct is None:
            distinct = column.distinct()
            self._distinct[id(column)] = distinct
        return short_threshold_sorted(threshold, distinct)

    def _unit_weights(self, samples: np.ndarray) -> bool:
        """Whether every sample of the node has criterion weight exactly 1."""
        if self.labels is None:
            return False
        w = self.stats[samples, self.labels[samples]]
        return bool(np.all(w == 1.0))

    def _proportion_codes(
        self, family: Family, edges: np.ndarray, count: Array, total: Array
    ) -> np.ndarray:
        """Outer codes of ``count / total`` through a table of every (total, count)."""
        table = self._proportion_tables.get(id(family))
        if table is None:
            totals = family.total_rows.astype(np.int64)
            t_max = int(totals.max(initial=0))
            if (t_max + 1) * (t_max + 2) // 2 > _PROPORTION_TABLE_ENTRIES:
                table = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
            else:
                start = np.concatenate(([0], np.cumsum(np.arange(1, t_max + 2))))
                t_of = np.repeat(np.arange(t_max + 1), np.arange(1, t_max + 2))
                c_of = np.arange(len(t_of)) - start[t_of]
                with np.errstate(invalid="ignore", divide="ignore"):
                    value = np.where(
                        t_of > 0, c_of / np.where(t_of > 0, t_of, 1.0), np.nan
                    )
                codes = np.searchsorted(edges, value, side="left")
                codes[np.isnan(value)] = len(edges) + 1
                table = (start[:-1].astype(np.int64), codes.astype(np.int64))
            self._proportion_tables[id(family)] = table
        start, codes = table
        if start.size == 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                value = np.where(
                    total[:, None] > 0,
                    count / np.where(total > 0, total, 1.0)[:, None],
                    np.nan,
                )
            out = np.searchsorted(edges, value, side="left")
            out[np.isnan(value)] = len(edges) + 1
            return out
        index = count.astype(np.int64)
        index += start[total.astype(np.int64)][:, None]
        return codes[index]

    def refine(
        self,
        candidate: _Candidate,
        samples: np.ndarray,
        stats: NodeStats,
        parent_cost: float,
    ) -> _Candidate:
        """Move numeric conditions to their best cut, then the exact outer threshold."""
        assert candidate.family is not None
        p = self.params
        f = candidate.family
        family = self.data.families[f]
        rows, local = _gather(family.offsets, samples)
        conds: list[_Cond] = []
        for c, op, k in candidate.conds:
            column = family.cond[c]
            if column.categorical:
                conds.append((c, op, k))
            else:
                conds.append((c, op, float(column.edges[int(k)])))
        key = (candidate.prim, candidate.agg)
        for i, (c, op, value) in enumerate(conds):
            column = family.cond[c]
            if column.categorical:
                continue
            others = [cond for j, cond in enumerate(conds) if j != i]
            mask = np.ones(rows.size, dtype=bool)
            for other in others:
                mask &= _value_mask(family.cond[other[0]], other, rows)
            sub_rows, sub_local = rows[mask], local[mask]
            k = int(np.searchsorted(column.edges, value))
            lo = column.edges[k - 1] if k > 0 else -np.inf
            hi = column.edges[k + 1] if k + 1 < len(column.edges) else np.inf
            raw = column.raw(sub_rows)
            near = (raw > lo) & (raw < hi)
            # Rows weigh as much as their sample, as repeated rows would; the
            # current cut is only added to the distinct values.
            fine = make_edges(
                np.append(raw[near], value),
                p.refine_bins,
                np.append(self.sizes[samples[sub_local[near]]], 0.0),
            )
            fine = np.unique(np.append(fine, value))
            fine = fine[(fine > lo) & (fine < hi)]
            if fine.size <= 1:
                continue
            codes = np.where(
                np.isnan(raw), len(fine) + 1, np.searchsorted(fine, raw, side="left")
            )
            scan = self.scan(
                family,
                sub_rows,
                sub_local,
                samples,
                parent_cost,
                [
                    _ColumnSpec(
                        codes,
                        len(fine) + 1,
                        [op],
                        [(c, op, float(k)) for k in range(len(fine))],
                        positional=True,
                    )
                ],
                [key],
            )
            fine_gain = scan.scores[key][0]
            # The smallest of the tied cuts, whatever the rounding.
            j = _top_index(fine_gain, 1e-12 * max(1.0, abs(parent_cost)))
            if np.isfinite(fine_gain[j]):
                conds[i] = (c, op, self._short_condition(column, float(fine[j])))
        exact_conds = tuple(sorted((c, op, k) for c, op, k in conds))
        refined = self.family_candidate(
            f,
            family,
            samples,
            candidate.prim,
            candidate.agg,
            exact_conds,
            -np.inf,
            np.inf,
            False,
            binned=False,
        )
        values = refined.compute()
        gain, threshold, missing_left = exact_split(
            values,
            stats,
            p.criterion,
            parent_cost,
            min_samples_leaf=p.min_samples_leaf,
            min_weight_leaf=p.min_weight_leaf,
        )
        if candidate.prim == "count" and threshold < 1.0 and not np.isnan(values).any():
            refined = self.family_candidate(
                f,
                family,
                samples,
                "exists",
                None,
                exact_conds,
                -np.inf,
                np.inf,
                False,
                binned=False,
            )
            values = refined.compute()
        else:
            threshold = short_threshold(threshold, values)
        refined.gain = gain
        refined.threshold = 0.5 if refined.prim == "exists" else threshold
        refined.missing_left = missing_left
        refined.compute = _constant(values)
        refined.refined = True
        return refined

    # ------------------------------------------------------------- growth
    def apply_split(self, node: _Node) -> tuple[_Node, _Node]:
        assert node.split is not None
        split = node.split
        candidate = split.candidate
        index = self.register(candidate.expression)
        i = node.id
        self.feature[i] = index
        self.threshold[i] = candidate.threshold
        self.categorical[i] = candidate.categorical
        if candidate.categorical:
            self.categories_left[i] = np.asarray(
                candidate.left_categories, dtype=np.int64
            )
        self.missing_left[i] = bool(candidate.missing_left)
        self.improvement[i] = node.improvement * self.params.total_weight
        if split.ranked is not None:
            self.recorded[i] = split.ranked
        assert split.sums is not None
        left, right = self.make_children(node, split.left, split.sums)
        self.histograms.split(node, left, right)
        node.split = None
        return left, right

    def open(self, node: _Node) -> "_Search[None]":
        """Add ``node`` and search its split, unless the growth was stopped.

        After a stop the node is added as a leaf, without reporting it.
        """
        if self.observer is not None and not self.stopped:
            self.observer.begin()
            node.reported = True
        self.add_node(node)
        yield from self.find_split(node)

    def end(self, node: _Node) -> None:
        """Report a node whose fate is decided: split, or a leaf for good.

        Only nodes that began are reported; a true return stops the growth.
        """
        self.histograms.done(node)
        if self.observer is None or not node.reported:
            return
        node.reported = False
        if self.observer.end(node.id):
            self.stopped = True

    def grow(self, samples: np.ndarray) -> "_Search[None]":
        root = self.make_node(samples, 0, -1, True)
        if self.params.max_leaf_nodes is None:
            stack = [root]
            while stack:
                node = stack.pop()
                yield from self.open(node)
                if node.split is not None:
                    left, right = self.apply_split(node)
                    self.histograms.hold_pair(left, right)
                    stack.append(right)
                    stack.append(left)
                self.end(node)
            return
        yield from self.open(root)
        heap: list[tuple[float, int, _Node]] = []

        def push(node: _Node) -> None:
            self.histograms.hold(node)
            heapq.heappush(heap, (-node.improvement, node.id, node))

        if root.split is not None:
            push(root)
        else:
            self.end(root)
        leaves = 1
        while heap and leaves < self.params.max_leaf_nodes and not self.stopped:
            _, _, node = heapq.heappop(heap)
            left, right = self.apply_split(node)
            self.end(node)
            leaves += 1
            for child in (left, right):
                yield from self.open(child)
                if child.split is not None:
                    push(child)
                else:
                    self.end(child)
        # Nodes still waiting to be split stay leaves.
        for _, _, node in sorted(heap, key=lambda item: item[1]):
            node.split = None
            self.end(node)

    def tree(self) -> RelationalTree:
        return RelationalTree(
            children_left=np.asarray(self.left, dtype=np.int64),
            children_right=np.asarray(self.right, dtype=np.int64),
            expression=np.asarray(self.feature, dtype=np.int64),
            threshold=np.asarray(self.threshold, dtype=np.float64),
            is_categorical=np.asarray(self.categorical, dtype=bool),
            categories_left=self.categories_left,
            missing_go_to_left=np.asarray(self.missing_left, dtype=bool),
            impurity=np.asarray(self.impurity, dtype=np.float64),
            n_node_samples=np.asarray(self.n_samples, dtype=np.int64),
            weighted_n_node_samples=np.asarray(self.weighted, dtype=np.float64),
            value=self.params.criterion.leaf_values(
                np.asarray(self.value, dtype=np.float64).reshape(len(self.value), -1)
            )[:, None, :],
            improvement=np.asarray(self.improvement, dtype=np.float64),
            candidates=self.candidates() if self.params.record_candidates else None,
        )

    def candidates(self) -> SplitCandidates:
        """Pack the recorded candidates of the split nodes, in node order."""
        vocabulary = {
            f.expression.name: f.vocabulary for f in self.data.base if f.categorical
        }
        names: dict[str, int] = {}
        counts = np.zeros(len(self.left) + 1, dtype=np.int64)
        records: list[_Record] = []
        for node in sorted(self.recorded):
            counts[node + 1] = len(self.recorded[node])
            records.extend(self.recorded[node])
        index = [names.setdefault(name, len(names)) for name, *_ in records]
        codes = [r[2] or () for r in records]
        lengths = np.asarray([len(c) for c in codes], dtype=np.int64)
        return SplitCandidates(
            offsets=np.cumsum(counts),
            expression=np.asarray(index, dtype=np.int64),
            is_categorical=np.asarray([r[2] is not None for r in records], dtype=bool),
            threshold=np.asarray([r[1] for r in records], dtype=np.float64),
            category_offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
            category_codes=np.asarray([k for c in codes for k in c], dtype=np.int64),
            missing_go_to_left=np.asarray([r[3] for r in records], dtype=bool),
            improvement=np.asarray([r[4] for r in records], dtype=np.float64),
            refined=np.asarray([r[5] for r in records], dtype=bool),
            names=tuple(names),
            vocabularies=tuple(vocabulary.get(name) for name in names),
        )


def grow_tree(
    data: TrainingData,
    stats: Array,
    labels: npt.NDArray[np.int64] | None,
    params: GrowParams,
    rng: np.random.Generator | np.random.RandomState,
    samples: np.ndarray | None = None,
    *,
    sizes: Array | None = None,
    observer: NodeObserver | None = None,
) -> tuple[RelationalTree, list[Expression]]:
    """Grow a tree on ``samples`` (default: every sample with positive weight).

    ``stats`` holds the criterion channels of each training sample, already
    multiplied by its weight. Samples may repeat (bootstrap) only through their
    weights, never through ``samples``. ``sizes`` is how many rows each sample
    stands for, without class weights: its bootstrap count, or its sample
    weight divided by ``TrainingData.weight_unit``, so
    that the scale of the weights changes nothing. It defaults to the
    criterion weight. It weighs the samples where the search depends on their
    distribution, so that integer weights grow the tree of repeated rows.
    ``observer``, when given, follows the growth node by node and can stop it
    (see :class:`NodeObserver`).
    """
    builder, samples = _builder(
        data, stats, labels, params, rng, samples, sizes, _HELD_HISTOGRAM_BYTES
    )
    builder.observer = observer
    _drive([builder.grow(samples)], params.criterion, numba=params.numba)
    # Leaves keep the placeholder feature index -2, as in scikit-learn.
    return builder.tree(), builder.expression_list


def grow_trees(
    data: TrainingData | Sequence[TrainingData],
    trees: Sequence[
        tuple[Array, npt.NDArray[np.int64] | None, GrowParams, int, Array | None]
    ],
) -> list[tuple[RelationalTree, list[Expression]]]:
    """Grow several trees at once, on the same data or on one data each.

    Each tree is ``(stats, labels, params, seed, sizes)`` as for
    :func:`grow_tree`, with ``np.random.RandomState(seed)``. ``data`` is
    shared by the trees or, as a sequence, holds the data of each tree, such
    as categories ranked on its samples (see
    :func:`~sklink.tree._data.rank_categories`). The trees grow
    side by side: at every step each one searches its next node, and the
    numeric base columns of all these nodes are scored in one batch (see
    :func:`~sklink.tree._splitter.best_numeric_blocks`). Each tree takes the
    same steps, and draws the same random numbers, as on its own, so it is
    the tree :func:`grow_tree` grows. The trees share the budget of the
    histograms held for sibling subtraction.
    """
    if not trees:
        return []
    criterion = trees[0][2].criterion
    budget = _HELD_HISTOGRAM_BYTES // len(trees)
    per_tree = [data] * len(trees) if isinstance(data, TrainingData) else data
    builders = []
    growths = []
    for tree_data, (stats, labels, params, seed, sizes) in zip(
        per_tree, trees, strict=True
    ):
        if params.criterion is not criterion:
            raise ValueError("Trees grown together share their criterion.")
        builder, samples = _builder(
            tree_data,
            stats,
            labels,
            params,
            np.random.RandomState(seed),
            None,
            sizes,
            budget,
        )
        builders.append(builder)
        growths.append(builder.grow(samples))
    _drive(growths, criterion, numba=trees[0][2].numba)
    return [(b.tree(), b.expression_list) for b in builders]


def _builder(
    data: TrainingData,
    stats: Array,
    labels: npt.NDArray[np.int64] | None,
    params: GrowParams,
    rng: np.random.Generator | np.random.RandomState,
    samples: np.ndarray | None,
    sizes: Array | None,
    budget: int,
) -> tuple["_Builder", npt.NDArray[np.int64]]:
    """Make the builder of one tree; return it with the samples of its root."""
    weight = params.criterion.weight(stats)
    counts = (weight > 0).astype(np.float64)
    if samples is None:
        samples = np.flatnonzero(weight > 0)
    else:
        samples = np.sort(np.asarray(samples, dtype=np.int64))
        samples = samples[weight[samples] > 0]
    # Sibling subtraction is exact with integer statistics whose sums fit the
    # mantissa, and needs every family searched in full at every node.
    stats_w = stats[samples]
    subtract = (
        params.max_features is None
        and labels is not None
        and bool(np.all(stats_w == np.floor(stats_w)))
        and float(stats_w.sum()) < 2.0**52
    )
    builder = _Builder(
        data,
        stats,
        counts,
        labels,
        params,
        rng,
        data.entity,
        weight if sizes is None else np.asarray(sizes, dtype=np.float64),
        _HistogramStore(subtract, budget),
    )
    return builder, samples


def _drive(
    growths: list["_Search[None]"], criterion: Criterion, *, numba: bool
) -> None:
    """Run growths to their end, scoring the nodes they wait on in batches."""
    waiting: list[tuple[_Search[None], NumericBlock]] = []
    for growth in growths:
        with contextlib.suppress(StopIteration):  # a growth that needs nothing
            waiting.append((growth, next(growth)))
    while waiting:
        results = best_numeric_blocks(
            [block for _, block in waiting], criterion, numba=numba
        )
        still: list[tuple[_Search[None], NumericBlock]] = []
        for (growth, _), result in zip(waiting, results, strict=True):
            with contextlib.suppress(StopIteration):  # this growth is done
                still.append((growth, growth.send(result)))
        waiting = still


def _histograms_nbytes(hists: dict[int, _Hists]) -> int:
    return sum(
        counts.nbytes + sums.nbytes
        for family in hists.values()
        for counts, sums in family.values()
    )


# Outer histograms with at least this many channels (and indicator entries)
# use one sparse product instead of a bincount per channel, which is faster
# from three or four channels on, such as the many targets of a clustering tree.
_SPARSE_CHANNELS = 3
_SPARSE_ENTRIES = 4096


@dataclass
class _HistWeights:
    """Per-chunk weights of the outer histograms, shared by every primitive."""

    node: NodeStats
    q: int
    unit: bool
    _weights: list[np.ndarray] | None = None

    def histograms(self, codes: np.ndarray, n_bins: int) -> tuple[Array, Array]:
        """Statistics ``(q, n_bins, C)`` and counts ``(q, n_bins)`` of ``codes``.

        ``codes`` has shape ``(m, q)`` with missing values already in the last
        bin; it is overwritten. Same sums, in the same order, as
        :func:`numeric_histograms`.
        """
        node, q = self.node, self.q
        codes += (np.arange(q, dtype=np.int64) * n_bins)[None, :]
        size = q * n_bins
        if node.labels is not None:
            k = node.n_channels
            codes *= k
            codes += node.labels[:, None]
            flat = codes.ravel()
            by_label = np.bincount(flat, minlength=size * k).reshape(q, n_bins, k)
            if self.unit:
                hist = by_label.astype(np.float64)
            else:
                if self._weights is None:
                    w = node.stats[np.arange(len(node.labels)), node.labels]
                    self._weights = [np.repeat(w, q)]
                hist = np.bincount(
                    flat, weights=self._weights[0], minlength=size * k
                ).reshape(q, n_bins, k)
            counts = by_label.sum(axis=2).astype(np.float64)
            return hist, counts
        flat = codes.ravel()
        counts = np.bincount(flat, minlength=size).astype(np.float64)
        m = codes.shape[0]
        if node.n_channels >= _SPARSE_CHANNELS and m * q >= _SPARSE_ENTRIES:
            # One sparse product instead of a bincount per channel: column i
            # of the indicator holds the q bins of sample i, so every bin adds
            # its samples in increasing order, as bincount does, and the sums
            # are identical.
            indicator = scipy.sparse.csc_array(
                (np.ones(m * q), flat, np.arange(0, m * q + 1, q)),
                shape=(size, m),
            )
            stats = np.ascontiguousarray(node.stats, dtype=np.float64)
            hist = np.asarray(indicator @ stats).reshape(q, n_bins, node.n_channels)
            return hist, counts.reshape(q, n_bins)
        if self._weights is None:
            self._weights = [
                np.repeat(node.stats[:, c], q) for c in range(node.n_channels)
            ]
        hist = np.empty((q, n_bins, node.n_channels))
        for c in range(node.n_channels):
            hist[:, :, c] = np.bincount(
                flat, weights=self._weights[c], minlength=size
            ).reshape(q, n_bins)
        return hist, counts.reshape(q, n_bins)


def _numba_outer_histograms(
    builder: "_Builder",
    family: Family,
    key: _Key,
    edges: np.ndarray,
    matrix: Array,
    node: NodeStats,
    part: np.ndarray,
) -> tuple[Array, Array]:
    """``outer_hists`` of one primitive with the Numba kernel (same sums).

    Sums, means and counts are binned inside the kernel, counts through the
    same table as in the NumPy path; proportions go through their table
    first.
    """
    from sklink.tree import _numba_kernels as kernels

    n_out = len(edges) + 2
    codes = np.empty((0, 0), dtype=np.int64)
    table = np.empty(0, dtype=np.int64)
    if key[0] == "count" and edges.size and edges[-1] < _COUNT_TABLE_SIZE:
        # The bin of every count up to the last edge; larger ones are past
        # every edge.
        table = np.searchsorted(
            edges, np.arange(int(edges[-1]) + 2), side="left"
        ).astype(np.int64)
    elif key[0] == "proportion":
        total = family.total_rows[part]
        codes = builder._proportion_codes(family, edges, matrix, total)
    if node.labels is not None:
        labels = node.class_labels()
        stats = node.label_weights()[:, None]
    else:
        labels = np.empty(0, dtype=np.int64)
        stats = node.stats
    # The values are read only when they are not binned already.
    values = matrix if codes.shape[0] == 0 else np.empty((0, 0))
    # Most samples hold no row under a condition: a count or sum of 0, a mean
    # of NaN. With whole statistics whose sums are exact, their bin gets the
    # totals minus the other bins, the same sums without visiting them.
    skip = 0
    if (
        labels.shape[0]
        and float(np.abs(stats).sum()) < 2.0**52
        and np.all(stats == np.floor(stats))
    ):
        skip = 2 if key[0] == "mean" else 1
    return kernels.outer_histograms(
        np.ascontiguousarray(values, dtype=np.float64),
        np.ascontiguousarray(edges, dtype=np.float64),
        np.ascontiguousarray(codes, dtype=np.int64),
        np.ascontiguousarray(labels, dtype=np.int64),
        np.ascontiguousarray(stats, dtype=np.float64),
        n_out,
        node.n_channels,
        table,
        skip,
    )


# Counts binned through a table up to this many; beyond, by comparisons.
_COUNT_TABLE_SIZE = 1 << 16


def _chunk_histogram(
    weights: np.ndarray | None,
    *,
    columns: Sequence[_ColumnSpec],
    rows: np.ndarray,
    bounds: tuple[int, int],
    base: np.ndarray,
    offsets: np.ndarray,
    shape: tuple[int, int],
    index: np.ndarray | None,
) -> Array:
    """Per-sample histogram of the condition codes of a chunk of rows.

    ``shape`` is (samples of the chunk, total width of the columns); ``base``
    is the sample of each row within the chunk, and ``weights`` (one per row)
    weigh the counts. ``index`` holds the bin of every (row, column) pair when
    it is small enough to build at once; otherwise the columns are counted
    one at a time, so that memory does not grow with rows times columns. Each
    bin gets the same rows in the same order either way: the same sums.
    """
    n_columns = len(columns)
    if index is not None:
        w = None
        if weights is not None:
            w = weights if n_columns == 1 else np.repeat(weights, n_columns)
        flat = np.bincount(index, weights=w, minlength=shape[0] * shape[1])
        return flat.reshape(shape).astype(np.float64, copy=False)
    r0, r1 = bounds
    out = np.empty(shape)
    for c, spec in enumerate(columns):
        width = spec.n_codes + 1
        column_index = spec.take(rows, r0, r1).astype(np.int64)
        column_index += base * width
        block = np.bincount(column_index, weights=weights, minlength=shape[0] * width)
        start = int(offsets[c])
        out[:, start : start + width] = block.reshape(shape[0], width)
    return out


def _matrix_layout(
    columns: Sequence["_ColumnSpec"], offsets: np.ndarray
) -> list[tuple[int, int, bool, list[str]]]:
    layout = []
    for spec, o in zip(columns, offsets, strict=True):
        layout.append((int(o), spec.n_codes, spec.ops == ["=="], spec.ops))
    return layout


_MODES = {("==",): 0, ("<=",): 1, (">",): 2, ("<=", ">"): 3}


def _layout_modes(
    layout: list[tuple[int, int, bool, list[str]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the layout as arrays for the Numba kernel, ``None`` for other ops."""
    modes = [_MODES.get(tuple(ops)) for _, _, _, ops in layout]
    if any(mode is None for mode in modes):
        return None
    return (
        np.asarray([o for o, _, _, _ in layout], dtype=np.int64),
        np.asarray([n for _, n, _, _ in layout], dtype=np.int64),
        np.asarray(modes, dtype=np.int64),
    )


def _fill_condition_matrix(
    hist: Array, layout: list[tuple[int, int, bool, list[str]]], q: int
) -> Array:
    """Per-sample totals of rows matching every condition, one column each.

    ``==`` columns are the counts of their codes; ``<=`` the cumulative sums of
    the present codes and ``>`` the present total minus them.
    """
    out = np.empty((hist.shape[0], q))
    at = 0
    for o, n_codes, equal, ops in layout:
        if equal:
            out[:, at : at + n_codes] = hist[:, o : o + n_codes]
            at += n_codes
            continue
        n = n_codes - 1
        le = out[:, at : at + n] if ops[0] == "<=" else np.empty((hist.shape[0], n))
        np.cumsum(hist[:, o : o + n], axis=1, out=le)
        if ops == ["<="]:
            at += n
            continue
        total = le[:, -1] + hist[:, o + n] if n else hist[:, o + n]
        if ops[0] == "<=":
            at += n
        np.subtract(total[:, None], le, out=out[:, at : at + n])
        at += n
    return out


# ---------------------------------------------------------------- helpers
def _group_batch(
    groups: Sequence[tuple[Any, ...]], chosen: np.ndarray
) -> dict[tuple[Any, ...], set[Any] | None]:
    """Group the chosen base features and family parts by family."""
    out: dict[tuple[Any, ...], set[Any] | None] = {}
    for i in np.sort(chosen):
        g = groups[int(i)]
        if g[0] == "base":
            out[g] = None
        else:
            out.setdefault(("family", g[1]), set()).add(g[2])  # type: ignore[union-attr]
    return out


def _constant(values: Array) -> Callable[[], Array]:
    def compute() -> Array:
        return values

    return compute


def _depth(expression: Expression) -> int:
    if isinstance(expression, SampleFeature):
        return 0
    return expression.path.depth


def _n_conditions(expression: Expression) -> int:
    return len(expression.where) if isinstance(expression, Aggregate) else 0


def _node_midpoint(column: Array, edge: float) -> float:
    """Midpoint between the node values on both sides of ``edge`` (as CART)."""
    present = column[~np.isnan(column)]
    lower = present[present <= edge]
    upper = present[present > edge]
    if lower.size == 0 or upper.size == 0:
        return edge
    lo, hi = float(lower.max()), float(upper.min())
    threshold = lo + (hi - lo) / 2.0
    return lo if threshold >= hi else threshold


def _gather(
    offsets: np.ndarray, samples: np.ndarray
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Family rows of ``samples`` and the position of their sample in ``samples``."""
    starts = offsets[samples]
    counts = offsets[samples + 1] - starts
    total = int(counts.sum())
    local = np.repeat(np.arange(len(samples), dtype=np.int64), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(starts, counts) + (np.arange(total, dtype=np.int64) - first)
    return rows, local


def _prim_keys(
    family: Family, allowed: set[Any] | None
) -> list[tuple[str, int | None]]:
    keys: list[tuple[str, int | None]] = []
    if allowed is None or "rows" in allowed:
        keys += [("count", None), ("proportion", None)]
    for a in range(len(family.aggs)):
        if allowed is None or a in allowed:
            keys += [("sum", a), ("mean", a)]
    return keys


def _outer_edges(family: Family, prim: str, agg: int | None) -> np.ndarray:
    if prim == "count":
        return family.count_edges
    if prim == "proportion":
        return family.proportion_edges
    assert agg is not None
    return family.aggs[agg].sum_edges if prim == "sum" else family.aggs[agg].mean_edges


def _condition_mask(
    column: CondColumn, cond: _Cond, rows: np.ndarray
) -> npt.NDArray[np.bool_]:
    """Rows matching a condition given by bin index."""
    _, op, k = cond
    codes = column.codes[rows].astype(np.int64)
    if op == "==":
        return codes == int(k)  # type: ignore[no-any-return]
    if op == "<=":
        return codes <= int(k)  # type: ignore[no-any-return]
    return (codes > int(k)) & (codes < column.n_codes)  # type: ignore[no-any-return]


def _value_mask(
    column: CondColumn, cond: _Cond, rows: np.ndarray
) -> npt.NDArray[np.bool_]:
    """Rows matching a condition given by value (categoricals by code)."""
    _, op, value = cond
    if column.categorical:
        return column.codes[rows].astype(np.int64) == int(value)  # type: ignore[no-any-return]
    raw = column.raw(rows)
    with np.errstate(invalid="ignore"):
        return raw <= value if op == "<=" else raw > value


def _family_values(
    family: Family,
    samples: np.ndarray,
    prim: str,
    agg: int | None,
    conds: tuple[_Cond, ...],
    *,
    binned: bool,
) -> Array:
    """Exact value of a conditioned aggregate for every sample of ``samples``."""
    rows, local = _gather(family.offsets, samples)
    mask = np.ones(rows.size, dtype=bool)
    for cond in conds:
        column = family.cond[cond[0]]
        mask &= (
            _condition_mask(column, cond, rows)
            if binned
            else _value_mask(column, cond, rows)
        )
    m = len(samples)
    hit = local[mask]
    count = np.bincount(hit, minlength=m).astype(np.float64)
    if prim == "count":
        return count
    if prim == "exists":
        return (count > 0).astype(np.float64)
    if prim == "proportion":
        total = family.total_rows[samples]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, count / np.where(total > 0, total, 1.0), np.nan)
    assert agg is not None
    column_agg = family.aggs[agg]
    sums = np.bincount(hit, weights=column_agg.take(rows)[mask], minlength=m)
    if prim == "sum":
        return sums
    present = np.bincount(
        hit, weights=column_agg.take_present(rows)[mask].astype(np.float64), minlength=m
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(present > 0, sums / np.where(present > 0, present, 1.0), np.nan)
