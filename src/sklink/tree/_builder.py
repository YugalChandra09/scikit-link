"""Growth of a relational decision tree on prepared training data.

Every node scores three kinds of questions with the same criterion:

* base features (columns of ``X``, attributes and unconditioned aggregates),
  from histograms on bin codes computed once in ``fit``;
* conditioned aggregates of every one-to-many path: for every candidate
  condition on a column of the last table, ``count``, ``proportion``, ``sum``
  and ``mean`` of the matching rows of each sample are obtained at once from a
  per-sample histogram of condition codes and its cumulative sum, then scored
  on a grid of outer thresholds;
* a second condition, searched for the best few first conditions (beam).

The best few conditioned candidates are then refined: numeric conditions move to
the best cut between the neighbouring grid points, and the outer threshold is
the exact CART threshold of the resulting per-sample values.
"""

import heapq
import json
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from sklink.expressions import Aggregate, Condition, Expression, SampleFeature
from sklink.tree._binning import make_edges, short_threshold
from sklink.tree._criteria import Criterion
from sklink.tree._data import CondColumn, Family, TrainingData
from sklink.tree._splitter import (
    NodeStats,
    best_categorical_split,
    exact_split,
    numeric_histograms,
    score_numeric,
    score_values,
)

__all__ = [
    "GrowParams",
    "NodeObserver",
    "RelationalTree",
    "SplitCandidates",
    "grow_tree",
]

Array = npt.NDArray[np.float64]
_EPSILON = float(np.finfo(np.float64).eps)
_CHUNK_ELEMENTS = 1 << 21
# Below this many samples a node scores conditioned aggregates by sorting their
# values instead of binning them, which is exact and cheaper. A node is small
# when both its samples and their total size weight are below the limit, so
# that integer weights take the same path as repeated rows.
_SORT_LIMIT = 96
TREE_LEAF = -1


# --------------------------------------------------------------------- tree
@dataclass
class SplitCandidates:
    """Best questions scored at the split nodes of a tree, the chosen one first.

    The candidates of node ``i`` are entries ``offsets[i]`` to
    ``offsets[i + 1] - 1`` of the per-candidate arrays; a leaf has none. The
    first entry of a split node is the question the node asks, with exactly its
    threshold or categories, missing side and ``improvement``; the others
    follow by decreasing ``improvement``. No two entries of a node ask the same
    question (same expression and threshold or categories). The table pickles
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
        n = values.shape[0]
        node = np.zeros(n, dtype=np.int64)
        samples: list[np.ndarray] = [np.arange(n)] if record else []
        nodes: list[np.ndarray] = [node.copy()] if record else []
        active = np.flatnonzero(self.children_left[node] != TREE_LEAF)
        while active.size:
            current = node[active]
            next_node = np.empty_like(current)
            for split in np.unique(current):
                at = current == split
                rows = active[at]
                left = self.go_left(int(split), values[rows, self.expression[split]])
                next_node[at] = np.where(
                    left, self.children_left[split], self.children_right[split]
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


# ------------------------------------------------------------- parameters
@dataclass(frozen=True)
class GrowParams:
    """Stopping rules and search settings, already resolved to numbers."""

    criterion: Criterion
    classification: bool
    n_channels: int
    max_depth: float
    min_samples_split: int
    min_samples_leaf: int
    min_weight_leaf: float
    max_features: int | None
    max_leaf_nodes: int | None
    min_impurity_decrease: float
    total_weight: float
    max_conditions: int
    beam_width: int = 4
    n_refine: int = 3
    refine_bins: int = 64
    record_candidates: int = 0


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
    name: str
    threshold: float
    missing_left: bool
    expression: Expression
    compute: Callable[[], Array]
    categorical: bool = False
    left_categories: tuple[int, ...] = ()
    family: int | None = None
    prim: str = ""
    agg: int | None = None
    conds: tuple[_Cond, ...] = ()
    binned: bool = False
    refined: bool = False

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


# A recorded candidate: canonical name, threshold, left codes, missing side,
# improvement and whether it was refined.
_Record = tuple[str, float, tuple[int, ...] | None, bool, float, bool]


@dataclass
class _Split:
    candidate: _Candidate
    values: Array
    left: npt.NDArray[np.bool_]
    ranked: list[_Record] | None = None


@dataclass
class _Node:
    samples: npt.NDArray[np.int64]
    depth: int
    parent: int
    is_left: bool
    weight: float
    impurity: float
    sums: Array
    split: _Split | None = None
    improvement: float = 0.0
    id: int = -1
    reported: bool = False  # began as a subtask of the observer, not yet ended


@dataclass
class _Builder:
    data: TrainingData
    stats: Array  # (n_samples, n_channels)
    counts: Array  # 1 for samples with positive weight
    labels: npt.NDArray[np.int64] | None
    params: GrowParams
    rng: np.random.Generator | np.random.RandomState
    entity: str | None
    sizes: Array  # multiplicity of each sample (sample weight or bootstrap count)
    expressions: dict[str, int] = field(default_factory=dict)
    expression_list: list[Expression] = field(default_factory=list)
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

    # ------------------------------------------------------------ helpers
    def is_small(self, samples: np.ndarray) -> bool:
        """Whether a node is scored exactly by sorting (see ``_SORT_LIMIT``)."""
        return (
            len(samples) <= _SORT_LIMIT
            and float(self.sizes[samples].sum()) <= _SORT_LIMIT
        )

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
        return _Node(samples, depth, parent, is_left, weight, impurity, sums)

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
        self.categories_left.append(np.empty(0, dtype=np.int64))
        self.missing_left.append(False)
        self.impurity.append(node.impurity)
        self.n_samples.append(int(self.counts[node.samples].sum()))
        self.weighted.append(node.weight)
        if self.params.classification:
            total = node.sums.sum()
            self.value.append(node.sums / total if total > 0 else node.sums)
        else:
            w = node.sums[0]
            self.value.append(np.array([node.sums[1] / w if w > 0 else 0.0]))
        self.improvement.append(0.0)
        return node_id

    def register(self, expression: Expression) -> int:
        name = expression.name
        if name not in self.expressions:
            self.expressions[name] = len(self.expression_list)
            self.expression_list.append(expression)
        return self.expressions[name]

    def is_leaf(self, node: _Node) -> bool:
        p = self.params
        n = float(self.counts[node.samples].sum())
        return (
            node.depth >= p.max_depth
            or n < p.min_samples_split
            or n < 2 * p.min_samples_leaf
            or node.weight < 2 * p.min_weight_leaf
            or node.impurity <= _EPSILON
        )

    # ------------------------------------------------------------- search
    def find_split(self, node: _Node) -> None:
        if self.stopped or self.is_leaf(node):
            return
        p = self.params
        samples = node.samples
        stats = self.node_stats(samples)
        parent_cost = float(p.criterion.cost(node.sums[None, :])[0])
        tol = 1e-12 * max(1.0, abs(parent_cost))
        best: _Candidate | None = None
        pool: list[_Candidate] | None = [] if p.record_candidates else None
        # As in scikit-learn, the search goes on beyond max_features groups
        # until at least one valid split is found.
        for groups in self.group_batches():
            if pool is not None:
                pool.clear()
            best = self.best_candidate(samples, stats, parent_cost, tol, groups, pool)
            if best is not None:
                break
        if best is None:
            return
        improvement = max(best.gain, 0.0) / p.total_weight
        if improvement + _EPSILON < p.min_impurity_decrease:
            return
        values = best.compute()
        left = self._go_left(best, values)
        n_left = float(self.counts[samples[left]].sum())
        n_right = float(self.counts[samples[~left]].sum())
        if n_left == 0 or n_right == 0:
            return
        if not np.isnan(values).any():
            # No missing values here during training: send them to the heavier side.
            crit = p.criterion
            w_left = float(
                crit.weight(self.stats[samples[left]].sum(axis=0)[None, :])[0]
            )
            w_right = float(
                crit.weight(self.stats[samples[~left]].sum(axis=0)[None, :])[0]
            )
            best.missing_left = w_left > w_right
        ranked = None if pool is None else self.rank(best, pool)
        node.split = _Split(best, values, left, ranked)
        node.improvement = improvement

    def rank(self, best: _Candidate, pool: list[_Candidate]) -> list[_Record]:
        """Record the chosen question, then the best other distinct questions."""
        total = self.params.total_weight

        def record(c: _Candidate) -> tuple[Any, _Record]:
            codes = tuple(int(k) for k in c.left_categories) if c.categorical else None
            threshold = np.nan if c.categorical else float(c.threshold)
            key = (c.name, codes) if c.categorical else (c.name, threshold)
            # The same arithmetic as the node improvement in apply_split.
            improvement = max(c.gain, 0.0) / total * total
            entry = (c.name, threshold, codes, bool(c.missing_left))
            return key, (*entry, improvement, c.refined)

        key, chosen = record(best)
        seen = {key}
        out = [chosen]
        others = [c for c in pool if c is not best and np.isfinite(c.gain)]
        others.sort(key=lambda c: (-c.gain, c.order()))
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
        samples: np.ndarray,
        stats: NodeStats,
        parent_cost: float,
        tol: float,
        groups: dict[tuple[Any, ...], set[Any] | None],
        pool: list[_Candidate] | None = None,
    ) -> _Candidate | None:
        """Best valid question among the candidate groups (empty: all groups).

        ``pool``, when given, receives every scored question: the refined
        candidates replace the binned ones they come from.
        """
        p = self.params
        best: _Candidate | None = None
        for candidate in self.base_candidates(samples, stats, parent_cost, groups):
            if pool is not None:
                pool.append(candidate)
            if _better(candidate, best, tol):
                best = candidate
        derived: list[_Candidate] = []
        for f, family in enumerate(self.data.families):
            allowed = groups.get(("family", f))
            if groups and allowed is None:
                continue
            derived.extend(
                self.family_candidates(f, family, samples, stats, parent_cost, allowed)
            )
        derived.sort(key=lambda c: (-c.gain, c.order()))
        n_refine = 1 if self.is_small(samples) else p.n_refine
        for candidate in derived[:n_refine]:
            refined = self.refine(candidate, samples, stats, parent_cost)
            if pool is not None:
                pool.append(refined)
            if _better(refined, best, tol):
                best = refined
        if pool is not None:
            pool.extend(derived[n_refine:])
        if best is None or not np.isfinite(best.gain):
            return None
        return best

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
        groups: list[tuple[Any, ...]] = [
            ("base", j) for j in range(len(self.data.base))
        ]
        for f, family in enumerate(self.data.families):
            groups.append(("family", f, "rows"))
            groups.extend(("family", f, a) for a in range(len(family.aggs)))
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
    ) -> list[_Candidate]:
        p = self.params
        data = self.data
        columns = [
            j for j in range(len(data.base)) if not groups or ("base", j) in groups
        ]
        numeric = [j for j in columns if not data.base[j].categorical]
        out: list[_Candidate] = []
        if numeric:
            missing_codes = data.missing_codes[numeric]
            n_bins = int(missing_codes.max()) + 1
            hist = None
            counts = None
            step = max(1, _CHUNK_ELEMENTS // len(numeric))
            for lo in range(0, len(samples), step):
                part = samples[lo : lo + step]
                h, c = numeric_histograms(
                    data.codes[np.ix_(part, numeric)],
                    missing_codes,
                    n_bins,
                    self.node_stats(part),
                )
                hist = h if hist is None else hist + h
                counts = c if counts is None else counts + c
            assert hist is not None
            assert counts is not None
            gain, bins, missing_left, _, _ = score_numeric(
                hist,
                counts,
                missing_codes,
                p.criterion,
                parent_cost,
                min_samples_leaf=p.min_samples_leaf,
                min_weight_leaf=p.min_weight_leaf,
            )
            for i, j in enumerate(numeric):
                if not np.isfinite(gain[i]):
                    continue
                feature = data.base[j]
                b = int(bins[i])
                column = data.values[samples, j]
                if b >= len(feature.edges):
                    threshold = np.inf
                else:
                    threshold = _node_midpoint(column, float(feature.edges[b]))
                out.append(
                    _Candidate(
                        float(gain[i]),
                        _depth(feature.expression),
                        _n_conditions(feature.expression),
                        feature.expression.name,
                        threshold,
                        bool(missing_left[i]),
                        feature.expression,
                        _constant(column),
                    )
                )
        for j in columns:
            feature = data.base[j]
            if not feature.categorical:
                continue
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
        return out

    # ------------------------------------------------------- families
    def family_candidates(
        self,
        f: int,
        family: Family,
        samples: np.ndarray,
        stats: NodeStats,
        parent_cost: float,
        allowed: set[Any] | None,
    ) -> list[_Candidate]:
        p = self.params
        rows, local = _gather(family.offsets, samples)
        prims = _prim_keys(family, allowed)
        if not prims or rows.size == 0:
            return []
        best: dict[
            tuple[str, int | None], tuple[float, tuple[_Cond, ...], float, bool]
        ] = {}
        # Best gain of every first condition and the primitives that reach it.
        first: dict[_Cond, list[tuple[float, tuple[str, int | None]]]] = {}
        specs = [_column_spec(column, c) for c, column in enumerate(family.cond)]
        if specs:
            conds, scores = self.scan(
                family, rows, local, samples, stats, parent_cost, specs, prims
            )
            for key, (gain, cuts, missing_left) in scores.items():
                i = int(np.argmax(gain))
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
            ranked = sorted(first.items(), key=lambda item: -max(g for g, _ in item[1]))
            width = 1 if self.is_small(samples) else p.beam_width
            for cond1, scored in ranked[:width]:
                # The second condition is searched for the primitives that did best
                # with the first one, plus count (which also gives exists).
                scored.sort(key=lambda t: -t[0])
                keys = list(
                    dict.fromkeys([k for _, k in scored[:2]] + [("count", None)])
                )
                keys = [k for k in keys if k in prims]
                mask = _condition_mask(family.cond[cond1[0]], cond1, rows)
                sub_rows, sub_local = rows[mask], local[mask]
                if specs:
                    conds, scores = self.scan(
                        family,
                        sub_rows,
                        sub_local,
                        samples,
                        stats,
                        parent_cost,
                        specs,
                        keys,
                    )
                    for key, (gain, cuts, missing_left) in scores.items():
                        for i in np.argsort(-gain, kind="stable")[:2]:
                            if not np.isfinite(gain[i]) or conds[i] == cond1:
                                continue
                            if key not in best or gain[i] > best[key][0]:
                                pair = tuple(sorted((cond1, conds[i])))
                                best[key] = (
                                    float(gain[i]),
                                    pair,
                                    float(cuts[i]),
                                    bool(missing_left[i]),
                                )
                            break
        out = []
        for (prim, agg), (top_gain, top_conds, threshold, top_missing) in best.items():
            out.append(
                self.family_candidate(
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
            )
        return out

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
        expression = self.family_expression(family, prim, agg, conds, binned=binned)

        def compute() -> Array:
            return _family_values(family, samples, prim, agg, conds, binned=binned)

        return _Candidate(
            gain,
            family.path.depth,
            len(conds),
            expression.name,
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
            where.append(Condition(column.name, op, value))  # type: ignore[arg-type]
        column_name = family.aggs[agg].name if agg is not None else None
        return Aggregate(prim, family.path, column_name, tuple(where))

    def scan(
        self,
        family: Family,
        rows: np.ndarray,
        local: np.ndarray,
        samples: np.ndarray,
        stats: NodeStats,
        parent_cost: float,
        columns: Sequence["_ColumnSpec"],
        prims: Sequence[tuple[str, int | None]],
    ) -> tuple[
        list[_Cond], dict[tuple[str, int | None], tuple[Array, np.ndarray, np.ndarray]]
    ]:
        """Score every condition on several columns for every primitive at once.

        The condition codes of all columns share one per-sample histogram, so a
        node costs one ``bincount`` per aggregated quantity, not one per column.
        """
        p = self.params
        conds: list[_Cond] = [cond for spec in columns for cond in spec.conds]
        m = len(samples)
        small = self.is_small(samples)
        q = len(conds)
        if q == 0:
            return conds, {}
        widths = np.asarray([spec.n_codes + 1 for spec in columns], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(widths)[:-1]))
        total_width = int(widths.sum())
        n_columns = len(columns)
        step = max(1, _CHUNK_ELEMENTS // max(total_width, q * 2))
        hists: dict[tuple[str, int | None], tuple[Array, Array]] = {}
        sorted_scores: dict[
            tuple[str, int | None], tuple[Array, Array, np.ndarray]
        ] = {}
        edges_of = {key: _outer_edges(family, *key) for key in prims}
        if small:
            step = m

        def matrix_of(hist: Array) -> Array:
            parts = [
                _condition_matrix(
                    hist[:, int(o) : int(o) + int(w)], spec.n_codes, spec.ops
                )
                for spec, o, w in zip(columns, offsets, widths, strict=True)
            ]
            return parts[0] if n_columns == 1 else np.hstack(parts)

        for lo in range(0, m, step):
            hi = min(m, lo + step)
            r0, r1 = np.searchsorted(local, [lo, hi])
            chunk_rows = rows[r0:r1]
            codes_stack = np.column_stack(
                [spec.codes[chunk_rows].astype(np.int64) for spec in columns]
            )
            index = (
                (local[r0:r1] - lo)[:, None] * total_width
                + offsets[None, :]
                + codes_stack
            ).ravel()

            def histogram(
                weights: np.ndarray | None,
                index: np.ndarray = index,
                shape: tuple[int, int] = (hi - lo, total_width),
            ) -> Array:
                w = None if weights is None else np.repeat(weights, n_columns)
                flat = np.bincount(index, weights=w, minlength=shape[0] * shape[1])
                return flat.reshape(shape).astype(np.float64)

            count = matrix_of(histogram(None))
            part = samples[lo:hi]
            node = self.node_stats(part)
            matrices: dict[tuple[str, int | None], Array] = {}
            for key in prims:
                prim, agg = key
                if prim == "count":
                    matrices[key] = count
                elif prim == "proportion":
                    total = family.total_rows[part][:, None]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        matrices[key] = np.where(
                            total > 0, count / np.where(total > 0, total, 1.0), np.nan
                        )
                else:
                    assert agg is not None
                    column_agg = family.aggs[agg]
                    sums = matrix_of(histogram(column_agg.values[chunk_rows]))
                    if prim == "sum":
                        matrices[key] = sums
                    else:
                        present = matrix_of(
                            histogram(column_agg.present[chunk_rows].astype(np.float64))
                        )
                        with np.errstate(invalid="ignore", divide="ignore"):
                            matrices[key] = np.where(
                                present > 0,
                                sums / np.where(present > 0, present, 1.0),
                                np.nan,
                            )
            if small:
                for key, matrix in matrices.items():
                    sorted_scores[key] = score_values(
                        matrix,
                        node,
                        p.criterion,
                        parent_cost,
                        min_samples_leaf=p.min_samples_leaf,
                        min_weight_leaf=p.min_weight_leaf,
                    )
                continue
            for key, matrix in matrices.items():
                edges = edges_of[key]
                if key[0] == "count":
                    lut = np.searchsorted(
                        edges, np.arange(int(matrix.max(initial=0)) + 1), side="left"
                    )
                    codes = lut.astype(np.uint16)[matrix.astype(np.int64)]
                else:
                    codes = np.searchsorted(edges, matrix, side="left").astype(
                        np.uint16
                    )
                    codes[np.isnan(matrix)] = len(edges) + 1
                missing_codes = np.full(q, len(edges) + 1, dtype=np.int64)
                h, cnt = numeric_histograms(codes, missing_codes, len(edges) + 2, node)
                if key in hists:
                    hists[key] = (hists[key][0] + h, hists[key][1] + cnt)
                else:
                    hists[key] = (h, cnt)
        if small:
            return conds, sorted_scores
        scores = {}
        for key, (h, cnt) in hists.items():
            edges = edges_of[key]
            missing_codes = np.full(q, len(edges) + 1, dtype=np.int64)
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
        return conds, scores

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
            assert column.values is not None
            others = [cond for j, cond in enumerate(conds) if j != i]
            mask = np.ones(rows.size, dtype=bool)
            for other in others:
                mask &= _value_mask(family.cond[other[0]], other, rows)
            sub_rows, sub_local = rows[mask], local[mask]
            k = int(np.searchsorted(column.edges, value))
            lo = column.edges[k - 1] if k > 0 else -np.inf
            hi = column.edges[k + 1] if k + 1 < len(column.edges) else np.inf
            raw = column.values[sub_rows]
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
            codes = np.full(len(column.values), len(fine) + 1, dtype=np.uint16)
            sub_values = column.values[sub_rows]
            codes[sub_rows] = np.where(
                np.isnan(sub_values),
                len(fine) + 1,
                np.searchsorted(fine, sub_values, side="left"),
            )
            _, scores = self.scan(
                family,
                sub_rows,
                sub_local,
                samples,
                stats,
                parent_cost,
                [
                    _ColumnSpec(
                        codes,
                        len(fine) + 1,
                        [op],
                        [(c, op, float(k)) for k in range(len(fine))],
                    )
                ],
                [key],
            )
            fine_gain = scores[key][0]
            j = int(np.argmax(fine_gain))
            if np.isfinite(fine_gain[j]):
                conds[i] = (c, op, short_threshold(float(fine[j]), column.values))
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
        self.categories_left[i] = np.asarray(candidate.left_categories, dtype=np.int64)
        self.missing_left[i] = bool(candidate.missing_left)
        self.improvement[i] = node.improvement * self.params.total_weight
        if split.ranked is not None:
            self.recorded[i] = split.ranked
        left = self.make_node(node.samples[split.left], node.depth + 1, i, True)
        right = self.make_node(node.samples[~split.left], node.depth + 1, i, False)
        node.split = None
        return left, right

    def open(self, node: _Node) -> None:
        """Add ``node`` and search its split, unless the growth was stopped.

        After a stop the node is added as a leaf, without reporting it.
        """
        if self.observer is not None and not self.stopped:
            self.observer.begin()
            node.reported = True
        self.add_node(node)
        self.find_split(node)

    def end(self, node: _Node) -> None:
        """Report a node whose fate is decided: split, or a leaf for good.

        Only nodes that began are reported; a true return stops the growth.
        """
        if self.observer is None or not node.reported:
            return
        node.reported = False
        if self.observer.end(node.id):
            self.stopped = True

    def grow(self, samples: np.ndarray) -> None:
        root = self.make_node(samples, 0, -1, True)
        if self.params.max_leaf_nodes is None:
            stack = [root]
            while stack:
                node = stack.pop()
                self.open(node)
                if node.split is not None:
                    left, right = self.apply_split(node)
                    stack.append(right)
                    stack.append(left)
                self.end(node)
            return
        self.open(root)
        heap: list[tuple[float, int, _Node]] = []
        if root.split is not None:
            heapq.heappush(heap, (-root.improvement, root.id, root))
        else:
            self.end(root)
        leaves = 1
        while heap and leaves < self.params.max_leaf_nodes and not self.stopped:
            _, _, node = heapq.heappop(heap)
            left, right = self.apply_split(node)
            self.end(node)
            leaves += 1
            for child in (left, right):
                self.open(child)
                if child.split is not None:
                    heapq.heappush(heap, (-child.improvement, child.id, child))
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
            value=np.asarray(self.value, dtype=np.float64)[:, None, :],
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
    stands for (its sample weight, or its bootstrap count), without class
    weights; it defaults to the criterion weight. It weighs the samples where
    the search depends on their distribution, so that integer weights grow the
    tree of repeated rows. ``observer``, when given, follows the growth node by
    node and can stop it (see :class:`NodeObserver`).
    """
    weight = params.criterion.weight(stats)
    counts = (weight > 0).astype(np.float64)
    if samples is None:
        samples = np.flatnonzero(weight > 0)
    else:
        samples = np.sort(np.asarray(samples, dtype=np.int64))
        samples = samples[weight[samples] > 0]
    builder = _Builder(
        data,
        stats,
        counts,
        labels,
        params,
        rng,
        data.entity,
        weight if sizes is None else np.asarray(sizes, dtype=np.float64),
        observer=observer,
    )
    builder.grow(samples)
    tree = builder.tree()
    # Leaves keep the placeholder feature index -2, as in scikit-learn.
    return tree, builder.expression_list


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


def _condition_matrix(hist: Array, n_codes: int, ops: Sequence[str]) -> Array:
    """Per-sample totals of rows matching every condition, one column each."""
    if ops == ["=="]:
        return hist[:, :n_codes]
    cumulative = np.cumsum(hist[:, :n_codes], axis=1)
    le = cumulative[:, :-1]
    out = []
    for op in ops:
        out.append(le if op == "<=" else cumulative[:, -1:] - le)
    return np.hstack(out) if len(out) > 1 else out[0]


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
    assert column.values is not None
    raw = column.values[rows]
    with np.errstate(invalid="ignore"):
        return raw <= value if op == "<=" else raw > value  # type: ignore[no-any-return]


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
    sums = np.bincount(hit, weights=column_agg.values[rows][mask], minlength=m)
    if prim == "sum":
        return sums
    present = np.bincount(
        hit, weights=column_agg.present[rows][mask].astype(np.float64), minlength=m
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(present > 0, sums / np.where(present > 0, present, 1.0), np.nan)
