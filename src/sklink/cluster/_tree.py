"""Clustering trees: clusters described by questions about related tables."""

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import ClusterMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from sklink._compat import with_callbacks
from sklink.cluster._common import featurize_fit, featurizer_params
from sklink.cluster._embedding import check_n_components
from sklink.database import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree._builder import grow_tree
from sklink.tree._classes import (
    BaseRelationalTree,
    _check_int,
    _NodeTasks,
    begin_fit_task,
    end_fit_task,
    evaluate_expressions,
)

__all__ = ["RelationalClusteringTree"]

Array = npt.NDArray[np.float64]

_FEATURIZER_PARAMS = (
    "database",
    "entity",
    "key",
    "time",
    "max_relationship_depth",
    "max_lookup_depth",
    "primitives",
    "max_categories",
    "allow_reverse_paths",
    "handle_unknown_entity",
)


class MultiTargetSquaredError:
    """Sum of the variances of several targets.

    Channels: ``(w, w*y_1, ..., w*y_d, w*sum_j y_j**2)``. The cost of a node is
    its weighted sum of squared distances to the node centroid, the k-means
    objective; the leaf value is the centroid. Categorical splits order the
    categories by the mean of the first target, the exact order for one
    target and the usual heuristic for several, which is why the targets are
    principal components, first component first.
    """

    def weight(self, stats: Array) -> Array:
        return stats[..., 0]

    def leaf_value(self, sums: Array) -> Array:
        w = sums[0]
        return sums[1:-1] / w if w > 0 else np.zeros(len(sums) - 2)

    def leaf_values(self, sums: Array) -> Array:
        w = sums[:, :1]
        linear = sums[:, 1:-1]
        return np.divide(linear, w, out=np.zeros_like(linear), where=w > 0)

    def cost(self, stats: Array) -> Array:
        w = stats[..., 0]
        linear = stats[..., 1:-1]
        squares = np.einsum("...k,...k->...", linear, linear)
        out = stats[..., -1] - squares / np.where(w > 0, w, 1.0)
        return np.maximum(out, 0.0)  # type: ignore[no-any-return]

    def impurity(self, stats: Array) -> Array:
        w = stats[..., 0]
        return np.where(w > 0, self.cost(stats) / np.where(w > 0, w, 1.0), 0.0)


_CRITERION = MultiTargetSquaredError()


def _targets(Z: Array, weight: Array) -> Array:
    """Rotate ``Z`` onto its weighted principal axes, first component first.

    The first target then orders categories well. A rotation leaves distances,
    and so every split gain, unchanged. The axes are those of the weighted
    covariance, so that integer weights are equivalent to repeated rows.
    """
    centred = Z - np.average(Z, axis=0, weights=weight)
    _, _, vt = np.linalg.svd(np.sqrt(weight)[:, None] * centred, full_matrices=False)
    return centred @ vt.T


def _number_leaves(tree: Any) -> npt.NDArray[np.int64]:
    """Give every leaf its cluster, counting from the top, left branch first.

    That is the order of :func:`~sklink.inspection.export_text`; split nodes
    get ``-1``.
    """
    out = np.full(tree.node_count, -1, dtype=np.int64)
    stack, k = [0], 0
    while stack:
        node = stack.pop()
        left = int(tree.children_left[node])
        if left == -1:
            out[node] = k
            k += 1
        else:
            stack.append(int(tree.children_right[node]))
            stack.append(left)
    return out


def _node_centroids(
    tree: Any, centers: Array, leaf_to_cluster: npt.NDArray[np.int64]
) -> Array:
    """Centroid of every node, shape ``(node_count, 1, n_features)``.

    A split node's centroid is the weighted mean of its children's: children
    have larger ids than their parent, so one pass from the last node up
    fills every node.
    """
    values = np.zeros((tree.node_count, centers.shape[1]))
    weights = tree.weighted_n_node_samples
    for node in range(tree.node_count - 1, -1, -1):
        left = int(tree.children_left[node])
        if left == -1:
            values[node] = centers[leaf_to_cluster[node]]
            continue
        right = int(tree.children_right[node])
        total = weights[left] + weights[right]
        values[node] = (
            weights[left] * values[left] + weights[right] * values[right]
        ) / (total if total > 0 else 1.0)
    return values[:, None, :]


class RelationalClusteringTree(ClusterMixin, BaseRelationalTree):  # type: ignore[misc]
    """Clustering tree: clusters of entities defined by relational questions.

    A top-down clustering tree (Blockeel, De Raedt and Ramon, 1998) whose
    questions are those of :class:`~sklink.tree.RelationalDecisionTreeRegressor`:
    aggregates of related tables, optionally under learned conditions, such
    as ``count(orders[amount > 100]) > 2``. Instead of a target, every split
    reduces the k-means objective of the samples described by the relational
    features of :class:`~sklink.feature_extraction.RelationalFeaturizer`
    (standardized, as in :class:`~sklink.cluster.RelationalKMeans`). The tree
    grows best-first until it has ``n_clusters`` leaves; each leaf is a
    cluster, and the path from the root reads as its definition. With
    ``database=None`` it splits on the columns of ``X`` alone.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` clusters the columns of ``X`` alone.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    n_clusters : int, default=8
        Maximum number of clusters (leaves). The tree has fewer when no
        further split is allowed.
    max_depth : int, default=None
        Maximum depth of the tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each cluster.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each cluster.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of candidate groups tried at each node (see the tree).
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted decrease of the within-cluster
        variance reaches this.
    n_components : int, float or None, default=None
        Describe the samples by this many principal components of the
        standardized features (a float in ``(0, 1)``: enough to explain that
        fraction of the variance). An int is at most the number of
        standardized features and of samples of positive weight. ``None``
        keeps every standardized feature.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path, in the questions and in
        the features that describe the samples.
    max_lookup_depth : int, default=1
        Maximum number of many-to-one hops from the rows a path aggregates to
        the columns its conditions read and that are aggregated like the
        columns of the path's last table, such as
        ``mean(orders.order_items.products.price)``, in the questions and in
        the features that describe the samples (see the tree).
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates, in the questions and in
        the features that describe the samples.
    max_conditions : int, default=1
        Conditions learned inside an aggregate: 0, 1 or 2. The default is 1,
        not 2 as in the supervised trees: a clustering tree is read as a
        description of its clusters, and one condition per aggregate keeps
        its questions short.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in conditions, and that get their own
        features in the description of the samples.
    record_candidates : int, default=5
        Number of best questions kept for each split node (see the tree).
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    random_state : int, RandomState or None, default=None
        Controls the sampling of ``max_features``.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster of every row of ``X`` seen in ``fit``.
    n_clusters_ : int
        Number of clusters, the leaves of the tree.
    cluster_centers_ : ndarray of shape (n_clusters_, n_embedding_features)
        Centroid of each cluster in the embedding space.
    inertia_ : float
        Weighted sum of squared distances of the training rows to the centroid
        of their cluster. It is comparable with the ``inertia_`` of
        :class:`~sklink.cluster.RelationalKMeans` when both describe the
        samples with the same features: same ``primitives``,
        ``max_relationship_depth``, ``max_lookup_depth``, ``max_categories``
        (whose default differs, 32 here and 10 there) and ``n_components``,
        with ``conditional`` (``False``, as here), ``windows``, ``include`` and
        ``exclude`` of the k-means left at their defaults.
    leaf_to_cluster_ : ndarray of shape (node_count,)
        Cluster of every node of ``tree_``, ``-1`` for split nodes. Clusters
        are numbered in the order in which
        :func:`~sklink.inspection.export_text` prints their leaves.
    tree_ : RelationalTree
        Fitted tree structure; ``value`` holds the centroids.
    expressions_ : tuple of Expression
        Questions used by the tree.
    featurizer_ : RelationalFeaturizer
        Fitted featurizer that describes the samples.
    embedding_feature_names_ : ndarray of str
        Names of the columns of ``cluster_centers_`` (see
        :class:`~sklink.cluster.RelationalKMeans`).
    feature_importances_ : ndarray of shape (n_features_in_,)
        Impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.

    See Also
    --------
    sklink.cluster.RelationalKMeans : K-means on the same features, with
        clusters that are not restricted to the cells of a tree.
    sklink.inspection.export_text : Print the definition of every cluster.

    Notes
    -----
    A split is chosen by the decrease of the within-cluster sum of squares,
    the k-means objective, so the tree is a divisive k-means whose clusters
    are cells of questions about the database. It optimizes that objective
    less well than :class:`~sklink.cluster.RelationalKMeans`, and in exchange
    each cluster has a short definition. Single outliers can make the largest
    decrease; raise ``min_samples_leaf`` for clusters of a useful size.

    Every candidate split sums each standardized feature over the samples,
    so the fit takes time in proportion to the number of features: tens of them
    make it much slower than a supervised tree on the same rows. A float
    ``n_components`` such as ``0.9`` usually keeps far fewer columns, and the
    optional Numba kernels (``pip install scikit-link[numba]``) speed up the
    sums.

    References
    ----------
    H. Blockeel, L. De Raedt and J. Ramon, "Top-down induction of clustering
    trees", *Proceedings of the 15th International Conference on Machine
    Learning*, 1998.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.cluster import RelationalClusteringTree
    >>> shop = load_shop()
    >>> model = RelationalClusteringTree(
    ...     shop.database, entity="customers", key=0, n_clusters=3,
    ...     min_samples_leaf=4,
    ... ).fit(shop.X)
    >>> model.n_clusters_
    3
    """

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_clusters: int = 8,
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        min_impurity_decrease: float = 0.0,
        n_components: int | float | None = None,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 5,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.n_clusters = n_clusters
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.n_components = n_components
        self.max_relationship_depth = max_relationship_depth
        self.max_lookup_depth = max_lookup_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.record_candidates = record_candidates
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.random_state = random_state

    # The tree machinery reads these; they are fixed by the clustering task.
    @property
    def criterion(self) -> str:  # type: ignore[override]
        """Split criterion of the tree machinery (fixed)."""
        return "squared_error"

    @property
    def max_leaf_nodes(self) -> int:  # type: ignore[override]
        """Leaves of the best-first growth, as the tree machinery checks them.

        ``n_clusters=1`` is applied in ``fit``.
        """
        return max(2, int(self.n_clusters))

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.target_tags.required = False
        return tags

    @with_callbacks
    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> Self:
        """Grow the clustering tree.

        With scikit-learn 1.9 or later, callbacks set with ``set_callbacks``
        follow the fit: every node is a subtask named ``"node"``, as in
        :class:`~sklink.tree.RelationalDecisionTreeRegressor`.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. A row of weight zero learns nothing, as if it were
            not in ``X``, but still gets a label.

        Returns
        -------
        self : RelationalClusteringTree
            Fitted estimator.
        """
        _check_int(self.n_clusters, "n_clusters", 1)
        check_n_components(self.n_components)
        validated, database = self._validate_fit_X(X)
        weight = self._check_sample_weight(sample_weight, validated.n_samples)
        rows = np.flatnonzero(weight > 0)
        if rows.size == 0:
            raise ValueError(
                "All sample weights are zero; at least one must be positive."
            )
        if rows.size < 2:
            raise ValueError(
                f"n_samples={rows.size}: a clustering tree needs at least 2 "
                "samples of positive weight."
            )
        context = begin_fit_task(self, X, None, sample_weight, max_subtasks=None)
        # Without conditional aggregates, as the k-means describes the samples
        # by default: many correlated columns would dominate the distances.
        featurizer = RelationalFeaturizer(
            **featurizer_params(self, _FEATURIZER_PARAMS),
            conditional=False,
            passthrough=True,
        )
        featurizer._check_params()
        featurizer._validate_X(X, reset=True)
        embedding, Z = featurize_fit(
            featurizer, validated, database, weight, self.n_components
        )
        data = self._training_data(validated, database, rows, weight[rows])
        w = weight[rows]
        z = Z[rows]
        targets = _targets(z, w)
        stats = np.column_stack(
            (w, w[:, None] * targets, w * np.einsum("ij,ij->i", targets, targets))
        )
        params = dataclasses.replace(
            self._grow_params(len(rows), w, stats.shape[1], data.n_groups),
            criterion=_CRITERION,
            max_leaf_nodes=int(self.n_clusters),
        )
        tree, expressions = grow_tree(
            data,
            stats,
            None,
            params,
            check_random_state(self.random_state),
            sizes=w / data.weight_unit,
            observer=_NodeTasks(self, context),
        )
        self.tree_ = tree
        self.expressions_ = tuple(expressions)
        self._set_fitted_state(validated, database, data)
        values = evaluate_expressions(
            self, validated, database, self.expressions_, self.categories_
        )
        leaves = tree.apply(values)
        is_leaf = tree.children_left == -1
        self.leaf_to_cluster_ = _number_leaves(tree)
        self.n_clusters_ = int(is_leaf.sum())
        self.labels_ = self.leaf_to_cluster_[leaves]
        # Centroids in the embedding space, from the training rows of each
        # leaf; the tree stores them as the values of its nodes.
        k, train_labels = self.n_clusters_, self.labels_[rows]
        totals = np.bincount(train_labels, weights=w, minlength=k)
        sums = np.zeros((k, Z.shape[1]))
        np.add.at(sums, train_labels, w[:, None] * z)
        centers = sums / np.where(totals > 0, totals, 1.0)[:, None]
        self.cluster_centers_ = centers
        tree.value = _node_centroids(tree, centers, self.leaf_to_cluster_)
        self.inertia_ = float(
            np.dot(w, np.sum((z - centers[train_labels]) ** 2, axis=1))
        )
        self.featurizer_ = featurizer
        self.embedding_feature_names_ = embedding.output_names
        end_fit_task(self, context, X, None, sample_weight)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Cluster of every row of ``X``: the leaf it reaches.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster index of every row.
        """
        check_is_fitted(self, "leaf_to_cluster_")
        return self.leaf_to_cluster_[self.apply(X)]
