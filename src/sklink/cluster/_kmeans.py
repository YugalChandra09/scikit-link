"""K-means on relational features of multi-table data."""

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin,
)
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted

from sklink._base import VersionedStateMixin
from sklink.cluster._common import (
    check_sample_weight,
    featurize,
    featurize_fit,
    featurizer_params,
)
from sklink.cluster._embedding import check_n_components
from sklink.database import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree._classes import _is_int

__all__ = ["RelationalKMeans"]

_FEATURIZER_PARAMS = (
    "database",
    "entity",
    "key",
    "time",
    "max_relationship_depth",
    "max_lookup_depth",
    "primitives",
    "conditional",
    "max_categories",
    "windows",
    "include",
    "exclude",
    "allow_reverse_paths",
    "handle_unknown_entity",
)


class RelationalKMeans(
    ClassNamePrefixFeaturesOutMixin,  # type: ignore[misc]
    ClusterMixin,  # type: ignore[misc]
    TransformerMixin,  # type: ignore[misc]
    VersionedStateMixin,
    BaseEstimator,  # type: ignore[misc]
):
    """K-means clustering of the entities of a multi-table database.

    Each sample (a row of ``X``) is described by the relational features of
    :class:`~sklink.feature_extraction.RelationalFeaturizer`, such as
    ``count(orders)``, ``mean(orders.amount)`` or
    ``proportion(orders.order_items[products.category == 'toys'])``, and by
    the other columns of ``X``. The features are standardized (categorical
    ones as indicators, missing values at the training mean), optionally
    projected on their principal components, and clustered with
    :class:`sklearn.cluster.KMeans`. This is clustering by propositionalization
    (see References): the relational structure is summarized by aggregates,
    then a flat clustering algorithm runs on them. With ``database=None`` it
    is k-means on the standardized columns of ``X``.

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
        With a cutoff, a sample is described only by rows before it.
    n_clusters : int, default=8
        Number of clusters.
    init : {"k-means++", "random"}, callable or array-like, default="k-means++"
        Initialization of the centers, in the space of the embedding (see
        :class:`sklearn.cluster.KMeans`).
    n_init : "auto" or int, default="auto"
        Number of runs with different initial centers; the best is kept.
    max_iter : int, default=300
        Maximum number of iterations of a run.
    tol : float, default=1e-4
        Relative tolerance on the change of the centers to declare convergence.
    algorithm : {"lloyd", "elkan"}, default="lloyd"
        K-means algorithm.
    n_components : int, float or None, default=None
        Project the standardized features on this many principal components
        (a float in ``(0, 1)``: enough components to explain that fraction of
        the variance) before clustering. An int is at most the number of
        standardized features and of samples of positive weight. ``None``
        keeps every standardized feature.
    max_relationship_depth : int, default=2
        Maximum number of relationships followed from the entity table.
    max_lookup_depth : int, default=1
        Maximum number of lookups (many-to-one steps after the last table of a path,
        not counted by ``max_relationship_depth``) from the rows of a path to the
        columns that its category conditions read and that are aggregated like the
        columns of the path's last table, such as
        ``mean(orders.order_items.products.price)`` (see the featurizer).
    primitives : "default" or list of str, default="default"
        Aggregations to apply. ``"default"`` picks them from each column's type.
    conditional : bool, default=False
        Also aggregate numeric columns over the rows of each frequent
        category, as :class:`~sklink.feature_extraction.RelationalFeaturizer`
        does by default. Off by default here: these aggregates add many
        columns correlated with the unconditioned ones, which then weigh
        several times in the distances between samples.
    max_categories : int, default=10
        Number of most frequent categories per categorical column that get their
        own ``count`` and ``proportion`` features.
    windows : list of str, timedelta or timedelta64, default=None
        Temporal mode only: also aggregate over these windows before the cutoff.
    include, exclude : list of str, default=None
        Glob patterns over canonical names, table names or relationship names
        that select the features.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys of ``X`` missing from the entity table.
    random_state : int, RandomState or None, default=None
        Controls the initialization of the centers.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_embedding_features)
        Centers in the embedding space, whose columns are named by
        ``embedding_feature_names_``.
    labels_ : ndarray of shape (n_samples,)
        Cluster of every row of ``X`` seen in ``fit``.
    inertia_ : float
        Weighted sum of squared distances of the training rows to their center.
    n_iter_ : int
        Iterations of the best run.
    featurizer_ : RelationalFeaturizer
        Fitted featurizer that describes the samples.
    embedding_feature_names_ : ndarray of str
        Names of the columns of ``cluster_centers_``: a featurizer column, or
        ``"name == label"`` for the indicator of a category, when
        ``n_components`` is ``None``; ``"pc0"``, ``"pc1"``, ... otherwise.
    explained_variance_ratio_ : ndarray of shape (n_components,)
        Fraction of the variance of each principal component; only with
        ``n_components``.
    expressions_ : tuple of Expression
        Expressions of the featurizer columns.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of str
        Column names of ``X``, when it has them.

    See Also
    --------
    sklink.cluster.RelationalClusteringTree : Clusters described by questions
        about the related tables, such as ``count(orders) > 3``.

    Notes
    -----
    Every feature has the same weight after standardization, so a table with
    many columns has more say in the distance than a table with few. Narrow
    the features with ``include`` or ``exclude``, or set ``n_components`` to
    merge redundant aggregates.

    References
    ----------
    G. Anderson and B. Pfahringer, "Clustering relational data based on
    randomized propositionalization", *Inductive Logic Programming*, 2007.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.cluster import RelationalKMeans
    >>> shop = load_shop()
    >>> model = RelationalKMeans(
    ...     shop.database, entity="customers", key=0, n_clusters=3, random_state=0
    ... ).fit(shop.X)
    >>> model.labels_.shape
    (24,)
    """

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_clusters: int = 8,
        init: Any = "k-means++",
        n_init: Literal["auto"] | int = "auto",
        max_iter: int = 300,
        tol: float = 1e-4,
        algorithm: Literal["lloyd", "elkan"] = "lloyd",
        n_components: int | float | None = None,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        conditional: bool = False,
        max_categories: int = 10,
        windows: Sequence[str | dt.timedelta | np.timedelta64] | None = None,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.algorithm = algorithm
        self.n_components = n_components
        self.max_relationship_depth = max_relationship_depth
        self.max_lookup_depth = max_lookup_depth
        self.primitives = primitives
        self.conditional = conditional
        self.max_categories = max_categories
        self.windows = windows
        self.include = include
        self.exclude = exclude
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.random_state = random_state

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.transformer_tags.preserves_dtype = []
        return tags

    def _kmeans(self) -> KMeans:
        return KMeans(
            n_clusters=self.n_clusters,
            init=self.init,
            n_init=self.n_init,
            max_iter=self.max_iter,
            tol=self.tol,
            algorithm=self.algorithm,
            random_state=self.random_state,
        )

    def _fit(self, X: Any, sample_weight: Any) -> np.ndarray:
        """Fit and return the embedding of every row of ``X``."""
        check_n_components(self.n_components)
        featurizer = RelationalFeaturizer(
            **featurizer_params(self, _FEATURIZER_PARAMS), passthrough=True
        )
        featurizer._check_params()
        validated, database = featurizer._validate_X(X, reset=True)
        weight = check_sample_weight(sample_weight, validated.n_samples)
        n_positive = int(np.count_nonzero(weight))
        if _is_int(self.n_clusters) and n_positive < self.n_clusters:
            raise ValueError(
                f"n_samples={n_positive} should be >= n_clusters={self.n_clusters}."
            )
        embedding, Z = featurize_fit(
            featurizer, validated, database, weight, self.n_components
        )
        rows = weight > 0
        kmeans = self._kmeans().fit(Z[rows], sample_weight=weight[rows])
        self.featurizer_ = featurizer
        self._embedding = embedding
        self._kmeans_ = kmeans
        self.cluster_centers_ = kmeans.cluster_centers_
        self.labels_ = kmeans.predict(Z)
        self.inertia_ = float(kmeans.inertia_)
        self.n_iter_ = int(kmeans.n_iter_)
        self._n_features_out = int(kmeans.cluster_centers_.shape[0])
        self.embedding_feature_names_ = embedding.output_names
        if embedding.components is None:
            self.__dict__.pop("explained_variance_ratio_", None)
        else:
            self.explained_variance_ratio_ = embedding.explained_variance_ratio
        self.expressions_ = featurizer.expressions_
        self.schema_ = featurizer.schema_
        self.visibility_ = featurizer.visibility_
        self.n_features_in_ = featurizer.n_features_in_
        if hasattr(featurizer, "feature_names_in_"):
            self.feature_names_in_ = featurizer.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return Z

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> Self:
        """Compute the clusters.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), default=None
            Weight of every row in the standardization and in k-means. A row
            of weight zero learns nothing, as if it were not in ``X``, but
            still gets a label.

        Returns
        -------
        self : RelationalKMeans
            Fitted estimator.
        """
        self._fit(X, sample_weight)
        return self

    def fit_transform(
        self, X: Any, y: Any = None, sample_weight: Any = None
    ) -> np.ndarray:
        """Fit, then return the distances of every row to every center.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights (see :meth:`fit`).

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters)
            Euclidean distance to each center in the embedding space.
        """
        Z = self._fit(X, sample_weight)
        return self._kmeans_.transform(Z)  # type: ignore[no-any-return]

    def _embed(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "cluster_centers_")
        return featurize(self.featurizer_, self._embedding, X)

    def predict(self, X: Any) -> np.ndarray:
        """Closest center of every row of ``X``.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster index of every row.
        """
        Z = self._embed(X)
        return self._kmeans_.predict(Z)  # type: ignore[no-any-return]

    def transform(self, X: Any) -> np.ndarray:
        """Distances of every row of ``X`` to every center.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters)
            Euclidean distance to each center in the embedding space.
        """
        Z = self._embed(X)
        return self._kmeans_.transform(Z)  # type: ignore[no-any-return]

    def score(self, X: Any, y: Any = None, sample_weight: Any = None) -> float:
        """Opposite of the inertia of ``X`` with the fitted centers.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        score : float
            Minus the weighted sum of squared distances to the closest center.
        """
        Z = self._embed(X)
        weight = (
            None
            if sample_weight is None
            else check_sample_weight(sample_weight, Z.shape[0])
        )
        return float(self._kmeans_.score(Z, sample_weight=weight))
