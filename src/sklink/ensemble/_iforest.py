"""Isolation forest on relational features of multi-table data."""

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted

from sklink._base import VersionedStateMixin
from sklink.cluster._common import (
    check_sample_weight,
    featurize,
    featurize_fit,
    featurizer_params,
)
from sklink.database import Database
from sklink.feature_extraction import RelationalFeaturizer

__all__ = ["RelationalIsolationForest"]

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


class RelationalIsolationForest(OutlierMixin, VersionedStateMixin, BaseEstimator):  # type: ignore[misc]
    """Isolation forest that finds unusual entities from their related rows.

    Each sample (a row of ``X``) is described by the relational features of
    :class:`~sklink.feature_extraction.RelationalFeaturizer`, such as
    ``count(orders)``, ``max(orders.amount)`` or
    ``proportion(orders[type == 'express'])``, and by the other columns of
    ``X``. Categorical features become one indicator per category and
    missing values take the training mean; then
    :class:`sklearn.ensemble.IsolationForest` isolates the samples with
    random splits. A sample that few splits isolate, such as a customer with
    many more orders, or much larger ones, than the others, is an outlier.
    With ``database=None`` it is an isolation forest on the columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` uses the columns of ``X`` alone.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
        With a cutoff, a sample is described only by rows before it.
    n_estimators : int, default=100
        Number of isolation trees.
    max_samples : "auto", int or float, default="auto"
        Samples drawn to grow each tree: ``"auto"`` is ``min(256, n_samples)``,
        an int that many and a float that fraction (see
        :class:`sklearn.ensemble.IsolationForest`).
    contamination : "auto" or float, default="auto"
        Expected share of outliers, which sets the threshold of ``predict``.
        ``"auto"`` uses the threshold of the original paper.
    max_features : int or float, default=1.0
        Features drawn to grow each tree, an int or a fraction of the
        standardized features.
    bootstrap : bool, default=False
        Draw the samples of each tree with replacement.
    n_jobs : int, default=None
        Trees grown in parallel (see :class:`sklearn.ensemble.IsolationForest`).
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
        columns correlated with the unconditioned ones, and the trees, which
        split on features drawn at random, then isolate samples mostly along
        those few correlated directions.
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
        Controls the samples and splits of every tree.

    Attributes
    ----------
    isolation_forest_ : IsolationForest
        Fitted forest on the embedding, whose columns are named by
        ``embedding_feature_names_``.
    offset_ : float
        Offset that turns ``score_samples`` into ``decision_function``.
    featurizer_ : RelationalFeaturizer
        Fitted featurizer that describes the samples.
    embedding_feature_names_ : ndarray of str
        Names of the columns the forest splits: a featurizer column, or
        ``"name == label"`` for the indicator of a category.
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
    sklink.cluster.RelationalKMeans : Groups of similar entities, on the same
        features.

    Notes
    -----
    The forest is invariant to the scale of each feature, so the
    standardization of the features does not change it; it only places
    missing values at the training mean. A table with many columns gives
    the trees more features to split on: narrow them with ``include`` or
    ``exclude``.

    References
    ----------
    F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation forest", *IEEE
    International Conference on Data Mining*, 2008.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.ensemble import RelationalIsolationForest
    >>> shop = load_shop()
    >>> model = RelationalIsolationForest(
    ...     shop.database, entity="customers", key=0, random_state=0
    ... ).fit(shop.X)
    >>> model.predict(shop.X).shape
    (24,)
    """

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        max_samples: Literal["auto"] | int | float = "auto",
        contamination: Literal["auto"] | float = "auto",
        max_features: int | float = 1.0,
        bootstrap: bool = False,
        n_jobs: int | None = None,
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
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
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
        return tags

    def _forest(self) -> IsolationForest:
        return IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> Self:
        """Grow the isolation trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,), default=None
            Weight of every row in the standardization and, as in
            :class:`sklearn.ensemble.IsolationForest`, the probability that a
            tree draws the row. Without ``bootstrap``, a tree that draws every
            row (such as with ``max_samples="auto"`` and at most 256 rows of
            positive weight) ignores the weights, and ``contamination``
            counts rows, not weights. A row of weight zero learns nothing, as if it were
            not in ``X``.

        Returns
        -------
        self : RelationalIsolationForest
            Fitted estimator.
        """
        featurizer = RelationalFeaturizer(
            **featurizer_params(self, _FEATURIZER_PARAMS), passthrough=True
        )
        featurizer._check_params()
        validated, database = featurizer._validate_X(X, reset=True)
        weight = check_sample_weight(sample_weight, validated.n_samples)
        embedding, Z = featurize_fit(featurizer, validated, database, weight, None)
        rows = weight > 0
        forest = self._forest().fit(Z[rows], sample_weight=weight[rows])
        self.featurizer_ = featurizer
        self._embedding = embedding
        self.isolation_forest_ = forest
        self.offset_ = float(forest.offset_)
        self.embedding_feature_names_ = embedding.output_names
        self.expressions_ = featurizer.expressions_
        self.schema_ = featurizer.schema_
        self.visibility_ = featurizer.visibility_
        self.n_features_in_ = featurizer.n_features_in_
        if hasattr(featurizer, "feature_names_in_"):
            self.feature_names_in_ = featurizer.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def _embed(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "isolation_forest_")
        return featurize(self.featurizer_, self._embedding, X)

    def score_samples(self, X: Any) -> np.ndarray:
        """Anomaly score of every row of ``X``: the lower, the more abnormal.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Opposite of the anomaly score of the original paper.
        """
        Z = self._embed(X)
        return self.isolation_forest_.score_samples(Z)  # type: ignore[no-any-return]

    def decision_function(self, X: Any) -> np.ndarray:
        """Score of every row of ``X`` shifted by ``offset_``: negative for outliers.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            ``score_samples(X) - offset_``.
        """
        return self.score_samples(X) - self.offset_

    def predict(self, X: Any) -> np.ndarray:
        """Whether every row of ``X`` is an inlier (1) or an outlier (-1).

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            ``-1`` where ``decision_function`` is negative, ``1`` elsewhere.
        """
        return np.where(self.decision_function(X) < 0, -1, 1)
