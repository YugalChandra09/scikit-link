"""Relational featurizer: one flat feature matrix per population table."""

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from sklink._base import RelationalMixin, encode_labels
from sklink._config import get_config
from sklink.database import Database
from sklink.engine import Visibility
from sklink.expressions import Expression, SampleFeature
from sklink.utils.validation import ValidatedX

__all__ = ["RelationalFeaturizer"]


def _parse_window(value: str | dt.timedelta) -> dt.timedelta:
    if isinstance(value, dt.timedelta):
        return value
    if isinstance(value, str) and value[:-1].replace(".", "", 1).isdigit():
        size = {"d": 86_400, "D": 86_400, "h": 3_600, "m": 60, "s": 1}.get(value[-1])
        if size is not None:
            return dt.timedelta(seconds=float(value[:-1]) * size)
    raise ValueError(
        f"Windows are timedeltas or strings like '30d' or '12h', got {value!r}."
    )


class RelationalFeaturizer(RelationalMixin, TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Turn a population table into a flat matrix of relational features.

    Each output column is an expression evaluated on the database for every
    row of ``X``, such as ``mean(orders.amount)`` or
    ``count(orders[type == 'express'])``. The catalog of expressions depends on
    the schema and the hyperparameters, and on the data only through category
    vocabularies learned in ``fit`` from rows reachable from the training
    samples. Use it in a :class:`~sklearn.pipeline.Pipeline` in front of any
    tabular estimator.

    Time is optional: without ``time`` every related row is used; with
    ``time``, rows of tables with a time column are used only if they happened
    before the sample's cutoff.

    Parameters
    ----------
    database : Database or None, default=None
        Relational data. ``None`` makes the transformer return ``X`` unchanged
        (flat mode).
    entity : str, default=None
        Table of ``database`` the samples belong to.
    key : str, int or sequence, default=None
        Column(s) of ``X`` with the entity key, by name or position. ``None``
        uses the columns named like the entity's primary key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample. ``None`` is static mode.
    max_relationship_depth : int, default=3
        Maximum number of relationships followed from the entity table.
    primitives : "default" or list of str, default="default"
        Aggregations to apply. ``"default"`` picks them from each column's type.
    conditional : bool, default=False
        Also aggregate numeric columns over the rows of each frequent category,
        such as ``mean(orders.amount[type == 'express'])``.
    max_categories : int, default=10
        Number of most frequent categories per categorical column that get their
        own ``count`` and ``proportion`` features.
    max_features : int, default=None
        Raise an error if the catalog has more expressions than this.
    windows : list of str or timedelta, default=None
        Temporal mode only: also aggregate over these windows before the cutoff.
    include, exclude : list of str, default=None
        Glob patterns over canonical names, table names or relationship names.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    passthrough : bool, default=True
        Keep the columns of ``X`` other than ``key`` and ``time`` as features.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys of ``X`` missing from the entity table.
    feature_names : {"canonical", "safe"}, default="canonical"
        Output names: canonical expression names, or short stable aliases.
    n_jobs : int, default=None
        Reserved for parallel evaluation; results never depend on it.

    Attributes
    ----------
    expressions_ : tuple of Expression
        Expression of every output column.
    categories_ : dict of str to ndarray
        Vocabulary of every categorical output column.
    categorical_features_ : ndarray of bool
        Mask of categorical output columns (integer codes).
    schema_ : Schema
        Part of the schema the transformer reads.
    visibility_ : Visibility
        Visibility policy used in ``fit``.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of str
        Column names of ``X``, when it has them.
    n_features_out_ : int
        Number of output columns.

    Examples
    --------
    >>> import numpy as np
    >>> from sklink import Database
    >>> from sklink.feature_extraction import RelationalFeaturizer
    >>> db = Database(
    ...     {
    ...         "customers": {"customer_id": np.array([1, 2])},
    ...         "orders": {
    ...             "order_id": np.array([10, 11, 12]),
    ...             "customer_id": np.array([1, 1, 2]),
    ...             "amount": np.array([5.0, 7.0, 3.0]),
    ...         },
    ...     },
    ...     primary_keys={"customers": "customer_id", "orders": "order_id"},
    ...     relationships=[("orders.customer_id", "customers.customer_id")],
    ... )
    >>> feat = RelationalFeaturizer(db, entity="customers", key=0)
    >>> X = np.array([[1], [2], [1]])
    >>> feat.fit_transform(X)[:, :3]
    array([[2., 1., 7.],
           [1., 1., 3.],
           [2., 1., 7.]])
    >>> list(feat.get_feature_names_out()[:3])
    ['count(orders)', 'exists(orders)', 'max(orders.amount)']
    """

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        max_relationship_depth: int = 3,
        primitives: Literal["default"] | Sequence[str] = "default",
        conditional: bool = False,
        max_categories: int = 10,
        max_features: int | None = None,
        windows: Sequence[str | dt.timedelta] | None = None,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        allow_reverse_paths: bool = False,
        passthrough: bool = True,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        feature_names: Literal["canonical", "safe"] = "canonical",
        n_jobs: int | None = None,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.max_relationship_depth = max_relationship_depth
        self.primitives = primitives
        self.conditional = conditional
        self.max_categories = max_categories
        self.max_features = max_features
        self.windows = windows
        self.include = include
        self.exclude = exclude
        self.allow_reverse_paths = allow_reverse_paths
        self.passthrough = passthrough
        self.handle_unknown_entity = handle_unknown_entity
        self.feature_names = feature_names
        self.n_jobs = n_jobs

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.transformer_tags.preserves_dtype = []
        tags.target_tags.required = False
        return tags

    # ------------------------------------------------------------------ fit
    def _check_params(self) -> None:
        if (
            not isinstance(self.max_relationship_depth, int | np.integer)
            or self.max_relationship_depth < 0
        ):
            raise ValueError(
                "max_relationship_depth must be an integer >= 0, got "
                f"{self.max_relationship_depth!r}."
            )
        if (
            not isinstance(self.max_categories, int | np.integer)
            or self.max_categories < 0
        ):
            raise ValueError(
                f"max_categories must be an integer >= 0, got {self.max_categories!r}."
            )
        if self.max_features is not None and (
            not isinstance(self.max_features, int | np.integer) or self.max_features < 1
        ):
            raise ValueError(
                "max_features must be None or an integer >= 1, got "
                f"{self.max_features!r}."
            )
        if self.feature_names not in {"canonical", "safe"}:
            raise ValueError(
                "feature_names must be 'canonical' or 'safe', got "
                f"{self.feature_names!r}."
            )
        if self.windows is not None and self.time is None:
            raise ValueError("windows need temporal mode: set time=... as well.")

    def fit(self, X: Any, y: Any = None) -> Self:
        """Learn the catalog of expressions and the category vocabularies.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : None
            Ignored.

        Returns
        -------
        self : RelationalFeaturizer
            Fitted transformer.
        """
        self._check_params()
        validated, database = self._validate_X(X, reset=True)
        self._fit_sample_features(validated)
        sample: list[Expression] = (
            [SampleFeature(n) for n in validated.feature_names]
            if (self.passthrough or database is None)
            else []
        )
        if database is None:
            self.expressions_ = tuple(sample)
            self.categories_ = {n: v for n, v in self._sample_categories.items()}
            self.categorical_features_ = np.asarray(
                [k == "categorical" for k in self._sample_kinds], dtype=bool
            )
            self.visibility_ = Visibility()
            self.schema_ = None
            self.n_features_out_ = len(self.expressions_)
            return self
        self._warn_visibility(database)
        assert self.entity is not None
        sample_names = {e.name for e in sample}
        with self._open(database) as session:
            resolved = self._resolve(session, validated)
            windows = [_parse_window(w) for w in self.windows] if self.windows else None
            catalog = self._build_catalog(
                session,
                database,
                resolved,
                max_relationship_depth=int(self.max_relationship_depth),
                primitives=self.primitives,
                max_categories=int(self.max_categories),
                category_primitives=("count", "proportion"),
                conditional=bool(self.conditional),
                windows=windows,
            )
            catalog = self._filter_catalog(
                catalog, self.entity, self.include, self.exclude
            )
            for expression in catalog:
                if expression.name in sample_names:
                    from sklink.exceptions import SchemaError

                    raise SchemaError(
                        f"Column {expression.name!r} of X has the same name as a "
                        f"column of {self.entity!r}; rename one of them."
                    )
            if not catalog and not sample:
                raise ValueError(
                    f"No feature can be generated for entity {self.entity!r}: no "
                    "columns and no reachable tables. Check max_relationship_depth "
                    "and exclude."
                )
            if self.max_features is not None and len(catalog) > self.max_features:
                raise ValueError(
                    f"The catalog has {len(catalog)} expressions, more than "
                    f"max_features={self.max_features}. Reduce "
                    "max_relationship_depth or max_categories, or narrow it with "
                    "include/exclude."
                )
            values, masks, cats = session.evaluate_groups(
                catalog, resolved, self._visibility()
            )
        types = self._output_types(database, catalog)
        categories = dict(self._sample_categories)
        for expression, kind in zip(catalog, types, strict=True):
            if kind == "categorical":
                codes = values[expression.name]
                db_labels = cats[expression.name]
                present = np.unique(codes[~masks[expression.name]]).astype(np.int64)
                categories[expression.name] = (
                    np.sort(db_labels[present]) if present.size else db_labels[:0]
                )
        self.expressions_ = tuple(sample + list(catalog))
        self.categories_ = categories
        self.categorical_features_ = np.asarray(
            [k == "categorical" for k in self._sample_kinds if self.passthrough]
            + [t == "categorical" for t in types],
            dtype=bool,
        )
        self.visibility_ = self._visibility()
        self.schema_ = self._schema_used(database, catalog)
        self.n_features_out_ = len(self.expressions_)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X: Any) -> np.ndarray:
        """Evaluate the learned expressions for every row of ``X``.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_out : ndarray of shape (n_samples, n_features_out_)
            Features as ``float64``; ``NaN`` for missing values. Categorical
            columns hold codes into ``categories_``.
        """
        check_is_fitted(self, "expressions_")
        validated, database = self._validate_X(X, reset=False)
        return self._transform_validated(validated, database)

    def _transform_validated(
        self, validated: ValidatedX, database: Database | None
    ) -> np.ndarray:
        out = np.empty((validated.n_samples, len(self.expressions_)))
        sample_matrix, _ = self._sample_matrix(validated)
        n_sample = sum(isinstance(e, SampleFeature) for e in self.expressions_)
        if n_sample:
            out[:, :n_sample] = sample_matrix
        relational = [e for e in self.expressions_ if not isinstance(e, SampleFeature)]
        if not relational:
            return out
        assert database is not None
        chunk = get_config()["chunk_rows"]
        with self._open(database) as session:
            resolved = self._resolve(session, validated)
            values, masks, cats = session.evaluate_groups(
                relational, resolved, self.visibility_
            )
        index = resolved.sample_to_group
        for j, expression in enumerate(relational, start=n_sample):
            name = expression.name
            column = values[name]
            if name in self.categories_ and name in cats:
                column = _remap(column, masks[name], cats[name], self.categories_[name])
            for start in range(0, len(index), chunk):
                stop = start + chunk
                out[start:stop, j] = column[index[start:stop]]
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Names of the output columns.

        Parameters
        ----------
        input_features : array-like of str, default=None
            Ignored; names come from the learned expressions.

        Returns
        -------
        names : ndarray of str
            Canonical expression names, or ``f{n}_{hash}`` aliases with
            ``feature_names="safe"``.
        """
        check_is_fitted(self, "expressions_")
        names = [e.name for e in self.expressions_]
        if self.feature_names == "safe":
            import hashlib

            names = [
                f"f{i}_{hashlib.blake2b(n.encode(), digest_size=4).hexdigest()}"
                for i, n in enumerate(names)
            ]
        return np.asarray(names, dtype=object)

    @property
    def expressions(self) -> tuple[Expression, ...]:
        """Alias of ``expressions_`` for introspection tools."""
        check_is_fitted(self, "expressions_")
        return self.expressions_


def _remap(
    codes: np.ndarray, missing: np.ndarray, db_labels: np.ndarray, learned: np.ndarray
) -> np.ndarray:
    """Translate database category codes into the learned vocabulary."""
    remap = encode_labels(db_labels, np.zeros(len(db_labels), dtype=bool), learned)
    out = np.full(len(codes), np.nan)
    present = ~missing
    out[present] = remap[codes[present].astype(np.int64)]
    return out
