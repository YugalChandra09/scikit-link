"""Fit scikit-learn transformers on the tables of a database, without leakage."""

import copy
import threading
from collections.abc import Callable, Sequence
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from scipy import sparse
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags
from sklearn.utils.metadata_routing import (
    MetadataRouter,
    MethodMapping,
    process_routing,
)
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from sklink._base import VersionedStateMixin
from sklink.database import Database, DetachedDatabase, Schema, TableSchema
from sklink.database._columns import read_table
from sklink.engine import Population, ResolvedPopulation, Visibility, get_backend
from sklink.exceptions import SchemaError
from sklink.utils.validation import check_relational_X

__all__ = ["TransformedTablesEstimator"]

_OWN_PARAMS = ("estimator", "transformers")
# Set on the relational estimator that receives X by set_params; database is
# set on every database parameter inside the estimator.
_RELATIONAL = ("entity", "key", "time", "allow_reverse_paths", "handle_unknown_entity")
_RESERVED = (*_OWN_PARAMS, "database", *_RELATIONAL)
# Methods whose metadata is routed to the same method of the estimator.
_ROUTED = (
    "fit",
    "fit_transform",
    "fit_predict",
    "predict",
    "predict_proba",
    "score",
    "transform",
)


def _delegates(method: str) -> Any:
    """Check that the wrapped estimator has ``method``, for :func:`available_if`."""

    def check(self: "TransformedTablesEstimator") -> bool:
        target = getattr(self, "estimator_", self.estimator)
        getattr(target, method)
        return True

    return check


def _if_delegates[F: Callable[..., Any]](method: str) -> Callable[[F], F]:
    """Make a method available only when the wrapped estimator has ``method``."""
    return cast("Callable[[F], F]", available_if(_delegates(method)))


class TransformedTablesEstimator(
    MetaEstimatorMixin,  # type: ignore[misc]
    VersionedStateMixin,
    BaseEstimator,  # type: ignore[misc]
):
    """Fit scikit-learn transformers on tables of the database, then an estimator.

    Each transformer replaces the columns of one table of the ``database`` of
    ``estimator``, for example to embed a text column with TF-IDF and truncated
    SVD, scale amounts or bin a numeric column, before ``estimator`` reads the
    table. In ``fit``, a transformer learns only from the rows of its table that
    the training samples can reach through the relationships: the same rows
    that the relational estimators read for them, at any depth, and in
    temporal mode only the rows visible at their cutoffs. It then transforms
    the whole table, so that ``predict`` and ``transform`` read the rows of
    new samples with what was learned in ``fit``. Inside a cross-validation,
    each fold learns its own statistics, as with a transformer of ``X`` in a
    :class:`~sklearn.pipeline.Pipeline`.

    The transformer of a table receives the columns of the table that are
    not keys, not the time column, not ``id`` columns and not excluded from
    features, in the order of the table: a pandas ``DataFrame``, a Polars one
    if pandas is not installed, and a NumPy array without either, whose
    columns a :class:`~sklearn.compose.ColumnTransformer` then selects by
    position. The keys, the time column, the ``id`` and the excluded columns
    are kept unchanged; the transformer's output columns replace all the
    others, so a :class:`~sklearn.compose.ColumnTransformer` with
    ``remainder="passthrough"`` keeps the columns it does not transform. Pass
    ``verbose_feature_names_out=False`` to keep their names: expressions are
    named after the columns, as in ``mean(orders.amount)``. An output that is
    an array takes its column names from ``get_feature_names_out``, given the
    input column names. Output columns are typed like the columns of a new
    :class:`~sklink.Database`, and keep the ``column_types`` declared for a
    column of the same name. The output must be dense, with one row per row
    of the table, and must not reuse the name of a kept column.

    Parameters
    ----------
    estimator : estimator
        A relational estimator, a :class:`~sklearn.pipeline.Pipeline` or a
        meta-estimator that holds one or several of them. Every ``database``
        parameter inside it is the same :class:`~sklink.Database`, which the
        transformed database replaces. The rows reachable from the samples
        are found with the entity, key and time of the relational estimator
        that receives ``X``: ``estimator`` itself, the first step of a
        pipeline, or the estimator a meta-estimator wraps.
    transformers : list of (str, transformer) tuples, default=()
        Table name and unfitted scikit-learn transformer. Parameters of a
        transformer are set and tuned as ``<table>__<parameter>``, those of
        the estimator as ``estimator__<parameter>``. With no transformers, or
        without a database (flat mode), the estimator is fitted unchanged.

    Attributes
    ----------
    estimator_ : estimator
        The fitted estimator, which reads the transformed database.
    transformers_ : dict of str to transformer
        The fitted transformer of each table.
    schema_ : Schema or None
        Part of the schema of the original database that the fitted model
        needs: the transformed tables in full and what the estimator reads
        of the others. :func:`sklink.rebind` checks a new database against it.
    classes_ : ndarray
        Labels of a classifier.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of str
        Column names of ``X``, when it has them.

    See Also
    --------
    sklearn.compose.TransformedTargetRegressor : Transform the target.

    Notes
    -----
    The relational configuration of the wrapped model reads through: the
    attributes ``database``, ``entity``, ``key`` and ``time`` are those of the
    relational estimator that receives ``X``, and :meth:`set_params` accepts
    ``database`` (set on every parameter inside the estimator that holds a
    database, or on that of the estimator that receives ``X`` if none does),
    ``entity``, ``key``, ``time``, ``allow_reverse_paths`` and
    ``handle_unknown_entity`` for it. They are not parameters of this
    class, so :meth:`get_params` and :func:`~sklearn.base.clone` do not list
    them.

    Fitting builds a new database with the transformed tables, in which only
    the output columns of the transformers take new memory: the other tables
    and the kept columns share their data with the original database. After
    :func:`sklink.rebind` to another database, the first call to ``predict``
    or ``transform`` transforms its tables with the fitted transformers,
    without fitting them again, and the model keeps the result for the next
    calls. Each transformer receives the columns it
    was fitted on, in the same order, even if the new table has more columns
    or orders them differently. A copy, a pickled and loaded model, or
    :meth:`set_output` transforms the tables again on first use.

    Examples
    --------
    The transformer of ``orders`` receives its columns other than keys,
    ``type`` and ``amount``; position 1, which also works without pandas,
    selects ``amount``.

    >>> from sklearn.compose import ColumnTransformer
    >>> from sklearn.preprocessing import KBinsDiscretizer
    >>> from sklink.compose import TransformedTablesEstimator
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> discretize = KBinsDiscretizer(3, encode="ordinal", strategy="uniform")
    >>> bins = ColumnTransformer(
    ...     [("amount", discretize, [1])],
    ...     remainder="passthrough",
    ...     verbose_feature_names_out=False,
    ... )
    >>> model = TransformedTablesEstimator(
    ...     RelationalDecisionTreeClassifier(
    ...         shop.database, entity="customers", key=0, max_depth=2
    ...     ),
    ...     transformers=[("orders", bins)],
    ... ).fit(shop.X, shop.y)
    >>> model.predict(shop.X[:3]).shape
    (3,)
    """

    def __init__(
        self,
        estimator: Any = None,
        *,
        transformers: Sequence[tuple[str, Any]] = (),
    ) -> None:
        self.estimator = estimator
        self.transformers = transformers

    # ------------------------------------------------------------- params
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get the parameters, with those of the estimator and the transformers.

        Parameters
        ----------
        deep : bool, default=True
            Also return ``estimator__<name>``, ``<table>`` and
            ``<table>__<name>`` for the estimator and each transformer.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        params: dict[str, Any] = super().get_params(deep=False)
        if not deep:
            return params
        if hasattr(self.estimator, "get_params"):
            for name, value in self.estimator.get_params(deep=True).items():
                params[f"estimator__{name}"] = value
        for table, transformer in _pairs(self.transformers):
            if table in _RESERVED:
                continue
            params[table] = transformer
            if hasattr(transformer, "get_params"):
                for name, value in transformer.get_params(deep=True).items():
                    params[f"{table}__{name}"] = value
        return params

    def set_params(self, **params: Any) -> Self:
        """Set parameters, including a whole transformer as ``<table>``.

        Parameters
        ----------
        **params : dict
            Parameter names, as :meth:`get_params` returns them, and values.

        Returns
        -------
        self : TransformedTablesEstimator
            The estimator.
        """
        # The new estimator and transformers first: what follows applies to them.
        if "estimator" in params:
            self.estimator = params.pop("estimator")
        if "transformers" in params:
            self.transformers = params.pop("transformers")
        if "database" in params:
            database = params.pop("database")
            # The parameters that hold a database now; a step without one,
            # such as a flat model after a featurizer, stays without.
            targets = list(_database_params(self.estimator)) or [
                f"{_receiver(self.estimator)[1]}database"
            ]
            self.estimator.set_params(**dict.fromkeys(targets, database))
        forwarded = {name: params.pop(name) for name in _RELATIONAL if name in params}
        if forwarded:
            receiver, prefix = _receiver(self.estimator)
            if receiver is None:
                raise ValueError(
                    f"Parameters {sorted(forwarded)} belong to a relational "
                    "estimator, and the estimator holds none that receives X."
                )
            self.estimator.set_params(
                **{prefix + name: value for name, value in forwarded.items()}
            )
        tables = [table for table, _ in _pairs(self.transformers)]
        own = self.get_params(deep=False)
        for name in params:
            head = name.split("__", 1)[0]
            if head not in own and head not in tables:
                raise ValueError(
                    f"Invalid parameter {name!r} for TransformedTablesEstimator: "
                    f"table {head!r} has no transformer. Add ({head!r}, "
                    "transformer) to transformers to transform it; tables with "
                    f"a transformer: {tables}."
                )
        replaced = {name: params.pop(name) for name in list(params) if name in tables}
        if replaced:
            self.transformers = [
                (table, replaced.get(table, transformer))
                for table, transformer in _pairs(self.transformers)
            ]
        super().set_params(**params)
        return self

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        if self.estimator is None:
            return tags
        inner = get_tags(self.estimator)
        tags.estimator_type = inner.estimator_type
        tags.classifier_tags = inner.classifier_tags
        tags.regressor_tags = inner.regressor_tags
        tags.transformer_tags = inner.transformer_tags
        tags.target_tags = inner.target_tags
        tags.input_tags = inner.input_tags
        tags.non_deterministic = inner.non_deterministic
        return tags

    def get_metadata_routing(self) -> MetadataRouter:
        """Route metadata such as ``sample_weight`` to the estimator.

        Returns
        -------
        routing : MetadataRouter
            Routing of ``fit``, ``predict``, ``score`` and the other methods
            that take metadata to the same method of ``estimator``.
            Transformers of tables receive no metadata.
        """
        mapping = MethodMapping()
        for method in _ROUTED:
            mapping.add(caller=method, callee=method)
        return MetadataRouter(owner=self).add(
            estimator=self.estimator, method_mapping=mapping
        )

    # ---------------------------------------------------------------- fit
    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> Self:
        """Fit the transformers on the reachable rows, then the estimator.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table, as the estimator expects it.
        y : array-like of shape (n_samples,), default=None
            Target, passed to the estimator.
        **fit_params : dict
            Passed to the estimator's ``fit``, or routed to it when metadata
            routing is enabled.

        Returns
        -------
        self : TransformedTablesEstimator
            Fitted estimator.
        """
        self._fit("fit", X, y, fit_params)
        return self

    def _fit(self, method: str, X: Any, y: Any, params: dict[str, Any]) -> Any:
        """Fit the transformers, then call ``method`` of the estimator."""
        if self.estimator is None:
            raise ValueError("estimator is required.")
        pairs = _check_transformers(self.transformers)
        paths = _database_params(self.estimator)
        handles = {id(v): v for v in paths.values()}
        if len(handles) > 1:
            raise ValueError(
                "Every database parameter inside the estimator must be the same "
                f"Database; got {len(handles)} different ones in "
                f"{sorted(paths)}."
            )
        if any(isinstance(v, DetachedDatabase) for v in handles.values()):
            raise ValueError(
                "The estimator holds a detached database; fit it with a Database."
            )
        routed = _route(self, method, params)
        estimator = clone(self.estimator)
        transformers: dict[str, Any] = {}
        columns: dict[str, list[str]] = {}
        if not paths:
            # Flat mode (DATA-07): without a database there are no tables.
            result = getattr(estimator, method)(X, y, **routed)
            self.estimator_ = estimator
            self.transformers_ = transformers
            self.schema_ = None
            self._columns = columns
            self._derived = ""
            self._rebound = _Rebound()
            return result
        database = next(iter(handles.values()))
        assert isinstance(database, Database)
        for table, _ in pairs:
            database.schema.table(table)
        if pairs:
            resolved, visibility = _population(self.estimator, X, database)
            reachable = _reachable_rows(database, resolved, visibility)
            for table, transformer in pairs:
                columns[table] = _input_columns(database, table)
                if not reachable[table].any():
                    when = " before their cutoffs" if visibility.time else ""
                    raise ValueError(
                        f"No row of table {table!r} is reachable from the "
                        f"training samples{when}, so its transformer has "
                        "nothing to learn from. Remove the table from "
                        "transformers, or train on samples that reach it."
                    )
                fitted = clone(transformer)
                frame = _input_frame(database, table, columns[table])
                try:
                    fitted.fit(_take(frame, reachable[table]))
                except Exception as error:
                    error.add_note(f"Raised by the transformer of table {table!r}.")
                    raise
                transformers[table] = fitted
        derived = _transform_tables(database, transformers, columns)
        estimator.set_params(**dict.fromkeys(paths, derived))
        result = getattr(estimator, method)(X, y, **routed)
        self.estimator_ = estimator
        self.transformers_ = transformers
        self.schema_ = _raw_schema(database, self.estimator_, set(transformers))
        self._columns = columns
        self._derived = derived.fingerprint
        self._rebound = _Rebound()
        return result

    # ------------------------------------------------------------ predict
    def _fitted_estimator(self) -> Any:
        """Return the fitted estimator, bound to the transformed database.

        After :func:`sklink.rebind`, the estimator holds the new database
        itself: its tables are transformed with the fitted transformers, once
        per database, and the model keeps the result.
        """
        check_is_fitted(self, "estimator_")
        paths = _database_params(self.estimator_)
        if not paths:
            return self.estimator_
        current = next(iter(paths.values()))
        if isinstance(current, DetachedDatabase) or (
            current.fingerprint == self._derived
        ):
            return self.estimator_

        def bind() -> Any:
            derived = _transform_tables(current, self.transformers_, self._columns)
            return copy.deepcopy(self.estimator_, {id(current): derived})

        return self._rebound.get(current.fingerprint, bind)

    @_if_delegates("predict")
    def predict(self, X: Any, **params: Any) -> Any:
        """Predict with the estimator on the transformed database.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        **params : dict
            Passed to the estimator's ``predict``, or routed to it when
            metadata routing is enabled.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The estimator's predictions.
        """
        routed = _route(self, "predict", params)
        return self._fitted_estimator().predict(X, **routed)

    @_if_delegates("predict_proba")
    def predict_proba(self, X: Any, **params: Any) -> Any:
        """Class probabilities of the estimator on the transformed database.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        **params : dict
            Passed to the estimator's ``predict_proba``, or routed to it when
            metadata routing is enabled.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            The estimator's probabilities, columns in the order of ``classes_``.
        """
        routed = _route(self, "predict_proba", params)
        return self._fitted_estimator().predict_proba(X, **routed)

    @_if_delegates("predict_log_proba")
    def predict_log_proba(self, X: Any) -> Any:
        """Log of the class probabilities of the estimator.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            The estimator's log-probabilities.
        """
        return self._fitted_estimator().predict_log_proba(X)

    @_if_delegates("decision_function")
    def decision_function(self, X: Any) -> Any:
        """Decision function of the estimator on the transformed database.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.

        Returns
        -------
        scores : ndarray
            The estimator's decision function.
        """
        return self._fitted_estimator().decision_function(X)

    @_if_delegates("score_samples")
    def score_samples(self, X: Any) -> Any:
        """Sample scores of the estimator, such as an anomaly score.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            The estimator's scores.
        """
        return self._fitted_estimator().score_samples(X)

    @_if_delegates("transform")
    def transform(self, X: Any, **params: Any) -> Any:
        """Transform with the estimator, such as a featurizer, on the new tables.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        **params : dict
            Passed to the estimator's ``transform``, or routed to it when
            metadata routing is enabled.

        Returns
        -------
        X_out : ndarray or DataFrame
            The estimator's output.
        """
        routed = _route(self, "transform", params)
        return self._fitted_estimator().transform(X, **routed)

    @_if_delegates("fit_transform")
    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        """Fit the transformers, then the estimator with its ``fit_transform``.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        y : array-like of shape (n_samples,), default=None
            Target, passed to the estimator.
        **fit_params : dict
            Passed to the estimator's ``fit_transform``, or routed to it when
            metadata routing is enabled.

        Returns
        -------
        X_out : ndarray or DataFrame
            The estimator's output for ``X``.
        """
        return self._fit("fit_transform", X, y, fit_params)

    @_if_delegates("fit_predict")
    def fit_predict(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        """Fit the transformers, then the estimator with its ``fit_predict``.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        y : array-like of shape (n_samples,), default=None
            Target, passed to the estimator.
        **fit_params : dict
            Passed to the estimator's ``fit_predict``, or routed to it when
            metadata routing is enabled.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            The estimator's labels of ``X``, such as clusters.
        """
        return self._fit("fit_predict", X, y, fit_params)

    @_if_delegates("score")
    def score(self, X: Any, y: Any = None, **params: Any) -> float:
        """Score of the estimator on the transformed database.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table.
        y : array-like of shape (n_samples,), default=None
            True values.
        **params : dict
            Passed to the estimator's ``score``, such as ``sample_weight``,
            or routed to it when metadata routing is enabled.

        Returns
        -------
        score : float
            The estimator's score.
        """
        routed = _route(self, "score", params)
        return float(self._fitted_estimator().score(X, y, **routed))

    @_if_delegates("get_feature_names_out")
    def get_feature_names_out(self, input_features: Any = None) -> Any:
        """Output names of the estimator, such as a featurizer.

        Parameters
        ----------
        input_features : array-like of str, default=None
            Passed to the estimator.

        Returns
        -------
        names : ndarray of str
            The estimator's output names.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.get_feature_names_out(input_features)

    @_if_delegates("set_output")
    def set_output(self, *, transform: str | None = None) -> Self:
        """Set the output container of the estimator's ``transform``.

        Parameters
        ----------
        transform : {"default", "pandas", "polars"}, default=None
            Passed to the estimator's ``set_output``.

        Returns
        -------
        self : TransformedTablesEstimator
            The estimator.
        """
        self.estimator.set_output(transform=transform)
        if hasattr(self, "estimator_"):
            self.estimator_.set_output(transform=transform)
            # The estimator bound to rebound tables is a copy: make it again.
            self._rebound = _Rebound()
        return self

    @property
    def classes_(self) -> Any:
        """Labels of the fitted classifier."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.classes_

    @property
    def n_features_in_(self) -> int:
        """Number of columns of ``X`` seen in ``fit``."""
        try:
            check_is_fitted(self, "estimator_")
        except Exception as error:
            raise AttributeError(
                f"{type(self).__name__} has no n_features_in_ before fit."
            ) from error
        return int(self.estimator_.n_features_in_)

    @property
    def feature_names_in_(self) -> Any:
        """Column names of ``X`` seen in ``fit``, when it had them."""
        try:
            check_is_fitted(self, "estimator_")
        except Exception as error:
            raise AttributeError(
                f"{type(self).__name__} has no feature_names_in_ before fit."
            ) from error
        return self.estimator_.feature_names_in_

    # The relational configuration, read from the estimator that receives X,
    # so that sklink.utils.estimator_checks and users can treat this
    # meta-estimator like the relational estimator it wraps.
    @property
    def database(self) -> Any:
        """The database inside the estimator, or ``None`` in flat mode."""
        paths = _database_params(self.estimator)
        return next(iter(paths.values()), None)

    @property
    def entity(self) -> Any:
        """``entity`` of the relational estimator that receives ``X``."""
        return _relational_param(self.estimator, "entity")

    @property
    def key(self) -> Any:
        """``key`` of the relational estimator that receives ``X``."""
        return _relational_param(self.estimator, "key")

    @property
    def time(self) -> Any:
        """``time`` of the relational estimator that receives ``X``."""
        return _relational_param(self.estimator, "time")

    # Seen by sklink.rebind: schema_ covers the fitted estimator, whose own
    # schema names the transformed columns.
    _sklink_owns_schema = True


class _Rebound:
    """The fitted estimator bound to the transformed tables of a rebound database.

    It belongs to one model and is never copied: a copy, a pickled model or a
    detached one starts empty and transforms the tables again on first use.
    The lock makes concurrent first predictions transform the tables once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entry: tuple[str, Any] | None = None

    def get(self, fingerprint: str, bind: Callable[[], Any]) -> Any:
        """Return the estimator bound to the database ``fingerprint``."""
        with self._lock:
            if self._entry is None or self._entry[0] != fingerprint:
                self._entry = (fingerprint, bind())
            return self._entry[1]

    def __copy__(self) -> "_Rebound":
        return _Rebound()

    def __deepcopy__(self, memo: dict[int, Any]) -> "_Rebound":
        return _Rebound()

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Rebound, ())


# ---------------------------------------------------------------- helpers
def _pairs(transformers: Any) -> list[tuple[Any, Any]]:
    """Return the (table, transformer) pairs, or none if they are malformed."""
    try:
        return [(table, transformer) for table, transformer in transformers]
    except (TypeError, ValueError):
        return []


def _relational_param(estimator: Any, name: str) -> Any:
    receiver, _ = _receiver(estimator)
    return None if receiver is None else getattr(receiver, name, None)


def _check_transformers(transformers: Any) -> list[tuple[str, Any]]:
    try:
        pairs = [(table, transformer) for table, transformer in transformers]
    except (TypeError, ValueError):
        raise TypeError(
            "transformers must be a list of (table, transformer) tuples."
        ) from None
    tables = [table for table, _ in pairs]
    for table, transformer in pairs:
        if not isinstance(table, str):
            raise TypeError(f"Table names in transformers must be str, got {table!r}.")
        if table in _RESERVED or "__" in table:
            raise ValueError(
                f"A table to transform cannot be named {table!r}: it would clash "
                "with the parameters of TransformedTablesEstimator. Rename the "
                f"table in the Database; names in {list(_RESERVED)} and names "
                "with '__' are reserved."
            )
        if not (hasattr(transformer, "fit") and hasattr(transformer, "transform")):
            raise TypeError(
                f"The transformer of table {table!r} must have fit and transform; "
                f"got {type(transformer).__name__}."
            )
    duplicated = sorted({t for t in tables if tables.count(t) > 1})
    if duplicated:
        raise ValueError(f"Tables {duplicated} have more than one transformer.")
    return pairs


def _database_params(estimator: Any) -> dict[str, Database | DetachedDatabase]:
    """Return every ``database`` parameter inside ``estimator``, by path."""
    if not hasattr(estimator, "get_params"):
        return {}
    return {
        name: value
        for name, value in estimator.get_params(deep=True).items()
        if (name == "database" or name.endswith("__database"))
        and isinstance(value, Database | DetachedDatabase)
    }


def _route(owner: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
    import sklearn

    if not sklearn.get_config()["enable_metadata_routing"]:
        return params
    return dict(process_routing(owner, method, **params).estimator[method])


def _receiver(estimator: Any) -> tuple[Any, str]:
    """Return the relational estimator that receives ``X`` as given, and its prefix.

    The prefix is the path of its parameters inside ``estimator``, such as
    ``"tree__"`` for the step ``tree`` of a pipeline; ``(None, "")`` if
    there is none.
    """
    current, prefix = estimator, ""
    while True:
        if isinstance(current, Pipeline):
            steps = [
                (name, step)
                for name, step in current.steps
                if step not in (None, "passthrough")
            ]
            if not steps:
                return None, ""
            name, current = steps[0]
            prefix += f"{name}__"
        elif not hasattr(current, "get_params"):
            return None, ""
        elif "database" in current.get_params(deep=False):
            return current, prefix
        elif "estimator" in current.get_params(deep=False):
            current = current.estimator
            prefix += "estimator__"
        else:
            return None, ""


def _population(
    estimator: Any, X: Any, database: Database
) -> tuple[ResolvedPopulation, Visibility]:
    """Resolve the samples of ``X`` to entity rows and cutoffs."""
    receiver, _ = _receiver(estimator)
    if receiver is None or getattr(receiver, "entity", None) is None:
        raise ValueError(
            "The transformers learn from the rows that the samples of X reach, "
            "found with the entity and key of the relational estimator that "
            "receives X. Make it the estimator itself, the first step of a "
            "pipeline or the estimator of a meta-estimator."
        )
    probe = clone(receiver)
    validated = check_relational_X(
        probe,
        X,
        reset=True,
        database=database,
        entity=receiver.entity,
        key=receiver.key,
        time=receiver.time,
    )
    assert validated.keys is not None
    assert validated.key_missing is not None
    visibility = receiver._visibility()
    with get_backend().open(database, n_threads=1) as session:
        resolved = session.resolve_population(
            receiver.entity,
            Population(validated.keys, validated.key_missing, validated.cutoff),
            visibility,
        )
    return resolved, visibility


def _visible(
    database: Database,
    table: str,
    rows: np.ndarray,
    cut: np.ndarray,
    visibility: Visibility,
) -> npt.NDArray[np.bool_] | None:
    """Return which rows are visible at their cutoffs, as the engine filters."""
    if not visibility.time:
        return None
    column = database.schema.table(table).time_column
    if column is None:
        return None
    data = database._column(table, column)
    times = data.values[rows]
    ok = times <= cut if visibility.include_cutoff else times < cut
    return ok & ~data.missing[rows]  # type: ignore[no-any-return]


# A state of the walk in _reachable_rows: (phase, table, hop that arrived
# there), the hop being (relationship, direction). It tells which
# relationship cannot be walked straight back.
type _State = tuple[str, str, tuple[str, str] | None]


def _reachable_rows(
    database: Database, resolved: ResolvedPopulation, visibility: Visibility
) -> dict[str, npt.NDArray[np.bool_]]:
    """Return the rows of every table that the samples reach.

    A row is reached as the relational estimators reach it, at any depth:
    down one-to-many relationships, then only up many-to-one ones, never back
    into the entity table and never straight back along the relationship
    just followed, and in temporal mode only when visible at the cutoff of a
    sample that reaches it. ``allow_reverse_paths`` lifts the first two rules,
    not the last two. Each row keeps the latest cutoff among those samples,
    which is the one that shows the most rows further on.
    """
    schema = database.schema
    entity = resolved.entity
    unseen = np.iinfo(np.int64).min
    free = bool(visibility.allow_reverse_paths)
    groups = np.flatnonzero(resolved.group_row >= 0)
    rows = resolved.group_row[groups].astype(np.int64)
    if visibility.time:
        assert resolved.group_cutoff is not None
        cut = resolved.group_cutoff[groups].astype(np.int64)
    else:
        cut = np.full(len(rows), np.iinfo(np.int64).max, dtype=np.int64)
    keep = _visible(database, entity, rows, cut, visibility)
    if keep is not None:
        rows, cut = rows[keep], cut[keep]
    start: _State = ("down", entity, None)
    best: dict[_State, np.ndarray] = {
        start: np.full(database.n_rows(entity), unseen, dtype=np.int64)
    }
    np.maximum.at(best[start], rows, cut)
    pending = [start]
    while pending:
        state = pending.pop()
        phase, table, arrived = state
        values = best[state]
        rows = np.flatnonzero(values > unseen)
        cut = values[rows]
        moves: list[tuple[_State, np.ndarray, np.ndarray]] = []
        if phase == "down":
            for rel in schema.children_of(table):
                if arrived == (rel.key, "to_one"):
                    continue
                offsets, order = database._children_index(rel.key)
                counts = offsets[rows + 1] - offsets[rows]
                first = np.repeat(np.cumsum(counts) - counts, counts)
                within = np.arange(int(counts.sum()), dtype=np.int64) - first
                children = order[np.repeat(offsets[rows], counts) + within]
                moves.append(
                    (
                        ("down", rel.child_table, (rel.key, "to_many")),
                        children,
                        np.repeat(cut, counts),
                    )
                )
        for rel in schema.parents_of(table):
            if arrived == (rel.key, "to_many"):
                continue
            parents = database._parent_index(rel.key)[rows]
            linked = parents >= 0
            moves.append(
                (
                    ("down" if free else "up", rel.parent_table, (rel.key, "to_one")),
                    parents[linked],
                    cut[linked],
                )
            )
        for target_state, target_rows, target_cut in moves:
            target = target_state[1]
            if target == entity and not free:
                continue
            keep = _visible(database, target, target_rows, target_cut, visibility)
            if keep is not None:
                target_rows, target_cut = target_rows[keep], target_cut[keep]
            current = best.get(target_state)
            if current is None:
                current = np.full(database.n_rows(target), unseen, dtype=np.int64)
            updated = current.copy()
            np.maximum.at(updated, target_rows, target_cut)
            if not np.array_equal(updated, current):
                best[target_state] = updated
                if target_state not in pending:
                    pending.append(target_state)
    reached = {t: np.zeros(database.n_rows(t), dtype=bool) for t in schema.table_names}
    for (_, table, _), values in best.items():
        reached[table] |= values > unseen
    return reached


def _kept_columns(database: Database, table: str) -> list[str]:
    """Return the columns of ``table`` kept unchanged: keys, time, ids, excluded."""
    schema = database.schema
    info = schema.table(table)
    kept = set(info.primary_key or ())
    for rel in schema.relationships:
        if rel.child_table == table:
            kept.update(rel.child_columns)
        if rel.parent_table == table:
            kept.update(rel.parent_columns)
    if info.time_column is not None:
        kept.add(info.time_column)
    kept.update(info.excluded)
    kept.update(c.name for c in info.columns if c.semantic_type == "id")
    return [c for c in info.column_names if c in kept]


def _input_columns(database: Database, table: str) -> list[str]:
    """Return the columns of ``table`` that its transformer receives."""
    kept = set(_kept_columns(database, table))
    columns = [c for c in database.schema.table(table).column_names if c not in kept]
    if not columns:
        raise SchemaError(
            f"Table {table!r} has no columns to transform: all of them are keys, "
            "the time column, ids or excluded."
        )
    return columns


def _input_frame(database: Database, table: str, columns: list[str]) -> Any:
    """Return ``columns`` of ``table``, which its transformer receives.

    A pandas data frame, or a Polars one without pandas. Without either, a
    two-dimensional NumPy array (``float64`` when every column is numeric).
    """
    import importlib.util

    for library in ("pandas", "polars"):
        if importlib.util.find_spec(library) is not None:
            frame = database.table(table, output=library)
            return frame[columns] if library == "pandas" else frame.select(columns)
    data = database.table(table, output="numpy")
    arrays = [data[c] for c in columns]
    if all(a.dtype.kind in "biuf" for a in arrays):
        return np.column_stack([a.astype(np.float64) for a in arrays])
    out = np.empty((database.n_rows(table), len(columns)), dtype=object)
    for j, values in enumerate(arrays):
        out[:, j] = values
    return out


def _take(frame: Any, mask: np.ndarray) -> Any:
    if hasattr(frame, "iloc"):
        return frame.iloc[np.flatnonzero(mask)]
    if isinstance(frame, np.ndarray):
        return frame[mask]
    return frame.filter(mask)


def _output_columns(
    table: str, transformer: Any, out: Any, n_rows: int, inputs: list[str] | None
) -> Any:
    """Return the output of a table's transformer as columns for a Database."""
    if sparse.issparse(out):
        raise TypeError(
            f"The transformer of table {table!r} returned a sparse matrix, and "
            "tables hold dense columns. Use sparse_output=False, or reduce it "
            "with TruncatedSVD first."
        )
    if np.shape(out)[1:2] == (0,):
        raise ValueError(
            f"The transformer of table {table!r} returned no columns. Keep the "
            "columns it does not transform, with remainder='passthrough' in a "
            "ColumnTransformer, or remove the table from transformers."
        )
    if hasattr(out, "columns"):
        columns = read_table(out, table)
    else:
        values = np.asarray(out)
        if values.ndim != 2:
            raise ValueError(
                f"The transformer of table {table!r} returned an array with "
                f"{values.ndim} dimensions; it must return one row per row."
            )
        try:
            # Fitted on an array, the transformer knows the inputs as x0, x1...
            names = [str(n) for n in transformer.get_feature_names_out(inputs)]
        except AttributeError:
            raise TypeError(
                f"The transformer of table {table!r} returned an array and has "
                "no get_feature_names_out: its columns need names. Call "
                "set_output(transform='pandas') on it."
            ) from None
        columns = read_table(
            {name: values[:, j] for j, name in enumerate(names)}, table
        )
    lengths = {len(c.values) for c in columns.values()}
    if lengths != {n_rows}:
        raise ValueError(
            f"The transformer of table {table!r} returned {sorted(lengths)[0]} "
            f"rows for {n_rows} rows of the table."
        )
    return columns


def _transform_tables(
    database: Database, transformers: dict[str, Any], columns: dict[str, list[str]]
) -> Database:
    """Return ``database`` with each table in ``transformers`` transformed.

    Each transformer receives the ``columns`` it was fitted on. Columns of
    the table that are neither kept nor among them, which a database bound
    later may add, are dropped: the fitted estimator never read them.
    """
    if not transformers:
        return database
    replaced = {}
    keep = {}
    for table, transformer in transformers.items():
        kept = _kept_columns(database, table)
        inputs = columns[table]
        frame = _input_frame(database, table, inputs)
        try:
            transformed = transformer.transform(frame)
        except Exception as error:
            error.add_note(f"Raised by the transformer of table {table!r}.")
            raise
        out = _output_columns(
            table,
            transformer,
            transformed,
            database.n_rows(table),
            inputs if isinstance(frame, np.ndarray) else None,
        )
        clash = sorted(set(kept) & set(out))
        if clash:
            raise SchemaError(
                f"The transformer of table {table!r} outputs columns {clash}, "
                "which are kept unchanged as keys, ids, time or excluded columns."
            )
        replaced[table] = out
        keep[table] = kept
    return database._with_columns(replaced, keep)


def _raw_schema(database: Database, estimator: Any, transformed: set[str]) -> Schema:
    """Return what the fitted model needs of the original database."""
    from sklink.database._binding import _schemas_used

    used: list[Schema] = []
    _schemas_used(estimator, used, set())
    tables: dict[str, TableSchema] = {}
    relationships = {}
    for schema in used:
        for name in schema.table_names:
            if name in transformed:
                tables[name] = database.schema.table(name)
                continue
            table = schema.table(name)
            previous = tables.get(name)
            if previous is not None:
                known = set(previous.column_names)
                table = TableSchema(
                    name=name,
                    columns=previous.columns
                    + tuple(c for c in table.columns if c.name not in known),
                    primary_key=previous.primary_key,
                    time_column=previous.time_column or table.time_column,
                    excluded=previous.excluded | table.excluded,
                )
            tables[name] = table
        for rel in schema.relationships:
            relationships[rel.key] = rel
    for name in transformed:
        tables.setdefault(name, database.schema.table(name))
    return Schema(tables.values(), relationships.values())
