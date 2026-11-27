"""Random forests of relational decision trees.

The forest evaluates and bins every candidate expression once for the whole
training population (``TrainingData``) and grows each tree on bootstrap
weights over that shared, read-only data. Bootstrapping is over rows of ``X``,
never over rows of related tables: a tree sees every visible related row of
the samples it draws.
"""

import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import check_random_state
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from sklink._base import RelationalMixin
from sklink.database import Database
from sklink.expressions import Expression
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.tree._builder import GrowParams, RelationalTree, grow_tree
from sklink.tree._classes import (
    BaseRelationalTree,
    _check_target,
    _is_int,
    _is_real,
    evaluate_expressions,
    regression_stats,
)
from sklink.tree._data import TrainingData
from sklink.utils.validation import ValidatedX

__all__ = ["RelationalRandomForestClassifier", "RelationalRandomForestRegressor"]

_MAX_INT = np.iinfo(np.int32).max
_TREE_PARAMS = (
    "database",
    "entity",
    "key",
    "time",
    "criterion",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "min_weight_fraction_leaf",
    "max_features",
    "max_leaf_nodes",
    "min_impurity_decrease",
    "max_relationship_depth",
    "primitives",
    "max_conditions",
    "max_bins",
    "max_condition_bins",
    "max_categories",
    "allow_reverse_paths",
    "handle_unknown_entity",
)


class BaseRelationalForest(RelationalMixin, BaseEstimator):  # type: ignore[misc]
    """Shared logic of the relational forests; not part of the public API."""

    _tree_class: type[BaseRelationalTree] = RelationalDecisionTreeRegressor
    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | str | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.oob_score = oob_score
        self.max_relationship_depth = max_relationship_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.target_tags.multi_output = False
        return tags

    # ------------------------------------------------------------ params
    def _check_forest_params(self, n_samples: int) -> int:
        """Validate forest parameters; return the bootstrap sample size."""
        if not _is_int(self.n_estimators) or self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be an integer >= 1, got {self.n_estimators!r}."
            )
        if self.oob_score and not self.bootstrap:
            raise ValueError("Out of bag estimation only available if bootstrap=True")
        max_samples: Any = self.max_samples
        if max_samples is None:
            return n_samples
        if not self.bootstrap:
            raise ValueError(
                "`max_sample` cannot be set if `bootstrap=False`. Either switch to "
                "`bootstrap=True` or set `max_sample=None`."
            )
        if _is_int(max_samples):
            if not int(max_samples) >= 1:
                raise ValueError(f"max_samples must be >= 1, got {max_samples!r}.")
            return min(int(max_samples), n_samples)
        if _is_real(max_samples) and 0.0 < float(max_samples) <= 1.0:
            return max(round(n_samples * float(max_samples)), 1)
        raise ValueError(
            "max_samples must be None, an int >= 1 or a float in (0, 1], got "
            f"{max_samples!r}."
        )

    def _template(self, random_state: Any = None) -> BaseRelationalTree:
        params = {name: getattr(self, name) for name in _TREE_PARAMS}
        return self._tree_class(**params, random_state=random_state)

    # --------------------------------------------------------------- fit
    def _fit_forest(
        self,
        X: Any,
        y: Any,
        sample_weight: Any,
        make_stats: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None, float]],
        class_weight: Any = None,
    ) -> Self:
        template = self._template()
        validated, database, data = template._prepare(X)
        n = validated.n_samples
        n_bootstrap = self._check_forest_params(n)
        self._copy_validation_state(template)
        weight = template._check_sample_weight(sample_weight, n)
        y_checked = self._check_y(y, n)
        # Criterion channels of every sample at unit weight, shared by all trees.
        unit_stats, labels, offset = make_stats(y_checked)
        template._n_candidate_groups = len(data.base) + sum(
            1 + len(f.aggs) for f in data.families
        )
        rng = check_random_state(self.random_state)
        seeds = rng.randint(_MAX_INT, size=self.n_estimators)
        jobs = []
        samples_per_tree = []
        for seed in seeds:
            counts = self._bootstrap_counts(int(seed), n, n_bootstrap)
            samples_per_tree.append(np.flatnonzero(counts > 0))
            tree_weight = weight * counts
            if class_weight == "balanced_subsample":
                indices = np.repeat(np.arange(n), counts.astype(np.int64))
                tree_weight = tree_weight * compute_sample_weight(
                    "balanced", y_checked, indices=indices
                )
            elif class_weight is not None:
                tree_weight = tree_weight * compute_sample_weight(
                    class_weight, y_checked
                )
            params = template._grow_params(n, tree_weight, unit_stats.shape[1])
            jobs.append((int(seed), tree_weight, params))
        # Trees are grown in worker processes by default: the growth loop runs
        # many small NumPy operations that hold the GIL, so threads do not
        # scale. Workers receive only the training data (large arrays are
        # memory-mapped by joblib), never the database.
        grown = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
            delayed(_grow_raw)(data, unit_stats, labels, w, params, seed)
            for seed, w, params in jobs
        )
        trees = []
        for (seed, _, _), (structure, expressions) in zip(jobs, grown, strict=True):
            tree = self._template(seed)
            _copy_state(template, tree)
            structure.value += offset
            tree.tree_ = structure
            tree.expressions_ = tuple(expressions)
            tree._set_fitted_state(validated, database, data)
            trees.append(tree)
        self.estimators_ = trees
        self.estimators_samples_ = samples_per_tree
        self._finish_fit(validated, database, data)
        if self.oob_score:
            self._compute_oob(validated, database, y_checked, samples_per_tree)
        return self

    def _bootstrap_counts(self, seed: int, n: int, n_bootstrap: int) -> np.ndarray:
        if not self.bootstrap:
            return np.ones(n)
        state = np.random.RandomState(seed)
        indices = state.randint(0, n, n_bootstrap)
        return np.bincount(indices, minlength=n).astype(np.float64)

    def _copy_validation_state(self, template: BaseRelationalTree) -> None:
        self.n_features_in_ = template.n_features_in_
        if hasattr(template, "feature_names_in_"):
            self.feature_names_in_ = template.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self._sample_kinds = template._sample_kinds
        self._sample_categories = template._sample_categories

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        return _check_target(y, n, numeric=True)

    def _finish_fit(
        self, validated: ValidatedX, database: Database | None, data: TrainingData
    ) -> None:
        names: dict[str, int] = {}
        expressions: list[Expression] = []
        categories: dict[str, np.ndarray] = {}
        for tree in self.estimators_:
            for expression in tree.expressions_:
                if expression.name not in names:
                    names[expression.name] = len(expressions)
                    expressions.append(expression)
            categories.update(tree.categories_)
        self.expressions_ = tuple(expressions)
        self.categories_ = categories
        self._columns = [
            np.asarray([names[e.name] for e in tree.expressions_], dtype=np.int64)
            for tree in self.estimators_
        ]
        self.visibility_ = self.estimators_[0].visibility_
        self.schema_ = (
            self._schema_used(database, expressions) if database is not None else None
        )
        self.n_outputs_ = 1
        grown = [t for t in self.estimators_ if t.tree_.node_count > 1]
        if grown:
            importances = np.mean([t.feature_importances_ for t in grown], axis=0)
            total = importances.sum()
            self.feature_importances_ = (
                importances / total if total > 0 else importances
            )
        else:
            self.feature_importances_ = np.zeros(self.n_features_in_)
        totals: dict[str, float] = {}
        for tree in grown:
            for name, value in tree.expression_importances_.items():
                totals[name] = totals.get(name, 0.0) + value
        scale = sum(totals.values())
        self.expression_importances_ = {
            name: (value / scale if scale > 0 else 0.0)
            for name, value in sorted(totals.items(), key=lambda t: -t[1])
        }

    # ----------------------------------------------------------- predict
    def _values(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        validated, database = self._validate_X(X, reset=False)
        return self._values_validated(validated, database)

    def _values_validated(
        self, validated: ValidatedX, database: Database | None
    ) -> np.ndarray:
        return evaluate_expressions(
            self, validated, database, self.expressions_, self.categories_
        )

    def _tree_outputs(self, values: np.ndarray) -> list[np.ndarray]:
        """Leaf values of every tree for every sample, shape (n, n_values)."""

        def one(tree: BaseRelationalTree, columns: np.ndarray) -> np.ndarray:
            leaves = tree.tree_.apply(values[:, columns])
            return tree.tree_.value[leaves, 0, :]

        return [
            one(t, c) for t, c in zip(self.estimators_, self._columns, strict=True)
        ]

    def apply(self, X: Any) -> npt.NDArray[np.int64]:
        """Leaf index of every sample in every tree.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples, n_estimators)
            Leaf of each sample in each tree.
        """
        values = self._values(X)
        return np.column_stack(
            [
                t.tree_.apply(values[:, c])
                for t, c in zip(self.estimators_, self._columns, strict=True)
            ]
        )

    def _mean_output(self, values: np.ndarray) -> np.ndarray:
        outputs = self._tree_outputs(values)
        return np.mean(outputs, axis=0)

    def _compute_oob(
        self,
        validated: ValidatedX,
        database: Database | None,
        y: np.ndarray,
        samples_per_tree: list[np.ndarray],
    ) -> None:
        values = self._values_validated(validated, database)
        n = validated.n_samples
        total: np.ndarray | None = None
        n_pred = np.zeros(n)
        for tree, columns, inside in zip(
            self.estimators_, self._columns, samples_per_tree, strict=True
        ):
            oob = np.ones(n, dtype=bool)
            oob[inside] = False
            if not oob.any():
                continue
            leaves = tree.tree_.apply(values[oob][:, columns])
            out = tree.tree_.value[leaves, 0, :]
            if total is None:
                total = np.zeros((n, out.shape[1]))
            total[oob] += out
            n_pred[oob] += 1
        if total is None or np.any(n_pred == 0):
            warnings.warn(
                "Some inputs do not have OOB scores. This probably means too few "
                "trees were used to compute any reliable OOB estimates.",
                UserWarning,
                stacklevel=3,
            )
        if total is None:
            total = np.zeros((n, self._n_values()))
        decision = total / np.maximum(n_pred, 1)[:, None]
        self._set_oob(y, decision)

    def _n_values(self) -> int:
        return 1

    def _set_oob(self, y: np.ndarray, decision: np.ndarray) -> None:
        prediction = decision[:, 0]
        self.oob_prediction_ = prediction
        scorer = self.oob_score if callable(self.oob_score) else r2_score
        self.oob_score_ = float(scorer(y, prediction))


def _grow_raw(
    data: TrainingData,
    unit_stats: np.ndarray,
    labels: np.ndarray | None,
    weight: np.ndarray,
    params: GrowParams,
    seed: int,
) -> tuple[RelationalTree, list[Expression]]:
    """Grow one tree structure of a forest (runs in a worker)."""
    stats = unit_stats * weight[:, None]
    return grow_tree(data, stats, labels, params, np.random.RandomState(seed))


def _copy_state(template: BaseRelationalTree, tree: BaseRelationalTree) -> None:
    """Give a forest tree the validation state of the template tree."""
    tree.n_features_in_ = template.n_features_in_
    if hasattr(template, "feature_names_in_"):
        tree.feature_names_in_ = template.feature_names_in_
    tree._sample_kinds = template._sample_kinds
    tree._sample_categories = template._sample_categories
    for attribute in ("classes_", "n_classes_"):
        if hasattr(template, attribute):
            setattr(tree, attribute, getattr(template, attribute))


class RelationalRandomForestClassifier(ClassifierMixin, BaseRelationalForest):  # type: ignore[misc]
    """Random forest of relational decision tree classifiers.

    Each tree is a :class:`~sklink.tree.RelationalDecisionTreeClassifier`
    grown on a bootstrap sample of the rows of ``X``; the forest averages
    their class probabilities. Candidate expressions are evaluated and binned
    once for the whole forest and shared by all trees. With ``database=None``
    it is a standard random forest on the columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard forest on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    n_estimators : int, default=100
        Number of trees.
    criterion : {"gini", "entropy", "log_loss"}, default="gini"
        Impurity measure.
    max_depth : int, default=None
        Maximum depth of each tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Number of candidate groups tried at each node (see the tree).
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    bootstrap : bool, default=True
        Draw a bootstrap sample of the rows of ``X`` for each tree.
    max_samples : int or float, default=None
        Size of each bootstrap sample (all rows when ``None``).
    oob_score : bool or callable, default=False
        Score the forest on the rows each tree did not draw. A callable is
        called as ``score(y_true, y_pred)``.
    class_weight : dict, "balanced", "balanced_subsample" or None, default=None
        Weights of the classes; ``"balanced_subsample"`` recomputes them for
        each bootstrap sample.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=1
        Conditions learned inside an aggregate: 0, 1 or 2.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in conditions.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    n_jobs : int, default=None
        Trees grown in parallel threads. Results do not depend on it.
    random_state : int, RandomState or None, default=None
        Controls bootstrapping and the sampling of ``max_features``.
    verbose : int, default=0
        Verbosity of the parallel loop.

    Attributes
    ----------
    estimators_ : list of RelationalDecisionTreeClassifier
        Fitted trees.
    estimators_samples_ : list of ndarray
        Rows of ``X`` drawn by each tree.
    classes_ : ndarray of shape (n_classes,)
        Class labels.
    n_classes_ : int
        Number of classes.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Mean impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name, summed over trees.
    oob_score_ : float
        Out-of-bag accuracy (or the given score); only with ``oob_score``.
    oob_decision_function_ : ndarray of shape (n_samples, n_classes)
        Out-of-bag class probabilities; only with ``oob_score``.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> from sklink.ensemble import RelationalRandomForestClassifier
    >>> db, X, y = make_relational_classification(
    ...     300, signal="conditional", random_state=0
    ... )
    >>> forest = RelationalRandomForestClassifier(
    ...     db, entity="customers", key="customer_id", n_estimators=10,
    ...     max_conditions=2, random_state=0,
    ... ).fit(X, y)
    >>> forest.predict_proba(X).shape
    (300, 2)
    """

    _tree_class = RelationalDecisionTreeClassifier
    _classification = True

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = "sqrt",
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        class_weight: dict[Any, float]
        | Literal["balanced", "balanced_subsample"]
        | None = None,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            max_samples=max_samples,
            oob_score=oob_score,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
        self.class_weight = class_weight

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        out = _check_target(y, n)
        check_classification_targets(out)
        self.classes_, codes = np.unique(out, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self._codes = codes.astype(np.int64)
        return out

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Class labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        self : RelationalRandomForestClassifier
            Fitted estimator.
        """
        if self.class_weight not in (None, "balanced", "balanced_subsample") and not (
            isinstance(self.class_weight, dict)
        ):
            raise ValueError(
                "class_weight must be None, a dict, 'balanced' or "
                f"'balanced_subsample', got {self.class_weight!r}."
            )

        def make_stats(
            y_checked: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray | None, float]:
            n = len(y_checked)
            stats = np.zeros((n, self.n_classes_))
            stats[np.arange(n), self._codes] = 1.0
            return stats, self._codes, 0.0

        return self._fit_forest(X, y, sample_weight, make_stats, self.class_weight)

    def _n_values(self) -> int:
        return int(self.n_classes_)

    def _set_oob(self, y: np.ndarray, decision: np.ndarray) -> None:
        self.oob_decision_function_ = decision
        prediction = self.classes_[np.argmax(decision, axis=1)]
        scorer = self.oob_score if callable(self.oob_score) else accuracy_score
        self.oob_score_ = float(scorer(y, prediction))

    def predict_proba(self, X: Any) -> np.ndarray:
        """Mean class probabilities of the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Columns in the order of ``classes_``.
        """
        return self._mean_output(self._values(X))

    def predict_log_proba(self, X: Any) -> np.ndarray:
        """Logarithm of :meth:`predict_proba`.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Columns in the order of ``classes_``.
        """
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        """Class with the highest mean probability.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted labels.
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class RelationalRandomForestRegressor(RegressorMixin, BaseRelationalForest):  # type: ignore[misc]
    """Random forest of relational decision tree regressors.

    Same parameters as :class:`RelationalRandomForestClassifier` without
    ``class_weight``; ``criterion`` is ``"squared_error"`` and ``max_features``
    defaults to ``1.0``, as in scikit-learn.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard forest on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    n_estimators : int, default=100
        Number of trees.
    criterion : {"squared_error"}, default="squared_error"
        Impurity measure.
    max_depth : int, default=None
        Maximum depth of each tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
        Number of candidate groups tried at each node.
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    bootstrap : bool, default=True
        Draw a bootstrap sample of the rows of ``X`` for each tree.
    max_samples : int or float, default=None
        Size of each bootstrap sample.
    oob_score : bool or callable, default=False
        Score the forest (R², or the given score) on the rows each tree did
        not draw.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=1
        Conditions learned inside an aggregate: 0, 1 or 2.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in conditions.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    n_jobs : int, default=None
        Trees grown in parallel threads. Results do not depend on it.
    random_state : int, RandomState or None, default=None
        Controls bootstrapping and the sampling of ``max_features``.
    verbose : int, default=0
        Verbosity of the parallel loop.

    Attributes
    ----------
    estimators_ : list of RelationalDecisionTreeRegressor
        Fitted trees.
    estimators_samples_ : list of ndarray
        Rows of ``X`` drawn by each tree.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Mean impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name, summed over trees.
    oob_score_ : float
        Out-of-bag R² (or the given score); only with ``oob_score``.
    oob_prediction_ : ndarray of shape (n_samples,)
        Out-of-bag predictions; only with ``oob_score``.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.
    """

    _tree_class = RelationalDecisionTreeRegressor
    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        n_estimators: int = 100,
        criterion: Literal["squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        max_samples: int | float | None = None,
        oob_score: bool | Callable[..., float] = False,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            max_samples=max_samples,
            oob_score=oob_score,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Target values.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        self : RelationalRandomForestRegressor
            Fitted estimator.
        """

        def make_stats(
            y_checked: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray | None, float]:
            stats, offset = regression_stats(y_checked, np.ones(len(y_checked)))
            return stats, None, offset

        return self._fit_forest(X, y, sample_weight, make_stats)

    def predict(self, X: Any) -> np.ndarray:
        """Mean prediction of the trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values.
        """
        return self._mean_output(self._values(X))[:, 0]
