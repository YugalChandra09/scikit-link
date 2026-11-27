"""Relational decision tree estimators."""

import numbers
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
import scipy.sparse
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
)

from sklink._base import RelationalMixin, encode_labels
from sklink.database import Database
from sklink.engine import Visibility
from sklink.expressions import Expression, SampleFeature
from sklink.tree._builder import GrowParams, grow_tree
from sklink.tree._criteria import CRITERIA
from sklink.tree._data import TrainingData, build_training_data
from sklink.utils.validation import ValidatedX

__all__ = ["RelationalDecisionTreeClassifier", "RelationalDecisionTreeRegressor"]

_MAX_CONDITIONS = 2


class BaseRelationalTree(RelationalMixin, BaseEstimator):  # type: ignore[misc]
    """Shared fit and predict logic of the relational trees.

    Not part of the public API; use the classifier or the regressor.
    """

    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | str | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.max_relationship_depth = max_relationship_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.random_state = random_state

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.target_tags.multi_output = False
        return tags

    # ------------------------------------------------------------ params
    def _check_tree_params(self) -> None:
        criteria = (
            ("gini", "entropy", "log_loss")
            if self._classification
            else ("squared_error",)
        )
        if self.criterion not in criteria:
            raise ValueError(
                f"criterion must be one of {list(criteria)}, got {self.criterion!r}."
            )
        _check_int(self.max_depth, "max_depth", 1, allow_none=True)
        _check_count_or_fraction(self.min_samples_split, "min_samples_split", minimum=2)
        _check_count_or_fraction(self.min_samples_leaf, "min_samples_leaf", minimum=1)
        if not _is_real(self.min_weight_fraction_leaf) or not (
            0.0 <= self.min_weight_fraction_leaf <= 0.5
        ):
            raise ValueError(
                "min_weight_fraction_leaf must be in [0, 0.5], got "
                f"{self.min_weight_fraction_leaf!r}."
            )
        _check_int(self.max_leaf_nodes, "max_leaf_nodes", 2, allow_none=True)
        if not _is_real(self.min_impurity_decrease) or self.min_impurity_decrease < 0:
            raise ValueError(
                "min_impurity_decrease must be >= 0, got "
                f"{self.min_impurity_decrease!r}."
            )
        _check_int(self.max_relationship_depth, "max_relationship_depth", 0)
        _check_int(self.max_conditions, "max_conditions", 0)
        if self.max_conditions > _MAX_CONDITIONS:
            raise ValueError(
                f"max_conditions={self.max_conditions} is not supported: version 0.1 "
                "learns at "
                f"most {_MAX_CONDITIONS} conditions per aggregate."
            )
        _check_int(self.max_bins, "max_bins", 2)
        _check_int(self.max_condition_bins, "max_condition_bins", 2)
        _check_int(self.max_categories, "max_categories", 1)
        mf: Any = self.max_features
        if mf is not None and not (
            mf in {"sqrt", "log2"}
            or (_is_int(mf) and int(mf) >= 1)
            or (_is_real(mf) and not _is_int(mf) and 0.0 < float(mf) <= 1.0)
        ):
            raise ValueError(
                "max_features must be None, 'sqrt', 'log2', an int >= 1 or a float "
                "in (0, 1], "
                f"got {mf!r}."
            )

    # --------------------------------------------------------------- fit
    def _prepare(self, X: Any) -> tuple[ValidatedX, Database | None, TrainingData]:
        """Validate ``X`` and compute the training data shared by all trees."""
        self._check_tree_params()
        validated, database = self._validate_X(X, reset=True)
        self._fit_sample_features(validated)
        if database is None:
            data = build_training_data(
                self,
                validated,
                None,
                None,
                None,
                max_relationship_depth=0,
                primitives=self.primitives,
                max_bins=int(self.max_bins),
                max_condition_bins=int(self.max_condition_bins),
                max_categories=int(self.max_categories),
                max_conditions=0,
            )
        else:
            self._warn_visibility(database)
            with self._open(database) as session:
                resolved = self._resolve(session, validated)
                data = build_training_data(
                    self,
                    validated,
                    database,
                    session,
                    resolved,
                    max_relationship_depth=int(self.max_relationship_depth),
                    primitives=self.primitives,
                    max_bins=int(self.max_bins),
                    max_condition_bins=int(self.max_condition_bins),
                    max_categories=int(self.max_categories),
                    max_conditions=int(self.max_conditions),
                )
        if not data.base and not data.families:
            raise ValueError(
                "No candidate question is available: X has no feature columns and no "
                "table "
                "is reachable from the entity. Check max_relationship_depth."
            )
        return validated, database, data

    def _check_sample_weight(
        self, sample_weight: Any, n_samples: int
    ) -> npt.NDArray[np.float64]:
        if sample_weight is None:
            return np.ones(n_samples)
        weight = np.asarray(sample_weight, dtype=np.float64)
        if weight.ndim == 0:
            return np.full(n_samples, float(weight))
        if weight.ndim != 1 or weight.shape[0] != n_samples:
            raise ValueError(
                f"sample_weight.shape == {weight.shape}, expected ({n_samples},)!"
            )
        if not np.all(np.isfinite(weight)):
            raise ValueError("sample_weight contains NaN or infinity.")
        if np.any(weight < 0):
            raise ValueError("Negative values in data passed to sample_weight.")
        if not np.any(weight > 0):
            raise ValueError(
                "All sample weights are zero; at least one must be positive."
            )
        return weight.copy()

    def _grow_params(
        self, n_samples: int, weight: np.ndarray, n_channels: int
    ) -> GrowParams:
        min_leaf = self.min_samples_leaf
        if _is_int(min_leaf):
            min_samples_leaf = int(min_leaf)
        else:
            min_samples_leaf = int(np.ceil(min_leaf * n_samples))
        min_split = self.min_samples_split
        if _is_int(min_split):
            min_samples_split = int(min_split)
        else:
            min_samples_split = max(2, int(np.ceil(min_split * n_samples)))
        min_samples_split = max(min_samples_split, 2 * min_samples_leaf)
        total = float(weight.sum())
        return GrowParams(
            criterion=CRITERIA[self.criterion],
            classification=self._classification,
            n_channels=n_channels,
            max_depth=float("inf") if self.max_depth is None else float(self.max_depth),
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_leaf=float(self.min_weight_fraction_leaf) * total,
            max_features=self._n_groups(),
            max_leaf_nodes=self.max_leaf_nodes,
            min_impurity_decrease=float(self.min_impurity_decrease),
            total_weight=total if total > 0 else 1.0,
            max_conditions=int(self.max_conditions),
        )

    def _n_groups(self) -> int | None:
        """Return the number of candidate groups tried per node (None: all)."""
        mf = self.max_features
        if mf is None:
            return None
        n = self._n_candidate_groups
        if mf == "sqrt":
            k = int(np.sqrt(n))
        elif mf == "log2":
            k = int(np.log2(n)) if n > 0 else 0
        elif _is_int(mf):
            k = int(mf)
        else:
            k = int(float(mf) * n)
        return max(1, min(k, n))

    def _fit_tree(
        self,
        validated: ValidatedX,
        database: Database | None,
        data: TrainingData,
        stats: np.ndarray,
        labels: np.ndarray | None,
        weight: np.ndarray,
    ) -> Self:
        self._n_candidate_groups = len(data.base) + sum(
            1 + len(f.aggs) for f in data.families
        )
        params = self._grow_params(validated.n_samples, weight, stats.shape[1])
        rng = check_random_state(self.random_state)
        tree, expressions = grow_tree(data, stats, labels, params, rng)
        self.tree_ = tree
        self.expressions_ = tuple(expressions)
        self._set_fitted_state(validated, database, data)
        return self

    def _set_fitted_state(
        self, validated: ValidatedX, database: Database | None, data: TrainingData
    ) -> None:
        used = {e.name for e in self.expressions_}
        categories: dict[str, np.ndarray] = {}
        bin_edges: dict[str, np.ndarray] = {}
        for feature in data.base:
            name = feature.expression.name
            if name not in used:
                continue
            if feature.categorical:
                categories[name] = feature.vocabulary
            else:
                bin_edges[name] = feature.edges
        self.categories_ = categories
        self.bin_edges_ = bin_edges
        self._categorical_expressions = {
            f.expression.name for f in data.base if f.categorical
        }
        self.visibility_ = data.visibility if database is not None else Visibility()
        self.schema_ = (
            self._schema_used(database, list(self.expressions_))
            if database is not None
            else None
        )
        self.n_outputs_ = 1
        importances = np.zeros(len(self.expressions_))
        tree = self.tree_
        for node in range(tree.node_count):
            if tree.children_left[node] != -1:
                importances[tree.expression[node]] += tree.improvement[node]
        total = importances.sum()
        if total > 0:
            importances = importances / total
        self.expression_importances_ = {
            e.name: float(v)
            for e, v in zip(self.expressions_, importances, strict=True)
        }
        per_column = np.zeros(self.n_features_in_)
        names = list(getattr(self, "feature_names_in_", []))
        key_position = self._key_position(names)
        for expression, value in zip(self.expressions_, importances, strict=True):
            if isinstance(expression, SampleFeature):
                position = validated.feature_names.index(expression.column)
                per_column[validated.feature_positions[position]] += value
            elif key_position is not None:
                per_column[key_position] += value
        self.feature_importances_ = per_column

    def _key_position(self, names: list[str]) -> int | None:
        if self.database is None or self.key is None:
            return None
        key = self.key[0] if isinstance(self.key, list | tuple) else self.key
        if _is_int(key):
            return int(key)
        return names.index(key) if key in names else None

    # ----------------------------------------------------------- predict
    def _expression_values(self, X: Any) -> np.ndarray:
        """Values of ``expressions_`` for every row of ``X`` (categoricals as codes)."""
        check_is_fitted(self, "tree_")
        validated, database = self._validate_X(X, reset=False)
        return evaluate_expressions(
            self, validated, database, self.expressions_, self.categories_
        )

    def apply(self, X: Any) -> npt.NDArray[np.int64]:
        """Index of the leaf that each sample ends up in.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples,)
            Node index of the leaf of each sample.
        """
        values = self._expression_values(X)
        return self.tree_.apply(values)

    def decision_path(self, X: Any) -> scipy.sparse.csr_array:
        """Nodes that each sample goes through.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        indicator : sparse array of shape (n_samples, n_nodes)
            Nonzero entries mark the visited nodes.
        """
        values = self._expression_values(X)
        samples, nodes = self.tree_.decision_path(values)
        data = np.ones(len(samples), dtype=np.int64)
        return scipy.sparse.csr_array(
            (data, (samples, nodes)), shape=(values.shape[0], self.tree_.node_count)
        )

    def get_depth(self) -> int:
        """Depth of the tree (a single leaf has depth 0).

        Returns
        -------
        depth : int
            Maximum distance between the root and a leaf.
        """
        check_is_fitted(self, "tree_")
        return self.tree_.max_depth

    def get_n_leaves(self) -> int:
        """Return the number of leaves of the tree.

        Returns
        -------
        n_leaves : int
            Number of leaves.
        """
        check_is_fitted(self, "tree_")
        return self.tree_.n_leaves

    def _leaf_values(self, X: Any) -> np.ndarray:
        leaves = self.apply(X)
        return self.tree_.value[leaves, 0, :]


class RelationalDecisionTreeClassifier(ClassifierMixin, BaseRelationalTree):  # type: ignore[misc]
    """Decision tree classifier whose questions can aggregate related tables.

    Each node asks either about a column of ``X`` or of the entity, or about an
    aggregate over rows of a related table, such as
    ``count(orders[type == 'express' & amount > 137.5]) <= 2.5``. The conditions
    inside the aggregate, their thresholds and the outer threshold are all
    learned while growing the tree. With ``database=None`` it is a standard CART
    tree on the columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard tree on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample. ``None`` is the static
        mode: every related row is visible.
    criterion : {"gini", "entropy", "log_loss"}, default="gini"
        Impurity measure, as in scikit-learn.
    max_depth : int, default=None
        Maximum depth of the tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of candidate groups tried at each node. A group is one base
        feature, or one related table with one aggregated column (or its rows),
        so that wide tables do not dominate the sampling.
    max_leaf_nodes : int, default=None
        Grow best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    class_weight : dict, "balanced" or None, default=None
        Weights of the classes, as in scikit-learn.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=1
        Conditions learned inside an aggregate: 0, 1 or 2.
    max_bins : int, default=255
        Thresholds per base feature, as quantiles of the training samples.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in conditions.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    random_state : int, RandomState or None, default=None
        Controls the sampling of ``max_features``.

    Attributes
    ----------
    tree_ : RelationalTree
        Fitted structure.
    expressions_ : tuple of Expression
        Distinct questions used by the nodes; ``tree_.expression`` indexes it.
    classes_ : ndarray of shape (n_classes,)
        Class labels.
    n_classes_ : int
        Number of classes.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Impurity-based importance per column of ``X``; questions that are not
        columns of ``X`` count for the key column.
    expression_importances_ : dict
        Importance per canonical expression name.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    categories_ : dict
        Category vocabulary of each categorical expression used.
    bin_edges_ : dict
        Candidate thresholds of each numeric base expression used.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.
    n_outputs_ : int
        Always 1.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> db, X, y = make_relational_classification(
    ...     300, signal="conditional", random_state=0
    ... )
    >>> tree = RelationalDecisionTreeClassifier(
    ...     db, entity="customers", key="customer_id", max_depth=1, max_conditions=2
    ... ).fit(X, y)
    >>> tree.score(X, y)
    1.0
    """

    _classification = True

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        class_weight: dict[Any, float] | Literal["balanced"] | None = None,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            random_state=random_state,
        )
        self.class_weight = class_weight

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the tree.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Class labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights; a sample's weight does not depend on its number
            of related rows.

        Returns
        -------
        self : RelationalDecisionTreeClassifier
            Fitted estimator.
        """
        validated, database, data = self._prepare(X)
        y = _check_target(y, validated.n_samples)
        check_classification_targets(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        weight = self._check_sample_weight(sample_weight, validated.n_samples)
        if self.class_weight is not None:
            weight = weight * compute_sample_weight(self.class_weight, y)
        codes = codes.astype(np.int64)
        stats = np.zeros((validated.n_samples, self.n_classes_))
        stats[np.arange(validated.n_samples), codes] = weight
        return self._fit_tree(validated, database, data, stats, codes, weight)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities: weighted class fractions of the leaf.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Columns in the order of ``classes_``.
        """
        return self._leaf_values(X)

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
        """Most probable class of each sample.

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


class RelationalDecisionTreeRegressor(RegressorMixin, BaseRelationalTree):  # type: ignore[misc]
    """Decision tree regressor whose questions can aggregate related tables.

    Same questions and parameters as :class:`RelationalDecisionTreeClassifier`
    without ``class_weight``; the criterion is ``"squared_error"``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard tree on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample.
    criterion : {"squared_error"}, default="squared_error"
        Impurity measure.
    max_depth : int, default=None
        Maximum depth of the tree.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of candidate groups tried at each node.
    max_leaf_nodes : int, default=None
        Grow best-first with at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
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
    random_state : int, RandomState or None, default=None
        Controls the sampling of ``max_features``.

    Attributes
    ----------
    tree_ : RelationalTree
        Fitted structure.
    expressions_ : tuple of Expression
        Distinct questions used by the nodes.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Impurity-based importance per column of ``X``.
    expression_importances_ : dict
        Importance per canonical expression name.
    schema_ : Schema or None
        Part of the database schema the model reads.
    visibility_ : Visibility
        Visibility rules used during fit.
    categories_ : dict
        Category vocabulary of each categorical expression used.
    bin_edges_ : dict
        Candidate thresholds of each numeric base expression used.
    n_features_in_ : int
        Number of columns of ``X``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of ``X`` when it has them.
    n_outputs_ : int
        Always 1.
    """

    _classification = False

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        criterion: Literal["squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        max_relationship_depth: int = 2,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 1,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            random_state=random_state,
        )

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Grow the tree.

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
        self : RelationalDecisionTreeRegressor
            Fitted estimator.
        """
        validated, database, data = self._prepare(X)
        y = _check_target(y, validated.n_samples, numeric=True)
        weight = self._check_sample_weight(sample_weight, validated.n_samples)
        stats, offset = regression_stats(y, weight)
        self._fit_tree(validated, database, data, stats, None, weight)
        self.tree_.value += offset
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Mean target of the leaf of each sample.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values.
        """
        return self._leaf_values(X)[:, 0]


def evaluate_expressions(
    estimator: RelationalMixin,
    validated: ValidatedX,
    database: Database | None,
    expressions: Sequence[Expression],
    categories: dict[str, np.ndarray],
) -> np.ndarray:
    """Evaluate fitted expressions for validated ``X``, one column each.

    Categorical expressions are coded into the vocabulary learned in ``fit``;
    labels that were not seen then are missing.
    """
    n = validated.n_samples
    out = np.full((n, len(expressions)), np.nan)
    sample_matrix, _ = estimator._sample_matrix(validated)
    relational: list[tuple[int, Expression]] = []
    for j, expression in enumerate(expressions):
        if isinstance(expression, SampleFeature):
            position = validated.feature_names.index(expression.column)
            out[:, j] = sample_matrix[:, position]
        else:
            relational.append((j, expression))
    if not relational:
        return out
    assert database is not None
    visibility = getattr(estimator, "visibility_", Visibility())
    with estimator._open(database) as session:
        resolved = estimator._resolve(session, validated)
        values, masks, cats = session.evaluate_groups(
            [e for _, e in relational], resolved, visibility
        )
    index = resolved.sample_to_group
    for j, expression in relational:
        name = expression.name
        column = values[name]
        if name in categories and name in cats:
            remap = encode_labels(
                cats[name], np.zeros(len(cats[name]), dtype=bool), categories[name]
            )
            coded = np.full(len(column), np.nan)
            present = ~masks[name]
            coded[present] = remap[column[present].astype(np.int64)]
            column = coded
        else:
            column = np.where(masks[name], np.nan, column)
        out[:, j] = column[index]
    return out


def regression_stats(y: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Channels ``(w, w*y, w*y**2)`` of targets centred by their weighted mean.

    Centring keeps the variance well conditioned; the mean is returned to be
    added back to the node values.
    """
    total = weight.sum()
    offset = float((weight * y).sum() / total) if total > 0 else 0.0
    centred = y - offset
    return np.column_stack((weight, weight * centred, weight * centred**2)), offset


def _check_target(y: Any, n_samples: int, *, numeric: bool = False) -> np.ndarray:
    if y is None:
        raise ValueError("requires y to be passed, but the target y is None.")
    array = np.asarray(y)
    if array.ndim == 2 and array.shape[1] > 1:
        raise ValueError(
            "y must be one-dimensional: multi-output targets are not supported "
            f"(got shape {array.shape})."
        )
    out = column_or_1d(y, warn=True)
    check_consistent_length(np.empty(n_samples), out)
    if numeric:
        try:
            out = out.astype(np.float64)
        except (TypeError, ValueError):
            raise ValueError("y must be numeric for a regressor.") from None
        if not np.all(np.isfinite(out)):
            raise ValueError("Input y contains NaN or infinity.")
    elif out.dtype.kind == "f" and not np.all(np.isfinite(out)):
        raise ValueError("Input y contains NaN or infinity.")
    return out  # type: ignore[no-any-return]


def _check_int(
    value: Any, name: str, minimum: int, *, allow_none: bool = False
) -> None:
    if value is None and allow_none:
        return
    if not _is_int(value) or isinstance(value, bool) or value < minimum:
        suffix = " or None" if allow_none else ""
        raise ValueError(
            f"{name} must be an integer >= {minimum}{suffix}, got {value!r}."
        )


def _check_count_or_fraction(value: Any, name: str, *, minimum: int) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int or a float, got {value!r}.")
    if _is_int(value):
        if value < minimum:
            raise ValueError(
                f"{name} must be an integer >= {minimum} or a float in (0, 1], "
                f"got {value!r}."
            )
        return
    if _is_real(value) and 0.0 < value <= 1.0:
        return
    raise ValueError(
        f"{name} must be an integer >= {minimum} or a float in (0, 1], got {value!r}."
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)
