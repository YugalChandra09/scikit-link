"""Gradient boosting of relational decision trees.

Each iteration fits a :class:`~sklink.tree.RelationalDecisionTreeRegressor`
to the loss. For the squared error and the log loss it is a Newton tree, as
in XGBoost and LightGBM: least squares on the working response ``g / h``
(gradient over Hessian) with weights ``w * h``, so that every split maximizes
the second-order gain and every leaf takes the Newton step, optionally shrunk
by an L2 penalty. With ``criterion="squared_error"``, and always for the
absolute, Huber and quantile losses, the tree fits the negative gradient and
every leaf takes the step that minimizes the loss over its training samples
(a Newton step for the log loss, a weighted median or quantile for the
others), as :class:`sklearn.ensemble.GradientBoostingClassifier` does. This is
functional gradient boosting with relational regression trees
(Natarajan et al., *Machine Learning* 86, 2012), with the questions of the
relational trees: aggregates of related tables, optionally under learned
conditions.

As in the forests, every candidate expression is evaluated and binned once
for the whole training population (``TrainingData``) and shared by all trees.
The training predictions are updated from the values of the expressions each
tree asks, each evaluated once and kept for the rest of the fit.
"""

import dataclasses
from collections.abc import Iterator, Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from scipy.special import expit, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from sklink._base import RelationalMixin
from sklink._compat import CallbackSupportMixin, with_callbacks
from sklink.database import Database
from sklink.expressions import Expression
from sklink.tree import RelationalDecisionTreeRegressor
from sklink.tree._builder import grow_tree
from sklink.tree._classes import (
    _check_target,
    _is_int,
    _is_real,
    begin_fit_task,
    end_fit_task,
    evaluate_expressions,
    predict_in_chunks,
    regression_stats,
)
from sklink.tree._criteria import RegularizedSquaredError
from sklink.tree._data import TrainingData, rank_categories, take_rows
from sklink.utils.validation import ValidatedX

__all__ = [
    "RelationalGradientBoostingClassifier",
    "RelationalGradientBoostingRegressor",
]

_MAX_INT = np.iinfo(np.int32).max
_EPS = np.finfo(np.float64).eps
# A leaf whose mean Hessian is below this takes no Newton step (scikit-learn's
# threshold); comparing the mean keeps the steps independent of the weight scale.
_TINY_HESSIAN = 1e-150
# Hessians are floored at this in Newton trees: a sample whose prediction is
# confidently wrong keeps a bounded working response g / h (and adds almost
# nothing to the leaf Hessian), so that the node costs stay well conditioned.
_HESSIAN_FLOOR = 1e-6
# First conditions a boosting tree extends with a second one (trees and forests: 4).
_BEAM_WIDTH = 1
_TREE_PARAMS = (
    "database",
    "entity",
    "key",
    "time",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "min_weight_fraction_leaf",
    "max_features",
    "max_leaf_nodes",
    "min_impurity_decrease",
    "max_relationship_depth",
    "max_lookup_depth",
    "primitives",
    "max_conditions",
    "condition_penalty",
    "max_search_samples",
    "max_bins",
    "max_condition_bins",
    "max_categories",
    "allow_reverse_paths",
    "handle_unknown_entity",
)


# ------------------------------------------------------------------ losses
def weighted_quantile(
    values: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    q: float,
    *,
    average: bool = True,
) -> float:
    """Weighted ``q``-quantile of ``values`` (``q`` in ``[0, 1]``).

    The inverse of the weighted cumulative distribution: the smallest value
    whose cumulative weight reaches ``q`` times the total weight. With
    ``average`` (NumPy's ``averaged_inverted_cdf``), a quantile that falls
    exactly between two values is their mean, so that the median of unit
    weights is :func:`numpy.median`. Integer weights give the quantile of the
    repeated values either way.
    """
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    if cumulative.size == 0 or cumulative[-1] <= 0:
        return 0.0
    target = q * cumulative[-1]
    last = len(order) - 1
    i = min(int(np.searchsorted(cumulative, target, side="left")), last)
    value = float(values[order[i]])
    if average and i < last and abs(cumulative[i] - target) <= 1e-12 * cumulative[-1]:
        j = min(int(np.searchsorted(cumulative, target, side="right")), last)
        value = 0.5 * (value + float(values[order[j]]))
    return value


def _newton_steps(
    leaves: np.ndarray,
    n_nodes: int,
    gradient: np.ndarray,
    hessian: np.ndarray,
    w: np.ndarray,
    *,
    l2: float = 0.0,
) -> np.ndarray:
    """``sum(w * gradient) / (sum(w * hessian) + l2)`` per node, 0 where it is flat."""
    num = np.bincount(leaves, weights=w * gradient, minlength=n_nodes)
    den = np.bincount(leaves, weights=w * hessian, minlength=n_nodes)
    total = np.bincount(leaves, weights=w, minlength=n_nodes)
    return np.divide(
        num, den + l2, out=np.zeros(n_nodes), where=den > _TINY_HESSIAN * total
    )


def _node_weights(structure: Any, leaves: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Total ``weight`` of the samples of every node, from their ``leaves``."""
    out = np.bincount(leaves, weights=weight, minlength=structure.node_count)
    left, right = structure.children_left, structure.children_right
    # Children are numbered after their parent.
    for node in np.flatnonzero(left != -1)[::-1].tolist():
        out[node] = out[left[node]] + out[right[node]]
    return out


def _group_quantile(
    values: np.ndarray, weights: np.ndarray, groups: np.ndarray, n: int, q: float
) -> np.ndarray:
    """Weighted ``q``-quantile of ``values`` within each group ``0..n-1``."""
    out = np.zeros(n)
    order = np.argsort(groups, kind="stable")
    bounds = np.searchsorted(groups[order], np.arange(n + 1))
    for g in range(n):
        idx = order[bounds[g] : bounds[g + 1]]
        if idx.size:
            out[g] = weighted_quantile(values[idx], weights[idx], q)
    return out


class _Loss:
    """A loss of the boosted model's raw predictions, shape ``(n, K)``."""

    n_trees: int = 1  # trees per iteration
    newton: bool = False  # whether :meth:`hessians` gives Newton trees

    def leaf_scale(self) -> float:
        """Factor of the Newton step of every leaf."""
        return 1.0

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Constant raw prediction that minimizes the loss, shape ``(K,)``."""
        raise NotImplementedError

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        """Weighted mean loss."""
        raise NotImplementedError

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Negative gradient, shape ``(n, K)``; may refresh per-iteration state."""
        raise NotImplementedError

    def hessians(self, k: int, y: np.ndarray, raw: np.ndarray) -> np.ndarray | None:
        """Second derivative of the loss in raw output ``k``, per sample.

        ``None`` for a loss without a useful one (absolute, Huber, quantile):
        its trees fit the gradient and its leaves take a line-search step.
        """
        return None

    def leaf_values(
        self,
        k: int,
        leaves: np.ndarray,
        n_nodes: int,
        y: np.ndarray,
        raw: np.ndarray,
        residual: np.ndarray,
        w: np.ndarray,
    ) -> np.ndarray:
        """Value of every node index ``0..n_nodes-1`` (only leaves matter)."""
        raise NotImplementedError


class _SquaredError(_Loss):
    newton = True

    def hessians(self, k: int, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
        return np.ones(len(y))

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.array([np.average(y, weights=w)])

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        return float(np.average((y - raw[:, 0]) ** 2, weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (y - raw[:, 0])[:, None]  # type: ignore[no-any-return]

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        num = np.bincount(leaves, weights=w * residual, minlength=n_nodes)
        den = np.bincount(leaves, weights=w, minlength=n_nodes)
        return np.divide(num, den, out=np.zeros(n_nodes), where=den > 0)


class _AbsoluteError(_Loss):
    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.array([weighted_quantile(y, w, 0.5)])

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        return float(np.average(np.abs(y - raw[:, 0]), weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        # A residual of exactly zero counts as positive, as in scikit-learn.
        return np.where(y >= raw[:, 0], 1.0, -1.0)[:, None]

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        return _group_quantile(y - raw[:, 0], w, leaves, n_nodes, 0.5)


class _Quantile(_Loss):
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.array([weighted_quantile(y, w, self.alpha)])

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        diff = y - raw[:, 0]
        loss = np.where(diff >= 0, self.alpha * diff, (self.alpha - 1.0) * diff)
        return float(np.average(loss, weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        diff = y - raw[:, 0]
        return np.where(diff >= 0, self.alpha, self.alpha - 1.0)[:, None]

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        return _group_quantile(y - raw[:, 0], w, leaves, n_nodes, self.alpha)


class _Huber(_Loss):
    """Huber loss with an adaptive transition.

    At every iteration ``delta`` is the ``alpha``-quantile of the absolute
    residuals of all the training rows (Friedman, 2001), set by
    :meth:`residuals`; the loss of any rows, such as the validation rows, is
    measured with that ``delta``, as in scikit-learn.
    """

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.delta = 1.0

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.array([weighted_quantile(y, w, 0.5)])

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        diff = y - raw[:, 0]
        delta = self.delta
        small = np.abs(diff) <= delta
        loss = np.where(small, 0.5 * diff**2, delta * (np.abs(diff) - 0.5 * delta))
        return float(np.average(loss, weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        diff = y - raw[:, 0]
        # Not averaged, as scikit-learn computes it.
        self.delta = weighted_quantile(np.abs(diff), w, self.alpha, average=False)
        gradient = np.where(
            np.abs(diff) <= self.delta, diff, self.delta * np.sign(diff)
        )
        return gradient[:, None]  # type: ignore[no-any-return]

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        diff = y - raw[:, 0]
        median = _group_quantile(diff, w, leaves, n_nodes, 0.5)
        centred = diff - median[leaves]
        clipped = np.sign(centred) * np.minimum(np.abs(centred), self.delta)
        num = np.bincount(leaves, weights=w * clipped, minlength=n_nodes)
        den = np.bincount(leaves, weights=w, minlength=n_nodes)
        return median + np.divide(num, den, out=np.zeros(n_nodes), where=den > 0)


class _BinomialLogLoss(_Loss):
    """Log loss of two classes; ``y`` holds the codes 0 and 1."""

    newton = True

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        p = np.clip(np.average(y, weights=w), _EPS, 1 - _EPS)
        return np.array([np.log(p / (1 - p))])

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        f = raw[:, 0]
        # log(1 + exp(f)) - y * f, stable for large |f|.
        return float(np.average(np.logaddexp(0.0, f) - y * f, weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (y - expit(raw[:, 0]))[:, None]  # type: ignore[no-any-return]

    def hessians(self, k: int, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
        p = expit(raw[:, 0])
        return p * (1 - p)  # type: ignore[no-any-return]

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        p = expit(raw[:, 0])
        return _newton_steps(leaves, n_nodes, residual, p * (1 - p), w)


class _MultinomialLogLoss(_Loss):
    """Log loss of ``K > 2`` classes, one tree per class and iteration."""

    newton = True

    def __init__(self, n_classes: int) -> None:
        self.n_trees = n_classes

    def init(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        prior = np.bincount(y, weights=w, minlength=self.n_trees) / w.sum()
        return np.log(np.clip(prior, _EPS, 1.0))  # type: ignore[no-any-return]

    def __call__(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
        loss = logsumexp(raw, axis=1) - raw[np.arange(len(y)), y]
        return float(np.average(loss, weights=w))

    def residuals(self, y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        proba = np.exp(raw - logsumexp(raw, axis=1, keepdims=True))
        onehot = np.zeros_like(proba)
        onehot[np.arange(len(y)), y] = 1.0
        return onehot - proba  # type: ignore[no-any-return]

    def hessians(self, k: int, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
        proba = np.exp(raw[:, k] - logsumexp(raw, axis=1))
        return proba * (1 - proba)  # type: ignore[no-any-return]

    def leaf_scale(self) -> float:
        return (self.n_trees - 1) / self.n_trees

    def leaf_values(self, k, leaves, n_nodes, y, raw, residual, w):  # type: ignore[no-untyped-def]
        # Friedman (2001), algorithm 6: one Newton step per class, scaled by
        # (K - 1) / K. ``residual`` is y_k - p_k, so p_k = y_k - residual.
        proba = np.exp(raw[:, k] - logsumexp(raw, axis=1))
        scale = (self.n_trees - 1) / self.n_trees
        return scale * _newton_steps(leaves, n_nodes, residual, proba * (1 - proba), w)


# -------------------------------------------------------------- estimators
class BaseRelationalGradientBoosting(
    CallbackSupportMixin,  # type: ignore[misc]
    RelationalMixin,
    BaseEstimator,  # type: ignore[misc]
):
    """Shared fit and predict logic of relational gradient boosting.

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
        loss: str = "squared_error",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        criterion: Literal["newton", "squared_error"] = "newton",
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        max_leaf_nodes: int | None = None,
        l2_regularization: float = 0.0,
        alpha: float = 0.9,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 2.0,
        max_search_samples: int | None = 2000,
        leaf_weights: int = 0,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.alpha = alpha
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.max_relationship_depth = max_relationship_depth
        self.max_lookup_depth = max_lookup_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.condition_penalty = condition_penalty
        self.max_search_samples = max_search_samples
        self.leaf_weights = leaf_weights
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.record_candidates = record_candidates
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.random_state = random_state
        self.verbose = verbose

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models pickled before ``condition_penalty`` existed learned without it.
        state.setdefault("condition_penalty", 0.0)
        # Models pickled before ``max_search_samples`` searched on all samples.
        state.setdefault("max_search_samples", None)
        # Models pickled before ``leaf_weights`` existed learned without them.
        state.setdefault("leaf_weights", 0)
        super().__setstate__(state)

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = False
        tags.target_tags.multi_output = False
        return tags

    # ------------------------------------------------------------ params
    def _check_boosting_params(self) -> None:
        if not _is_int(self.n_estimators) or self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be an integer >= 1, got {self.n_estimators!r}."
            )
        if not _is_real(self.learning_rate) or not self.learning_rate > 0:
            raise ValueError(
                f"learning_rate must be a number > 0, got {self.learning_rate!r}."
            )
        if not _is_real(self.subsample) or not (0.0 < self.subsample <= 1.0):
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample!r}.")
        if not _is_real(self.validation_fraction) or not (
            0.0 < self.validation_fraction < 1.0
        ):
            raise ValueError(
                "validation_fraction must be in (0, 1), got "
                f"{self.validation_fraction!r}."
            )
        if self.n_iter_no_change is not None and (
            not _is_int(self.n_iter_no_change) or self.n_iter_no_change < 1
        ):
            raise ValueError(
                "n_iter_no_change must be None or an integer >= 1, got "
                f"{self.n_iter_no_change!r}."
            )
        if not _is_int(self.leaf_weights) or not 0 <= self.leaf_weights <= 4:
            raise ValueError(
                f"leaf_weights must be an integer in [0, 4], got {self.leaf_weights!r}."
            )
        if self.criterion not in ("newton", "squared_error"):
            raise ValueError(
                "criterion must be 'newton' or 'squared_error', got "
                f"{self.criterion!r}."
            )
        if not _is_real(self.l2_regularization) or not (
            self.l2_regularization >= 0 and np.isfinite(self.l2_regularization)
        ):
            raise ValueError(
                "l2_regularization must be a finite number >= 0, got "
                f"{self.l2_regularization!r}."
            )
        if not _is_real(self.tol) or self.tol < 0:
            raise ValueError(f"tol must be a number >= 0, got {self.tol!r}.")
        if not _is_int(self.verbose) or self.verbose < 0:
            raise ValueError(f"verbose must be an integer >= 0, got {self.verbose!r}.")

    def _template(self, random_state: Any = None) -> RelationalDecisionTreeRegressor:
        params = {name: getattr(self, name) for name in _TREE_PARAMS}
        return RelationalDecisionTreeRegressor(
            **params,
            criterion="squared_error",
            record_candidates=self.record_candidates,
            random_state=random_state,
        )

    def _make_loss(self, y: np.ndarray) -> _Loss:
        raise NotImplementedError

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        raise NotImplementedError

    # --------------------------------------------------------------- fit
    def _fit_boosting(self, X: Any, y: Any, sample_weight: Any) -> Self:
        self._check_boosting_params()
        template = self._template()
        validated, database = template._validate_fit_X(X)
        n = validated.n_samples
        weight = template._check_sample_weight(sample_weight, n)
        y_checked = self._check_y(y, n)
        loss = self._make_loss(y_checked)
        newton = self.criterion == "newton" and loss.newton
        if self.l2_regularization > 0 and not newton:
            raise ValueError(
                "l2_regularization needs Newton trees: criterion='newton' and "
                "the squared error or log loss."
            )
        rng = check_random_state(self.random_state)
        # Rows that can never weigh anything are left out of what is learned.
        positive = np.flatnonzero(weight > 0)
        if positive.size == 0:
            raise ValueError(
                "All sample weights are zero; at least one must be positive."
            )
        if self._classification and np.unique(y_checked[positive]).size < 2:
            # As scikit-learn: a class of weight zero cannot be learned.
            raise ValueError(
                "The training data has 1 class with positive sample weight; a "
                "classifier needs at least 2."
            )
        validation = np.empty(0, dtype=np.int64)
        train = positive
        if self.n_iter_no_change is not None:
            stratify = y_checked[positive] if self._classification else None
            train, validation = train_test_split(
                positive,
                test_size=self.validation_fraction,
                random_state=rng.randint(_MAX_INT),
                stratify=stratify,
            )
            train, validation = np.sort(train), np.sort(validation)
        # Each tree ranks the categories of high-cardinality columns by the
        # residuals it fits, on its own samples (see rank_categories): this
        # only finds the columns to rank, so their first ranking is unused.
        data = template._training_data(
            validated, database, train, weight[train], target=np.zeros(len(train))
        )
        self._copy_validation_state(template)
        context = begin_fit_task(
            self, X, y, sample_weight, max_subtasks=int(self.n_estimators)
        )
        y_train, w_train = y_checked[train], weight[train]
        train_view = take_rows(validated, train)
        self._baseline = loss.init(y_train, w_train)
        raw = np.tile(self._baseline, (len(train), 1))
        valid = _Evaluation(self, validated, database, validation)
        raw_valid = np.tile(self._baseline, (len(validation), 1))
        cache = _Evaluation(self, train_view, database, None)
        n_sub = max(1, int(float(self.subsample) * len(train)))
        # In sample weight times Hessian, as XGBoost, LightGBM and
        # scikit-learn's HistGradientBoosting count it: integer weights are
        # repeated rows, and l2=1 weighs as one row of weight and Hessian 1.
        l2 = float(self.l2_regularization) if newton else 0.0
        history = np.full(int(self.n_iter_no_change or 0), np.inf)
        trees: list[list[RelationalDecisionTreeRegressor]] = []
        train_scores: list[float] = []
        valid_scores: list[float] = []
        for _ in range(int(self.n_estimators)):
            task = context.subcontext(task_name="iteration")
            task.call_on_fit_task_begin(estimator=self)
            if self.subsample < 1.0:
                inbag = np.zeros(len(train), dtype=bool)
                inbag[rng.choice(len(train), n_sub, replace=False)] = True
            else:
                inbag = np.ones(len(train), dtype=bool)
            tree_weight = np.where(inbag, w_train, 0.0)
            residual = loss.residuals(y_train, raw, w_train)
            stage = []
            step = np.zeros_like(raw)
            for k in range(loss.n_trees):
                seed = int(rng.randint(_MAX_INT))
                tree_data = rank_categories(
                    data, residual[:, k], tree_weight / data.weight_unit
                )
                if newton:
                    hessian = loss.hessians(k, y_train, raw)
                    assert hessian is not None
                    # A Newton tree: least squares on the working response
                    # g / h with weights w * h, so that every split maximizes
                    # the second-order gain and every leaf is a Newton step.
                    hessian = np.maximum(hessian, _HESSIAN_FLOOR)
                    tree = self._grow(
                        template, validated, database, tree_data,
                        residual[:, k] / hessian, tree_weight * hessian, seed,
                        sizes=tree_weight / data.weight_unit, l2=l2,
                    )  # fmt: skip
                    structure = tree.tree_
                    leaves = structure.apply(cache.values(tree))
                    is_leaf = structure.children_left == -1
                    # Every node holds its own Newton step; a leaf's is summed
                    # from its training samples, as the line search sums it,
                    # so that for the squared error the leaves are those of
                    # criterion="squared_error" to the last bit.
                    steps = _newton_steps(
                        leaves[inbag],
                        structure.node_count,
                        residual[inbag, k],
                        hessian[inbag],
                        w_train[inbag],
                        l2=l2,
                    )
                    values = loss.leaf_scale() * np.where(
                        is_leaf, steps, structure.value[:, 0, 0]
                    )
                    structure.value[:, 0, 0] = values
                    if np.any(hessian != 1.0):
                        # The nodes weigh their samples, not their Hessians.
                        structure.weighted_n_node_samples = _node_weights(
                            structure, leaves, tree_weight
                        )
                else:
                    tree = self._grow(
                        template, validated, database, tree_data, residual[:, k],
                        tree_weight, seed,
                    )  # fmt: skip
                    leaves = tree.tree_.apply(cache.values(tree))
                    values = loss.leaf_values(
                        k,
                        leaves[inbag],
                        tree.tree_.node_count,
                        y_train[inbag],
                        raw[inbag],
                        residual[inbag, k],
                        w_train[inbag],
                    )
                    # Only the leaves take the line-search step; split nodes
                    # keep the mean residual of the fit, as in scikit-learn.
                    is_leaf = tree.tree_.children_left == -1
                    tree.tree_.value[is_leaf, 0, 0] = values[is_leaf]
                step[:, k] = values[leaves]
                stage.append(tree)
            raw += float(self.learning_rate) * step
            trees.append(stage)
            train_scores.append(loss(y_train[inbag], raw[inbag], w_train[inbag]))
            stop = False
            if validation.size:
                for k, tree in enumerate(stage):
                    leaves = tree.tree_.apply(valid.values(tree))
                    raw_valid[:, k] += (
                        float(self.learning_rate) * (tree.tree_.value[leaves, 0, 0])
                    )
                score = loss(y_checked[validation], raw_valid, weight[validation])
                valid_scores.append(score)
                # As scikit-learn: stop once the validation loss has not
                # improved by tol over the last n_iter_no_change iterations.
                if np.any(score + float(self.tol) < history):
                    history = np.roll(history, -1)
                    history[-1] = score
                else:
                    stop = True
            if self.verbose:
                print(
                    f"Iteration {len(trees):>4}: train loss {train_scores[-1]:.6g}"
                    + (
                        f", validation loss {valid_scores[-1]:.6g}"
                        if valid_scores
                        else ""
                    )
                )
            if task.call_on_fit_task_end(estimator=self) or stop:
                break
        self.estimators_ = np.empty((len(trees), loss.n_trees), dtype=object)
        for i, stage in enumerate(trees):
            for k, tree in enumerate(stage):
                self.estimators_[i, k] = tree
        self.n_estimators_ = len(trees)
        self.train_score_ = np.asarray(train_scores)
        if validation.size:
            self.validation_score_ = np.asarray(valid_scores)
        elif hasattr(self, "validation_score_"):
            del self.validation_score_
        self._finish_fit(database)
        end_fit_task(self, context, X, y, sample_weight)
        return self

    def _grow(
        self,
        template: RelationalDecisionTreeRegressor,
        validated: ValidatedX,
        database: Database | None,
        data: TrainingData,
        residual: np.ndarray,
        weight: np.ndarray,
        seed: int,
        sizes: np.ndarray | None = None,
        l2: float = 0.0,
    ) -> RelationalDecisionTreeRegressor:
        """Fit one regression tree to ``residual`` with ``weight`` on ``data``.

        ``sizes`` is how many rows each sample stands for (default: its
        weight in units of ``data.weight_unit``). A Newton tree gets the
        working response as ``residual`` and ``w * h`` as ``weight``; with
        an L2 penalty ``l2 > 0`` (in the units of ``weight``) its node values
        shrink to ``sum(w * h * z) / (sum(w * h) + l2)`` and a node splits
        only when that lowers the penalized cost, as in XGBoost and LightGBM.
        """
        if l2 > 0:
            stats = np.column_stack((weight, weight * residual, weight * residual**2))
            offset = 0.0
        else:
            stats, offset = regression_stats(residual, weight)
        params = template._grow_params(
            len(weight), weight, stats.shape[1], data.n_groups
        )
        # Each tree corrects the errors of the ones before it, so the pair of
        # conditions of an aggregate grows from the best first condition alone,
        # not from the best few (same accuracy, a third less fitting time).
        params = dataclasses.replace(
            params, beam_width=_BEAM_WIDTH, leaf_weights=int(self.leaf_weights)
        )
        if l2 > 0:
            # The penalized gain of a split can be negative, as when both
            # children push the same way: a split whose gain is below the
            # rounding of the total weight (eps times it) is not made.
            params = dataclasses.replace(
                params,
                criterion=RegularizedSquaredError(l2),
                min_impurity_decrease=max(params.min_impurity_decrease, 2 * _EPS),
            )
        structure, expressions = grow_tree(
            data,
            stats,
            None,
            params,
            np.random.RandomState(seed),
            sizes=weight / data.weight_unit if sizes is None else sizes,
        )
        structure.value += offset
        tree = self._template(seed)
        tree.n_features_in_ = self.n_features_in_
        if hasattr(self, "feature_names_in_"):
            tree.feature_names_in_ = self.feature_names_in_
        tree._sample_kinds = self._sample_kinds
        tree._sample_categories = self._sample_categories
        tree.tree_ = structure
        tree.expressions_ = tuple(expressions)
        tree._set_fitted_state(validated, database, data)
        return tree

    def _copy_validation_state(self, template: RelationalDecisionTreeRegressor) -> None:
        self.n_features_in_ = template.n_features_in_
        if hasattr(template, "feature_names_in_"):
            self.feature_names_in_ = template.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self._sample_kinds = template._sample_kinds
        self._sample_categories = template._sample_categories

    def _finish_fit(self, database: Database | None) -> None:
        names: dict[str, int] = {}
        expressions: list[Expression] = []
        categories: dict[str, np.ndarray] = {}
        trees = list(self.estimators_.ravel())
        for tree in trees:
            for expression in tree.expressions_:
                if expression.name not in names:
                    names[expression.name] = len(expressions)
                    expressions.append(expression)
            categories.update(tree.categories_)
        self.expressions_ = tuple(expressions)
        self.categories_ = categories
        self._columns = [
            np.asarray([names[e.name] for e in tree.expressions_], dtype=np.int64)
            for tree in trees
        ]
        self.visibility_ = trees[0].visibility_
        self.schema_ = (
            self._schema_used(database, expressions) if database is not None else None
        )
        self.n_outputs_ = 1
        # As scikit-learn's gradient boosting: the unnormalized importances
        # of the trees (impurity decrease over the root weight) are averaged,
        # then normalized, so that a tree that fits little weighs little. The
        # trees keep normalized importances; ``raw`` undoes that.
        grown = [t for t in trees if t.tree_.node_count > 1]
        raw = [_raw_scale(t) for t in grown]
        importances = np.zeros(self.n_features_in_)
        totals: dict[str, float] = {}
        for tree, factor in zip(grown, raw, strict=True):
            importances += factor * tree.feature_importances_
            for name, value in tree.expression_importances_.items():
                totals[name] = totals.get(name, 0.0) + factor * value
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        scale = sum(totals.values())
        self.expression_importances_ = {
            name: (value / scale if scale > 0 else 0.0)
            for name, value in sorted(totals.items(), key=lambda t: -t[1])
        }

    # ----------------------------------------------------------- predict
    def _values(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        validated, database = self._validate_X(X, reset=False)
        return evaluate_expressions(
            self, validated, database, self.expressions_, self.categories_
        )

    def _staged_raw(self, X: Any) -> Iterator[np.ndarray]:
        yield from self._staged_raw_values(self._values(X))

    def _staged_raw_values(self, values: np.ndarray) -> Iterator[np.ndarray]:
        raw = np.tile(self._baseline, (values.shape[0], 1))
        trees = iter(zip(self.estimators_.ravel(), self._columns, strict=True))
        rate = float(self.learning_rate)
        for _ in range(self.n_estimators_):
            for k in range(self.estimators_.shape[1]):
                tree, columns = next(trees)
                leaves = tree.tree_.apply(values[:, columns])
                raw[:, k] += rate * tree.tree_.value[leaves, 0, 0]
            yield raw.copy()

    def _raw(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")

        def last(values: np.ndarray) -> np.ndarray:
            raw = None
            for raw in self._staged_raw_values(values):  # noqa: B007
                pass
            assert raw is not None
            return raw

        return predict_in_chunks(self, X, last)

    def apply(self, X: Any) -> npt.NDArray[np.int64]:
        """Leaf index of every sample in every tree.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples, n_estimators_, n_trees_per_iteration)
            Leaf of each sample in each tree; the last axis has one entry per
            class for more than two classes, and one otherwise.
        """
        check_is_fitted(self, "estimators_")

        def leaves(values: np.ndarray) -> np.ndarray:
            per_tree = [
                t.tree_.apply(values[:, c])
                for t, c in zip(self.estimators_.ravel(), self._columns, strict=True)
            ]
            return np.stack(per_tree, axis=1).reshape(
                values.shape[0], *self.estimators_.shape
            )

        return predict_in_chunks(self, X, leaves)


def _raw_scale(tree: RelationalDecisionTreeRegressor) -> float:
    """Factor from the normalized to the raw importances of ``tree``."""
    structure = tree.tree_
    root = float(structure.weighted_n_node_samples[0])
    split = structure.children_left != -1
    return float(structure.improvement[split].sum()) / root if root > 0 else 0.0


class _Evaluation:
    """Values of tree expressions for fixed rows, each evaluated once."""

    def __init__(
        self,
        estimator: BaseRelationalGradientBoosting,
        validated: ValidatedX,
        database: Database | None,
        rows: np.ndarray | None,
    ) -> None:
        self.estimator = estimator
        self.validated = (
            validated if rows is None or rows.size == 0 else take_rows(validated, rows)
        )
        self.database = database
        self.columns: dict[str, np.ndarray] = {}

    def values(self, tree: RelationalDecisionTreeRegressor) -> np.ndarray:
        new = [e for e in tree.expressions_ if e.name not in self.columns]
        if new:
            # A tree's visibility and categories are the ones of the fit.
            computed = evaluate_expressions(
                tree, self.validated, self.database, new, tree.categories_
            )
            for j, expression in enumerate(new):
                self.columns[expression.name] = computed[:, j]
        if not tree.expressions_:
            return np.empty((self.validated.n_samples, 0))
        return np.column_stack([self.columns[e.name] for e in tree.expressions_])


class RelationalGradientBoostingClassifier(
    ClassifierMixin,  # type: ignore[misc]
    BaseRelationalGradientBoosting,
):
    """Gradient boosting of relational decision trees for classification.

    Each iteration fits a :class:`~sklink.tree.RelationalDecisionTreeRegressor`
    to the gradient and the Hessian of the log loss: its splits maximize the
    second-order gain and its leaves take Newton steps, as in XGBoost and
    LightGBM (``criterion="squared_error"`` fits the gradient alone, as
    :class:`sklearn.ensemble.GradientBoostingClassifier` does). With more
    than two classes, every iteration fits one tree per class. The trees ask
    questions about aggregates of related tables, optionally under learned
    conditions, such as ``count(orders[amount > 100]) > 2``. Candidate
    expressions are evaluated and binned once for the whole fit and shared by
    all trees. With ``database=None`` it is a standard gradient boosting
    classifier on the columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard boosting model on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    loss : {"log_loss"}, default="log_loss"
        Loss to optimize: the binomial or multinomial log loss.
    learning_rate : float, default=0.1
        Shrinkage of the contribution of each tree.
    n_estimators : int, default=100
        Number of boosting iterations.
    subsample : float, default=1.0
        Fraction of the training rows, drawn without replacement, that each
        iteration fits its trees on (stochastic gradient boosting).
    criterion : {"newton", "squared_error"}, default="newton"
        How the trees are fitted. ``"newton"`` splits on the second-order gain
        ``G_L**2 / (H_L + l2) + G_R**2 / (H_R + l2)`` of the sums of
        gradients ``G`` and Hessians ``H`` of the samples in each child, and
        sets every leaf to ``G / (H + l2)``, as XGBoost and LightGBM do (the
        Hessians then weigh the samples in ``min_weight_fraction_leaf`` and
        ``min_impurity_decrease``).
        ``"squared_error"`` splits on the squared error of the gradient and
        sets every leaf to a Newton step afterwards, as
        :class:`sklearn.ensemble.GradientBoostingClassifier` does with
        ``criterion="squared_error"``.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_depth : int or None, default=3
        Maximum depth of each tree.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of candidate groups tried at each node (see the tree).
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    l2_regularization : float, default=0.0
        L2 penalty ``l2`` on the leaf values of the Newton trees (see
        ``criterion``), added to the sum of sample weights times Hessians of
        each node, as in XGBoost, LightGBM and
        :class:`~sklearn.ensemble.HistGradientBoostingClassifier`: integer
        weights count as repeated rows, and scaling all the weights by ``c``
        needs ``c * l2`` for the same model. Larger values shrink the
        leaves of few or confidently predicted samples; a node then splits
        only when the penalized gain of its best split is positive. Only with
        ``criterion="newton"``. The Numba kernels score the penalized
        splits too (see the ``tree_kernels`` option of
        :func:`sklink.set_config`).
    validation_fraction : float, default=0.1
        Fraction of the rows set aside to decide early stopping; used only
        when ``n_iter_no_change`` is set. The split is stratified by class.
    n_iter_no_change : int, default=None
        Stop when the validation loss has not improved by ``tol`` in this many
        iterations. ``None`` fits ``n_estimators`` iterations on all rows.
    tol : float, default=1e-4
        Minimum improvement of the validation loss for early stopping.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    max_lookup_depth : int, default=1
        Maximum number of lookups (many-to-one steps after the last table of a path,
        not counted by ``max_relationship_depth``) from the rows a path aggregates
        to the columns its conditions read and that are aggregated without
        conditions, such as ``mean(orders.order_items.products.price)`` (see the
        tree).
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=2
        Conditions learned inside an aggregate: 0, 1 or 2. With 2, the second
        condition is searched for the best first one, such as
        ``count(orders[amount > 100.0 & type == 'express'])``; 1 fits faster.
    condition_penalty : float, default=2.0
        Gain each learned condition must pay before it is chosen: this value
        times the gain one condition makes by chance at the node (the node
        impurity for the Gini index and the squared error, a constant for the
        entropy, times the mean sample weight per row) and the log of the number
        of conditions its path offers. The best of many conditions gains by
        chance alone, so this Bonferroni-style correction keeps conditions that
        only fit noise out of small nodes; a question whose conditions do not
        pay for themselves is not asked. Improvements and importances stay the
        impurity decrease itself. Higher values prefer aggregates without
        conditions on small or noisy data; ``0`` disables it.
    max_search_samples : int or None, default=2000
        Samples on which a node searches its aggregates with learned
        conditions. A node with more samples searches them on this many, drawn
        at random once per tree, with the leaf limits scaled to that share,
        then scores the best few on all its samples, so that the condition
        search costs the same at any size of the data. With
        ``record_candidates``, such a node records only those few among the
        questions with learned conditions. Lower values fit faster on large data;
        ``None`` searches on all samples.
    leaf_weights : int, default=0
        Depth, from 0 (none) to 4, of a small tree over the rows of each path
        whose leaf weights are candidates, as in getML's Relboost. Each
        boosting tree fits one such tree per path, at the first node that
        searches the path (the root, unless ``max_features`` leaves the path
        out there) and on a random half of the node's samples: the rows carry
        the working response of their sample, and the sum and the mean of the
        leaf weights of each sample's rows are then candidate questions at
        every node, each split paying
        ``condition_penalty`` like a learned condition. Such a question is a
        :class:`~sklink.expressions.LeafSum`, as
        ``mean_weights(orders: +0.4 [type == 'pickup'] -0.1 [type in
        ('economy', 'express', 'standard')])``.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in ``==`` conditions. A categorical
        column with more categories among the reachable rows also gets
        conditions on sets of categories, as in
        :class:`~sklink.tree.RelationalDecisionTreeRegressor`, ranked for
        each tree by the mean residual (negative gradient) of its iteration.
    record_candidates : int, default=0
        Number of best questions each tree keeps for each split node, in
        ``tree_.candidates`` of its estimator, for
        :class:`~sklink.plotting.SearchDisplay` (see the tree). ``0`` keeps
        none.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    random_state : int, RandomState or None, default=None
        Controls ``subsample``, the sampling of ``max_features``, the samples
        drawn for ``max_search_samples`` and the early-stopping split.
    verbose : int, default=0
        Print the losses of every iteration when positive.

    Attributes
    ----------
    estimators_ : ndarray of RelationalDecisionTreeRegressor of shape (n_estimators_, K)
        Fitted trees, ``K = 1`` for two classes and the number of classes
        otherwise. Their leaf values are raw (log-odds) steps, before the
        learning rate.
    n_estimators_ : int
        Number of iterations fitted: ``n_estimators`` unless early stopping
        or a callback ended the fit sooner.
    classes_ : ndarray of shape (n_classes,)
        Class labels.
    n_classes_ : int
        Number of classes.
    train_score_ : ndarray of shape (n_estimators_,)
        Mean log loss of the training rows of each iteration (the rows drawn
        by ``subsample``) after that iteration.
    validation_score_ : ndarray of shape (n_estimators_,)
        Mean log loss of the validation rows after each iteration; only with
        ``n_iter_no_change``.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Impurity-based importance per column of ``X``: the unnormalized
        importances of the trees, averaged and normalized to sum to one, as
        in scikit-learn's gradient boosting.
    expression_importances_ : dict
        Importance per canonical expression name, computed in the same way,
        in decreasing order.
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
    sklink.ensemble.RelationalRandomForestClassifier : Averages deep trees
        grown independently on bootstrap samples.

    Notes
    -----
    Each leaf takes the Newton step ``sum(w * (y - p)) / (sum(w * p * (1 -
    p)) + l2)`` over its training rows, scaled by ``(K - 1) / K`` for
    ``K > 2`` classes as in scikit-learn. The Newton trees choose their
    splits for that step; with ``criterion="squared_error"`` the trees split
    on the squared error of the gradient (Friedman's gradient boosting) and
    the model is scikit-learn's gradient boosting in flat mode. A Hessian
    below ``1e-6``, of a sample predicted with a probability within about
    ``1e-6`` of 0 or 1, counts as ``1e-6`` in the Newton trees: in the
    working response and in the leaf sums ``H``.

    With scikit-learn 1.9 or later the model supports scikit-learn's
    experimental callbacks: the ``"fit"`` task has ``n_estimators`` subtasks
    named ``"iteration"``, and a true return of ``on_fit_task_end`` for one of
    them stops the fit after that iteration.

    References
    ----------
    J. H. Friedman, "Greedy function approximation: a gradient boosting
    machine", *Annals of Statistics* 29(5), 2001.

    T. Chen and C. Guestrin, "XGBoost: a scalable tree boosting system",
    *KDD*, 2016.

    S. Natarajan, T. Khot, K. Kersting, B. Gutmann and J. Shavlik,
    "Gradient-based boosting for statistical relational learning: the
    relational dependency network case", *Machine Learning* 86, 2012.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> from sklink.ensemble import RelationalGradientBoostingClassifier
    >>> db, X, y = make_relational_classification(
    ...     300, signal="conditional", output="numpy", random_state=0
    ... )
    >>> model = RelationalGradientBoostingClassifier(
    ...     db, entity="customers", key=0, n_estimators=20, random_state=0
    ... ).fit(X, y)
    >>> model.predict_proba(X).shape
    (300, 2)
    """

    _classification = True

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        loss: Literal["log_loss"] = "log_loss",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        criterion: Literal["newton", "squared_error"] = "newton",
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        max_leaf_nodes: int | None = None,
        l2_regularization: float = 0.0,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 2.0,
        max_search_samples: int | None = 2000,
        leaf_weights: int = 0,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.max_relationship_depth = max_relationship_depth
        self.max_lookup_depth = max_lookup_depth
        self.primitives = primitives
        self.max_conditions = max_conditions
        self.condition_penalty = condition_penalty
        self.max_search_samples = max_search_samples
        self.leaf_weights = leaf_weights
        self.max_bins = max_bins
        self.max_condition_bins = max_condition_bins
        self.max_categories = max_categories
        self.record_candidates = record_candidates
        self.allow_reverse_paths = allow_reverse_paths
        self.handle_unknown_entity = handle_unknown_entity
        self.random_state = random_state
        self.verbose = verbose

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        out = _check_target(y, n)
        check_classification_targets(out)
        self.classes_, codes = np.unique(out, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        return codes.astype(np.int64)

    def _make_loss(self, y: np.ndarray) -> _Loss:
        if self.loss != "log_loss":
            raise ValueError(f"loss must be 'log_loss', got {self.loss!r}.")
        if self.n_classes_ < 2:
            raise ValueError(
                "The training data has 1 class; a classifier needs at least 2."
            )
        if self.n_classes_ == 2:
            return _BinomialLogLoss()
        return _MultinomialLogLoss(self.n_classes_)

    @with_callbacks
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Fit the boosted trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Class labels.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. A row of weight zero is ignored as if it were not
            in ``X``; integer weights are equivalent to repeated rows.

        Returns
        -------
        self : RelationalGradientBoostingClassifier
            Fitted estimator.
        """
        return self._fit_boosting(X, y, sample_weight)

    def decision_function(self, X: Any) -> np.ndarray:
        """Raw scores: log-odds of the second class, or one score per class.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        score : ndarray of shape (n_samples,) or (n_samples, n_classes)
            One column for two classes, one per class otherwise.
        """
        raw = self._raw(X)
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def staged_decision_function(self, X: Any) -> Iterator[np.ndarray]:
        """Raw scores after each iteration (see :meth:`decision_function`).

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Yields
        ------
        score : ndarray of shape (n_samples,) or (n_samples, n_classes)
            Raw scores after each iteration.
        """
        for raw in self._staged_raw(X):
            yield raw[:, 0] if raw.shape[1] == 1 else raw

    def _proba(self, raw: np.ndarray) -> np.ndarray:
        if raw.shape[1] == 1:
            p = expit(raw[:, 0])
            return np.column_stack((1 - p, p))
        return np.exp(raw - logsumexp(raw, axis=1, keepdims=True))  # type: ignore[no-any-return]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Probability of each class, in the order of ``classes_``.
        """
        return self._proba(self._raw(X))

    def predict_log_proba(self, X: Any) -> np.ndarray:
        """Logarithm of the class probabilities.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Log probability of each class, in the order of ``classes_``.
        """
        raw = self._raw(X)
        if raw.shape[1] == 1:
            f = raw[:, 0]
            return np.column_stack((-np.logaddexp(0.0, f), -np.logaddexp(0.0, -f)))
        return raw - logsumexp(raw, axis=1, keepdims=True)  # type: ignore[no-any-return]

    def predict(self, X: Any) -> np.ndarray:
        """Most probable class.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        proba = self._proba(self._raw(X))
        return self.classes_[np.argmax(proba, axis=1)]

    def staged_predict_proba(self, X: Any) -> Iterator[np.ndarray]:
        """Class probabilities after each iteration.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Yields
        ------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities after each iteration.
        """
        for raw in self._staged_raw(X):
            yield self._proba(raw)

    def staged_predict(self, X: Any) -> Iterator[np.ndarray]:
        """Predicted classes after each iteration.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Yields
        ------
        y : ndarray of shape (n_samples,)
            Predicted class labels after each iteration.
        """
        for raw in self._staged_raw(X):
            yield self.classes_[np.argmax(self._proba(raw), axis=1)]


class RelationalGradientBoostingRegressor(
    RegressorMixin,  # type: ignore[misc]
    BaseRelationalGradientBoosting,
):
    """Gradient boosting of relational decision trees for regression.

    Each iteration fits a :class:`~sklink.tree.RelationalDecisionTreeRegressor`
    to the negative gradient of the loss and sets every leaf to the constant
    that minimizes the loss over its training rows, as
    :class:`sklearn.ensemble.GradientBoostingRegressor` does; for the squared
    error, ``l2_regularization`` shrinks the leaves as in XGBoost and
    LightGBM. The trees ask questions about aggregates of related tables,
    optionally under learned conditions. Candidate expressions are evaluated
    and binned once for the whole fit and shared by all trees. With
    ``database=None`` it is a standard gradient boosting regressor on the
    columns of ``X``.

    Parameters
    ----------
    database : Database, default=None
        Related tables. ``None`` gives a standard boosting model on ``X``.
    entity : str, default=None
        Table whose rows are the samples; required with a database.
    key : str, int or sequence, default=None
        Column(s) of ``X`` holding the entity key.
    time : str or int, default=None
        Column of ``X`` with the cutoff of each sample; ``None`` is static.
    loss : {"squared_error", "absolute_error", "huber", "quantile"}, \
            default="squared_error"
        Loss to optimize. ``"huber"`` is quadratic below the ``alpha``-quantile
        of the absolute residuals of each iteration and linear above it;
        ``"quantile"`` predicts the ``alpha``-quantile.
    learning_rate : float, default=0.1
        Shrinkage of the contribution of each tree.
    n_estimators : int, default=100
        Number of boosting iterations.
    subsample : float, default=1.0
        Fraction of the training rows, drawn without replacement, that each
        iteration fits its tree on (stochastic gradient boosting).
    criterion : {"newton", "squared_error"}, default="newton"
        How the trees are fitted. For the squared error both give the same
        trees, and ``"newton"`` allows ``l2_regularization``. The absolute,
        Huber and quantile losses have no useful Hessian: their trees always
        fit the gradient, as scikit-learn's do.
    min_samples_split : int or float, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number of samples in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight in each leaf.
    max_depth : int or None, default=3
        Maximum depth of each tree.
    min_impurity_decrease : float, default=0.0
        A node is split only if the weighted impurity decrease reaches this.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of candidate groups tried at each node (see the tree).
    max_leaf_nodes : int, default=None
        Grow each tree best-first with at most this many leaves.
    l2_regularization : float, default=0.0
        L2 penalty on the leaf values: each leaf takes ``sum(w * r) /
        (sum(w) + l2)`` of the residuals ``r`` of its samples, splits
        maximize the matching gain, and a node splits only when that gain
        is positive. ``l2`` counts in sample weight, as in XGBoost, LightGBM
        and :class:`~sklearn.ensemble.HistGradientBoostingRegressor`: integer
        weights count as repeated rows, and scaling all the weights by ``c``
        needs ``c * l2`` for the same model. Only with the squared error and
        ``criterion="newton"``. The Numba kernels score the penalized
        splits too (see the ``tree_kernels`` option of
        :func:`sklink.set_config`).
    alpha : float, default=0.9
        Quantile of the ``"quantile"`` loss, and quantile of the absolute
        residuals where the ``"huber"`` loss turns linear. In ``(0, 1)``.
    validation_fraction : float, default=0.1
        Fraction of the rows set aside to decide early stopping; used only
        when ``n_iter_no_change`` is set.
    n_iter_no_change : int, default=None
        Stop when the validation loss has not improved by ``tol`` in this many
        iterations. ``None`` fits ``n_estimators`` iterations on all rows.
    tol : float, default=1e-4
        Minimum improvement of the validation loss for early stopping.
    max_relationship_depth : int, default=2
        Maximum number of relationship hops of a path.
    max_lookup_depth : int, default=1
        Maximum number of lookups (many-to-one steps after the last table of a path,
        not counted by ``max_relationship_depth``) from the rows a path aggregates
        to the columns its conditions read and that are aggregated without
        conditions, such as ``mean(orders.order_items.products.price)`` (see the
        tree).
    primitives : "default" or sequence of str, default="default"
        Primitives of the unconditioned aggregates.
    max_conditions : int, default=2
        Conditions learned inside an aggregate: 0, 1 or 2. With 2, the second
        condition is searched for the best first one, such as
        ``count(orders[amount > 100.0 & type == 'express'])``; 1 fits faster.
    condition_penalty : float, default=2.0
        Gain each learned condition must pay before it is chosen: this value
        times the gain one condition makes by chance at the node (the node
        impurity for the Gini index and the squared error, a constant for the
        entropy, times the mean sample weight per row) and the log of the number
        of conditions its path offers. The best of many conditions gains by
        chance alone, so this Bonferroni-style correction keeps conditions that
        only fit noise out of small nodes; a question whose conditions do not
        pay for themselves is not asked. Improvements and importances stay the
        impurity decrease itself. Higher values prefer aggregates without
        conditions on small or noisy data; ``0`` disables it.
    max_search_samples : int or None, default=2000
        Samples on which a node searches its aggregates with learned
        conditions. A node with more samples searches them on this many, drawn
        at random once per tree, with the leaf limits scaled to that share,
        then scores the best few on all its samples, so that the condition
        search costs the same at any size of the data. With
        ``record_candidates``, such a node records only those few among the
        questions with learned conditions. Lower values fit faster on large data;
        ``None`` searches on all samples.
    leaf_weights : int, default=0
        Depth, from 0 (none) to 4, of a small tree over the rows of each path
        whose leaf weights are candidates, as in getML's Relboost. Each
        boosting tree fits one such tree per path, at the first node that
        searches the path (the root, unless ``max_features`` leaves the path
        out there) and on a random half of the node's samples: the rows carry
        the working response of their sample, and the sum and the mean of the
        leaf weights of each sample's rows are then candidate questions at
        every node, each split paying
        ``condition_penalty`` like a learned condition. Such a question is a
        :class:`~sklink.expressions.LeafSum`, as
        ``mean_weights(orders: +0.4 [type == 'pickup'] -0.1 [type in
        ('economy', 'express', 'standard')])``.
    max_bins : int, default=255
        Thresholds per base feature.
    max_condition_bins : int, default=32
        Candidate cuts per numeric condition column before refinement.
    max_categories : int, default=32
        Most frequent categories tried in ``==`` conditions. A categorical
        column with more categories among the reachable rows also gets
        conditions on sets of categories, as in
        :class:`~sklink.tree.RelationalDecisionTreeRegressor`, ranked for
        each tree by the mean residual (negative gradient) of its iteration.
    record_candidates : int, default=0
        Number of best questions each tree keeps for each split node, in
        ``tree_.candidates`` of its estimator, for
        :class:`~sklink.plotting.SearchDisplay` (see the tree). ``0`` keeps
        none.
    allow_reverse_paths : bool, default=False
        Allow paths that read rows of other entities through shared tables.
    handle_unknown_entity : {"error", "empty"}, default="error"
        What to do with keys that are not in the entity table.
    random_state : int, RandomState or None, default=None
        Controls ``subsample``, the sampling of ``max_features``, the samples
        drawn for ``max_search_samples`` and the early-stopping split.
    verbose : int, default=0
        Print the losses of every iteration when positive.

    Attributes
    ----------
    estimators_ : ndarray of RelationalDecisionTreeRegressor of shape (n_estimators_, 1)
        Fitted trees. Their leaf values are steps before the learning rate.
    n_estimators_ : int
        Number of iterations fitted.
    train_score_ : ndarray of shape (n_estimators_,)
        Mean loss of the training rows of each iteration after it: the mean
        squared error, mean absolute error, mean Huber loss or mean pinball
        loss.
    validation_score_ : ndarray of shape (n_estimators_,)
        Mean loss of the validation rows after each iteration; only with
        ``n_iter_no_change``.
    expressions_ : tuple of Expression
        Distinct questions used by all trees.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Impurity-based importance per column of ``X``: the unnormalized
        importances of the trees, averaged and normalized to sum to one, as
        in scikit-learn's gradient boosting.
    expression_importances_ : dict
        Importance per canonical expression name, computed in the same way,
        in decreasing order.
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
    sklink.ensemble.RelationalRandomForestRegressor : Averages deep trees
        grown independently on bootstrap samples.

    Notes
    -----
    With scikit-learn 1.9 or later the model supports scikit-learn's
    experimental callbacks: the ``"fit"`` task has ``n_estimators`` subtasks
    named ``"iteration"``, and a true return of ``on_fit_task_end`` for one of
    them stops the fit after that iteration.

    References
    ----------
    J. H. Friedman, "Greedy function approximation: a gradient boosting
    machine", *Annals of Statistics* 29(5), 2001.

    Examples
    --------
    >>> from sklink.datasets import make_relational_regression
    >>> from sklink.ensemble import RelationalGradientBoostingRegressor
    >>> db, X, y = make_relational_regression(300, output="numpy", random_state=0)
    >>> model = RelationalGradientBoostingRegressor(
    ...     db, entity="customers", key=0, n_estimators=20, random_state=0
    ... ).fit(X, y)
    >>> model.predict(X).shape
    (300,)
    """

    def __init__(
        self,
        database: Database | None = None,
        *,
        entity: str | None = None,
        key: str | int | Sequence[str | int] | None = None,
        time: str | int | None = None,
        loss: Literal[
            "squared_error", "absolute_error", "huber", "quantile"
        ] = "squared_error",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        criterion: Literal["newton", "squared_error"] = "newton",
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = None,
        max_leaf_nodes: int | None = None,
        l2_regularization: float = 0.0,
        alpha: float = 0.9,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        max_relationship_depth: int = 2,
        max_lookup_depth: int = 1,
        primitives: Literal["default"] | Sequence[str] = "default",
        max_conditions: int = 2,
        condition_penalty: float = 2.0,
        max_search_samples: int | None = 2000,
        leaf_weights: int = 0,
        max_bins: int = 255,
        max_condition_bins: int = 32,
        max_categories: int = 32,
        record_candidates: int = 0,
        allow_reverse_paths: bool = False,
        handle_unknown_entity: Literal["error", "empty"] = "error",
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            database,
            entity=entity,
            key=key,
            time=time,
            loss=loss,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            criterion=criterion,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            alpha=alpha,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            max_relationship_depth=max_relationship_depth,
            max_lookup_depth=max_lookup_depth,
            primitives=primitives,
            max_conditions=max_conditions,
            condition_penalty=condition_penalty,
            max_search_samples=max_search_samples,
            leaf_weights=leaf_weights,
            max_bins=max_bins,
            max_condition_bins=max_condition_bins,
            max_categories=max_categories,
            record_candidates=record_candidates,
            allow_reverse_paths=allow_reverse_paths,
            handle_unknown_entity=handle_unknown_entity,
            random_state=random_state,
            verbose=verbose,
        )

    def _check_y(self, y: Any, n: int) -> np.ndarray:
        return _check_target(y, n, numeric=True)

    def _make_loss(self, y: np.ndarray) -> _Loss:
        losses = ("squared_error", "absolute_error", "huber", "quantile")
        if self.loss not in losses:
            raise ValueError(f"loss must be one of {list(losses)}, got {self.loss!r}.")
        if self.loss in {"huber", "quantile"} and not (
            _is_real(self.alpha) and 0.0 < float(self.alpha) < 1.0
        ):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha!r}.")
        if self.loss == "squared_error":
            return _SquaredError()
        if self.loss == "absolute_error":
            return _AbsoluteError()
        if self.loss == "huber":
            return _Huber(float(self.alpha))
        return _Quantile(float(self.alpha))

    @with_callbacks
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """Fit the boosted trees.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table: entity key, optional cutoff and sample features.
        y : array-like of shape (n_samples,)
            Target values.
        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. A row of weight zero is ignored as if it were not
            in ``X``; integer weights are equivalent to repeated rows.

        Returns
        -------
        self : RelationalGradientBoostingRegressor
            Fitted estimator.
        """
        return self._fit_boosting(X, y, sample_weight)

    def predict(self, X: Any) -> np.ndarray:
        """Predicted values.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Predicted values.
        """
        return self._raw(X)[:, 0]

    def apply(self, X: Any) -> npt.NDArray[np.int64]:
        """Leaf index of every sample in every tree.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples, n_estimators_)
            Leaf of each sample in each tree, as
            :meth:`sklearn.ensemble.GradientBoostingRegressor.apply` returns it.
        """
        return super().apply(X)[:, :, 0]

    def staged_predict(self, X: Any) -> Iterator[np.ndarray]:
        """Predicted values after each iteration.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the same columns as in ``fit``.

        Yields
        ------
        y : ndarray of shape (n_samples,)
            Predicted values after each iteration.
        """
        for raw in self._staged_raw(X):
            yield raw[:, 0]
