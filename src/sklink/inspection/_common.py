"""Shared helpers of :mod:`sklink.inspection`: unwrapping, checks and JSON values."""

import datetime as dt
import math
import numbers
from typing import Any

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from sklink.compose import TransformedTablesEstimator
from sklink.database import Database, DetachedDatabase, Schema
from sklink.ensemble._forest import BaseRelationalForest
from sklink.ensemble._gb import BaseRelationalGradientBoosting
from sklink.expressions import Aggregate, Expression, SampleFeature, output_type
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import get_primitive
from sklink.tree._classes import BaseRelationalTree

__all__ = [
    "BOOSTINGS",
    "FORESTS",
    "IMPORTANCE_MODELS",
    "MODELS",
    "TREES",
    "check_int",
    "expression_type",
    "flatten_steps",
    "jsonable",
    "label",
    "requires_time",
    "resolve",
]

TREES = (BaseRelationalTree,)
FORESTS = (BaseRelationalForest,)
MODELS = (BaseRelationalTree, BaseRelationalForest)
BOOSTINGS = (BaseRelationalGradientBoosting,)
# Models whose importances and expressions are read by name; boosting is not
# in MODELS because the tree and forest figures walk forests or single trees.
IMPORTANCE_MODELS = (*MODELS, *BOOSTINGS)
_SEARCHES = (GridSearchCV, RandomizedSearchCV)

_NAMES = {
    BaseRelationalTree: (
        "RelationalDecisionTreeClassifier",
        "RelationalDecisionTreeRegressor",
        "RelationalClusteringTree",
    ),
    BaseRelationalForest: (
        "RelationalRandomForestClassifier",
        "RelationalRandomForestRegressor",
    ),
    BaseRelationalGradientBoosting: (
        "RelationalGradientBoostingClassifier",
        "RelationalGradientBoostingRegressor",
    ),
    RelationalFeaturizer: ("RelationalFeaturizer",),
}


def resolve(
    estimator: Any, accepted: tuple[type, ...], function: str
) -> tuple[Any, list[Any]]:
    """Return the fitted relational estimator inside ``estimator``.

    A :class:`~sklearn.pipeline.Pipeline` is replaced by its last step and a
    fitted search by its ``best_estimator_``, recursively. Where ``accepted``
    holds :class:`RelationalFeaturizer`, a pipeline whose steps, once nested
    pipelines and searches are unwrapped (see :func:`flatten_steps`), hold one
    featurizer and end with a model that is not relational, such as a
    scikit-learn model, is replaced by that featurizer. The second value
    holds the transformers that come before the estimator in pipelines, in
    order, so that :func:`explain` can apply them to ``X``.

    Raises
    ------
    TypeError
        If the estimator, once unwrapped, is not one of ``accepted``.
    NotFittedError
        If it is not fitted.
    """
    before: list[Any] = []
    current = estimator
    while True:
        if isinstance(current, Pipeline):
            if RelationalFeaturizer in accepted:
                flat = flatten_steps(current, function)
                featurizers = [
                    i
                    for i, s in enumerate(flat[:-1])
                    if isinstance(s, RelationalFeaturizer)
                ]
                if len(featurizers) == 1 and not isinstance(flat[-1], accepted):
                    # A featurizer in front of a scikit-learn model: what the
                    # pipeline reads from the database is what it reads.
                    before.extend(flat[: featurizers[0]])
                    current = flat[featurizers[0]]
                    break
            steps = [s for _, s in current.steps]
            before.extend(s for s in steps[:-1] if s not in (None, "passthrough"))
            current = steps[-1]
        elif isinstance(current, TransformedTablesEstimator):
            current = current._fitted_estimator()
        elif isinstance(current, _SEARCHES):
            current = _best_estimator(current, function)
        else:
            break
    if not isinstance(current, accepted):
        names = [n for cls in accepted for n in _NAMES.get(cls, (cls.__name__,))]
        raise TypeError(
            f"{function} accepts {', '.join(names)}, a Pipeline whose last step is "
            "one of them"
            + (
                ", a Pipeline that holds one RelationalFeaturizer in front of a "
                "scikit-learn model"
                if RelationalFeaturizer in accepted
                else ""
            )
            + ", or a fitted GridSearchCV or RandomizedSearchCV over them; "
            f"got {type(current).__name__}." + _boosting_hint(current, accepted)
        )
    check_is_fitted(current)
    return current, before


def flatten_steps(estimator: Any, function: str) -> list[Any]:
    """Return the steps of ``estimator`` in the order they apply to ``X``.

    Nested pipelines are expanded and fitted searches replaced by their
    ``best_estimator_``; ``None`` and ``"passthrough"`` steps are left out.
    Any other estimator is a single step.

    Raises
    ------
    NotFittedError
        If a search is not fitted.
    ValueError
        If a search was fitted with ``refit=False``.
    """
    if isinstance(estimator, Pipeline):
        return [
            step
            for _, inner in estimator.steps
            if inner not in (None, "passthrough")
            for step in flatten_steps(inner, function)
        ]
    if isinstance(estimator, _SEARCHES):
        return flatten_steps(_best_estimator(estimator, function), function)
    return [estimator]


def _best_estimator(search: Any, function: str) -> Any:
    """Return ``best_estimator_`` of a fitted search."""
    check_is_fitted(search)
    if not hasattr(search, "best_estimator_"):
        raise ValueError(
            f"{function} needs the best_estimator_ of "
            f"{type(search).__name__}; fit it with refit=True."
        )
    return search.best_estimator_


def _boosting_hint(model: Any, accepted: tuple[type, ...]) -> str:
    """Where a gradient boosting model is accepted, when ``accepted`` excludes it."""
    if not isinstance(model, BOOSTINGS) or any(
        issubclass(cls, BOOSTINGS) for cls in accepted
    ):
        return ""
    return (
        " Gradient boosting models work with explain, aggregate_importances, "
        "describe_expressions, export_dict, export_json, ExplanationDisplay, "
        "ForestDisplay and ImportanceDisplay; each entry of their estimators_ is a "
        "RelationalDecisionTreeRegressor, which TreeDisplay draws."
    )


def check_int(value: Any, name: str, minimum: int) -> None:
    """Raise ``ValueError`` unless ``value`` is ``None`` or an int >= ``minimum``."""
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be None or an int >= {minimum}, got {value!r}.")


def expression_type(estimator: Any, expression: Expression) -> str:
    """Semantic type of the value of ``expression`` in a fitted estimator."""
    if isinstance(expression, SampleFeature):
        return "categorical" if expression.name in estimator.categories_ else "numeric"
    return output_type(expression, estimator.schema_, estimator.entity)


def requires_time(expression: Expression) -> bool:
    """Whether evaluating ``expression`` needs the sample cutoffs."""
    if not isinstance(expression, Aggregate):
        return False
    return bool(
        get_primitive(expression.primitive).requires_time
        or expression.window is not None
    )


def label(value: Any) -> Any:
    """Return a category label or a scalar as a plain Python value."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    return value


def jsonable(value: Any) -> Any:
    """Describe a parameter value with JSON types only.

    Databases become the names of their tables (the full schema is exported
    separately); objects without a JSON form, such as a ``RandomState``,
    become ``{"type": <class name>}``. Non-finite floats become strings.
    """
    if isinstance(value, Database | DetachedDatabase):
        return {"type": "Database", "tables": list(value.schema.table_names)}
    if isinstance(value, Schema):
        return value.to_dict()
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return {"type": type(value).__name__}
