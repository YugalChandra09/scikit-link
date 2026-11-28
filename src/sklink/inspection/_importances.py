"""Importances grouped by the parts of expressions, and expression catalogs."""

from typing import Any, Literal

import numpy as np

from sklink.expressions import Aggregate, Expression, SampleFeature
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection._common import (
    BOOSTINGS,
    FORESTS,
    IMPORTANCE_MODELS,
    expression_type,
    jsonable,
    requires_time,
    resolve,
)

__all__ = ["aggregate_importances", "describe_expressions"]

_BY = ("expression", "column", "table", "relationship", "primitive")
#: Key of the population table ``X`` for the columns of ``X`` itself.
POPULATION = "X"
#: Key of the share of expressions that follow no relationship.
NO_RELATIONSHIP = "(none)"


def aggregate_importances(
    estimator: Any,
    *,
    by: Literal["expression", "column", "table", "relationship", "primitive"] = (
        "expression"
    ),
    normalize: bool = True,
) -> dict[str, float]:
    """Group the impurity-based importances of a tree, forest or boosting model.

    The importance of each expression is shared among its parts, so that the
    total is the same whatever ``by`` is:

    - ``"expression"``: per canonical expression name, unchanged.
    - ``"table"``: to the last table of the expression's path, the table of
      the rows it aggregates, even when a condition looks up a column of
      another table (``proportion(orders.order_items[products.category ==
      'toys'])`` counts for ``order_items``); attributes of the entity count
      for the entity table, and columns of ``X`` for ``"X"``.
    - ``"relationship"``: in equal parts among the relationships of the path
      and of the condition lookups; expressions that follow none count for
      ``"(none)"``.
    - ``"column"``: in equal parts among the aggregated column and the columns
      of the conditions, named ``table.column`` after the table that holds
      them (``products.category`` above); a row count without conditions
      counts for ``table.*``, and a column of ``X`` for ``X.column``.
    - ``"primitive"``: to the primitive of the aggregate; attributes count for
      ``"attribute"`` and columns of ``X`` for ``"sample_feature"``.

    Impurity-based importances favour expressions with many possible cuts and
    are computed on the training data.
    :func:`sklearn.inspection.permutation_importance` on held-out data, which
    works with every relational estimator over the columns of ``X``, is less
    biased.

    Parameters
    ----------
    estimator : relational tree, forest or boosting model
        A fitted relational tree, forest or gradient boosting model, a
        :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted search
        whose ``best_estimator_`` is one. A detached model works.
    by : {"expression", "column", "table", "relationship", "primitive"}, \
default="expression"
        How to group the importances.
    normalize : bool, default=True
        ``True`` starts from ``expression_importances_``, which sum to 1.
        ``False`` uses the mean decrease in impurity weighted by the fraction
        of samples of each node (averaged over the trees of a forest or of a
        boosting model), as
        scikit-learn does before normalizing.

    Returns
    -------
    importances : dict of str to float
        Importance of each group, largest first (ties by name).

    Raises
    ------
    ValueError
        If ``by`` is unknown.
    TypeError
        If ``estimator`` is not a relational tree, forest or boosting model.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> from sklink.inspection import aggregate_importances
    >>> aggregate_importances(tree, by="table")
    {'orders': 1.0}
    """
    if by not in _BY:
        raise ValueError(f"by must be one of {list(_BY)}, got {by!r}.")
    model, _ = resolve(estimator, IMPORTANCE_MODELS, "aggregate_importances")
    expressions = {e.name: e for e in model.expressions_}
    if normalize:
        per_expression = dict(model.expression_importances_)
    else:
        if isinstance(model, FORESTS):
            trees = list(model.estimators_)
        elif isinstance(model, BOOSTINGS):
            trees = list(model.estimators_.ravel())
        else:
            trees = [model]
        per_expression = {}
        for tree in trees:
            for name, value in _raw_importances(tree).items():
                per_expression[name] = per_expression.get(name, 0.0) + value / len(
                    trees
                )
    grouped: dict[str, float] = {}
    for name, value in per_expression.items():
        parts = _parts(expressions[name], by, model.entity)
        for part in parts:
            grouped[part] = grouped.get(part, 0.0) + float(value) / len(parts)
    return dict(sorted(grouped.items(), key=lambda item: (-item[1], item[0])))


def _raw_importances(tree: Any) -> dict[str, float]:
    structure = tree.tree_
    out = dict.fromkeys((e.name for e in tree.expressions_), 0.0)
    root = float(structure.weighted_n_node_samples[0])
    if root <= 0:
        return out
    for node in np.flatnonzero(structure.children_left != -1).tolist():
        name = tree.expressions_[int(structure.expression[node])].name
        out[name] += float(structure.improvement[node]) / root
    return out


def _parts(expression: Expression, by: str, entity: str | None) -> list[str]:
    """Return the groups that share the importance of ``expression`` in equal parts."""
    if by == "expression":
        return [expression.name]
    if isinstance(expression, SampleFeature):
        return {
            "table": [POPULATION],
            "relationship": [NO_RELATIONSHIP],
            "column": [f"{POPULATION}.{expression.column}"],
            "primitive": ["sample_feature"],
        }[by]
    assert entity is not None
    table = expression.path.last_table(entity)
    if by == "table":
        return [table]
    if by == "relationship":
        hops = list(expression.path.hops)
        if isinstance(expression, Aggregate):
            hops += [h for c in expression.where for h in c.lookup.hops]
        names = list(dict.fromkeys(h.relationship for h in hops))
        return names or [NO_RELATIONSHIP]
    if by == "primitive":
        return [
            expression.primitive if isinstance(expression, Aggregate) else "attribute"
        ]
    columns = sorted(f"{t}.{c}" for t, c in expression.columns(entity))
    return columns or [f"{table}.*"]


def describe_expressions(estimator: Any) -> list[dict[str, Any]]:
    """List what each expression of a fitted model reads from the database.

    Use it to audit which tables, relationships and columns a featurizer, a
    tree, a forest or a boosting model depends on.

    Parameters
    ----------
    estimator : RelationalFeaturizer, relational tree, forest or boosting model
        A fitted estimator, a :class:`~sklearn.pipeline.Pipeline` ending with
        one, or a fitted search whose ``best_estimator_`` is one. A detached
        model works.

    Returns
    -------
    expressions : list of dict
        One dictionary per entry of ``expressions_``, in order, with keys
        ``"name"`` (canonical name), ``"kind"`` (``"sample_feature"``,
        ``"attribute"`` or ``"aggregate"``), ``"primitive"`` (``None`` unless
        an aggregate), ``"table"`` (last table of the path; ``None`` for
        columns of ``X``), ``"path"`` (relationship names, in order),
        ``"column"``, ``"conditions"`` (dictionaries with ``"table"`` and
        ``"column"`` of the column the condition reads, ``"op"``, ``"value"``
        and ``"lookup"``, the relationships followed from the last table of
        the path to that column, empty for a column of that table),
        ``"window"`` (seconds or ``None``),
        ``"output_type"`` and ``"requires_time"``.

    Raises
    ------
    TypeError
        If ``estimator`` is not a featurizer, tree, forest or boosting model.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> from sklink.inspection import describe_expressions
    >>> [entry] = describe_expressions(tree)
    >>> entry["name"], entry["table"], entry["path"]
    ('count(orders)', 'orders', ['orders.customer_id->customers'])
    """
    model, _ = resolve(
        estimator, (RelationalFeaturizer, *IMPORTANCE_MODELS), "describe_expressions"
    )
    entity = model.entity
    out = []
    for expression in model.expressions_:
        entry: dict[str, Any] = {
            "name": expression.name,
            "kind": expression.to_dict()["kind"],
            "primitive": None,
            "table": None,
            "path": [],
            "column": None,
            "conditions": [],
            "window": None,
            "output_type": expression_type(model, expression),
            "requires_time": requires_time(expression),
        }
        if isinstance(expression, SampleFeature):
            entry["column"] = expression.column
        else:
            entry["table"] = expression.path.last_table(entity)
            entry["path"] = [h.relationship for h in expression.path.hops]
            entry["column"] = expression.column
        if isinstance(expression, Aggregate):
            entry["primitive"] = expression.primitive
            table = expression.path.last_table(entity)
            entry["conditions"] = [
                {
                    "table": c.table(table),
                    "column": c.column,
                    "op": c.op,
                    "value": jsonable(c.value),
                    "lookup": [h.relationship for h in c.lookup.hops],
                }
                for c in expression.where
            ]
            if expression.window is not None:
                entry["window"] = expression.window.duration.total_seconds()
        out.append(entry)
    return out
