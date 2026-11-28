"""Per-sample explanations: decision paths of trees, expression use of forests."""

import math
from typing import Any

import numpy as np
from sklearn.base import is_classifier

from sklink.database import DetachedDatabase
from sklink.exceptions import DetachedDatabaseError
from sklink.inspection._common import FORESTS, MODELS, check_int, label, resolve

__all__ = ["explain"]


def explain(
    estimator: Any, X: Any, *, max_samples: int | None = 10
) -> list[dict[str, Any]]:
    """Explain the predictions of a relational tree or forest for some samples.

    For a tree, each sample gets its decision path: the questions asked from
    the root to its leaf, with the value of each expression computed for that
    sample, the threshold or categories of the question and the branch taken.
    For a forest, each sample gets the expressions its paths use across the
    trees, each weighted by the fraction of training samples that reached the
    node, instead of one path per tree.

    This is the only function of scikit-link that returns values derived from
    the data, because it is asked to: the values of the samples in ``X``. It
    never logs them.

    Parameters
    ----------
    estimator : relational tree or forest
        A fitted relational tree or forest, a
        :class:`~sklearn.pipeline.Pipeline` ending with one (the previous steps
        transform ``X`` first), or a fitted search whose ``best_estimator_`` is
        one. It needs its database: a detached model must be rebound.
    X : DataFrame or array-like of shape (n_samples, n_columns)
        Population table with the same columns as in ``fit``.
    max_samples : int or None, default=10
        Explain only the first ``max_samples`` rows of ``X``; ``None``
        explains every row.

    Returns
    -------
    explanations : list of dict
        One dictionary per explained row, with JSON values only. Common keys
        are ``"sample"`` (row position in ``X``), ``"prediction"`` and
        ``"value"`` (class probabilities in the order of ``classes_``, or the
        predicted value, as a list).

        For a tree, ``"leaf"`` is the node reached and ``"path"`` lists one step
        per question, with keys ``"node"``, ``"expression"`` (canonical name),
        ``"value"`` (category labels for categorical expressions; ``None`` when
        missing or not seen in ``fit``), ``"missing"``, ``"threshold"`` (numeric
        questions), ``"categories"`` (the labels that go left, categorical
        questions), ``"operator"`` (``"<="``, ``">"``, ``"in"``, ``"not in"``,
        ``"is not missing"`` or ``"is missing"``; a missing value always reads
        ``"is missing"`` and takes the branch the tree learned for missing
        values) and ``"branch"`` (``"left"`` or ``"right"``).

        For a forest, ``"contributions"`` lists the expressions used along the
        sample's paths, most used first, with keys ``"expression"``,
        ``"value"``, ``"contribution"`` (fraction of the total, summing to 1)
        and ``"n_trees"`` (number of trees whose path asks about it).

    Raises
    ------
    sklink.exceptions.DetachedDatabaseError
        If the model was detached from its database.
    TypeError
        If ``estimator`` is not a relational tree or forest.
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
    >>> from sklink.inspection import explain
    >>> [step] = explain(tree, shop.X, max_samples=1)[0]["path"]
    >>> step["expression"], step["value"], step["operator"], step["threshold"]
    ('count(orders)', 5.0, '>', 2.5)
    """
    model, before = resolve(estimator, MODELS, "explain")
    if isinstance(model.database, DetachedDatabase):
        raise DetachedDatabaseError(
            "explain evaluates expressions on the database, and this model was "
            "detached from it. Call sklink.rebind(model, database) first."
        )
    check_int(max_samples, "max_samples", 1)
    if max_samples is not None:
        X = X.iloc[: int(max_samples)] if hasattr(X, "iloc") else X[: int(max_samples)]
    for step in before:
        X = step.transform(X)
    if isinstance(model, FORESTS):
        values = model._values(X)
        return _explain_forest(model, values)
    values = model._expression_values(X)
    return _explain_tree(model, values)


def _decoded(model: Any, values: np.ndarray, index: int) -> Any:
    """Value of expression ``index`` for one sample as a label or float."""
    value = float(values[index])
    if math.isnan(value):
        return None
    name = model.expressions_[index].name
    vocabulary = model.categories_.get(name)
    if vocabulary is not None:
        return label(vocabulary[int(value)])
    return value


def _prediction(model: Any, leaf_value: np.ndarray, leaf: int | None = None) -> Any:
    if leaf is not None and hasattr(model, "leaf_to_cluster_"):
        # A clustering tree predicts the cluster of the leaf; its value is the
        # centroid of the leaf in the embedding space.
        return int(model.leaf_to_cluster_[leaf])
    if is_classifier(model):
        return label(model.classes_[int(np.argmax(leaf_value))])
    return float(leaf_value[0])


def _explain_tree(model: Any, values: np.ndarray) -> list[dict[str, Any]]:
    structure = model.tree_
    out = []
    for i in range(values.shape[0]):
        row = values[i]
        node = 0
        path = []
        while structure.children_left[node] != -1:
            index = int(structure.expression[node])
            raw = row[index : index + 1]
            go_left = bool(structure.go_left(node, raw)[0])
            missing = bool(np.isnan(raw[0]))
            step: dict[str, Any] = {
                "node": node,
                "expression": model.expressions_[index].name,
                "value": _decoded(model, row, index),
                "missing": missing,
                "threshold": None,
                "categories": None,
            }
            threshold = float(structure.threshold[node])
            if structure.is_categorical[node]:
                vocabulary = model.categories_[step["expression"]]
                codes = np.asarray(structure.categories_left[node], dtype=np.int64)
                step["categories"] = [label(v) for v in vocabulary[codes].tolist()]
                step["operator"] = "in" if go_left else "not in"
            elif math.isinf(threshold):
                step["operator"] = "is not missing" if go_left else "is missing"
            else:
                step["threshold"] = threshold
                step["operator"] = "<=" if go_left else ">"
            if missing:
                step["operator"] = "is missing"
            step["branch"] = "left" if go_left else "right"
            path.append(step)
            node = int(
                structure.children_left[node]
                if go_left
                else structure.children_right[node]
            )
        leaf_value = structure.value[node, 0, :]
        out.append(
            {
                "sample": i,
                "prediction": _prediction(model, leaf_value, node),
                "value": [float(v) for v in leaf_value],
                "leaf": node,
                "path": path,
            }
        )
    return out


def _explain_forest(model: Any, values: np.ndarray) -> list[dict[str, Any]]:
    n_samples, n_expressions = values.shape
    use = np.zeros((n_samples, n_expressions))
    trees_using = np.zeros((n_samples, n_expressions), dtype=np.int64)
    outputs = []
    for tree, columns in zip(model.estimators_, model._columns, strict=True):
        structure = tree.tree_
        local = values[:, columns]
        samples, nodes = structure.decision_path(local)
        split = structure.children_left[nodes] != -1
        samples, nodes = samples[split], nodes[split]
        expressions = columns[structure.expression[nodes]]
        weight = structure.weighted_n_node_samples
        np.add.at(use, (samples, expressions), weight[nodes] / weight[0])
        seen = np.zeros((n_samples, n_expressions), dtype=bool)
        seen[samples, expressions] = True
        trees_using += seen
        outputs.append(structure.value[structure.apply(local), 0, :])
    mean = np.mean(outputs, axis=0)
    out = []
    for i in range(n_samples):
        total_use = use[i].sum()
        order = sorted(
            np.flatnonzero(use[i] > 0).tolist(),
            key=lambda j: (-use[i, j], model.expressions_[j].name),
        )
        out.append(
            {
                "sample": i,
                "prediction": _prediction(model, mean[i]),
                "value": [float(v) for v in mean[i]],
                "contributions": [
                    {
                        "expression": model.expressions_[j].name,
                        "value": _decoded(model, values[i], j),
                        "contribution": float(use[i, j] / total_use),
                        "n_trees": int(trees_using[i, j]),
                    }
                    for j in order
                ],
            }
        )
    return out
