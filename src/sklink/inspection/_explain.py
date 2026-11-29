"""Per-sample explanations: decision paths of trees, expression use of ensembles."""

import math
from typing import Any

import numpy as np
from sklearn.base import is_classifier

from sklink.database import DetachedDatabase
from sklink.exceptions import DetachedDatabaseError
from sklink.inspection._common import (
    BOOSTINGS,
    FORESTS,
    MODELS,
    check_int,
    label,
    resolve,
)

__all__ = ["explain"]


def explain(
    estimator: Any, X: Any, *, max_samples: int | None = 10
) -> list[dict[str, Any]]:
    """Explain the predictions of a relational tree or ensemble for some samples.

    For a tree, each sample gets its decision path: the questions asked from
    the root to its leaf, with the value of each expression computed for that
    sample, the threshold or categories of the question and the branch taken.
    For a forest, each sample gets the expressions its paths use across the
    trees, each weighted by the fraction of training samples that reached the
    node, instead of one path per tree. A gradient boosting model gets the
    same, and also the signed effect of each expression on its raw
    prediction, which add up to that prediction exactly.

    This is the only function of scikit-link that returns values derived from
    the data, because it is asked to: the values of the samples in ``X``. It
    never logs them.

    Parameters
    ----------
    estimator : relational tree, forest or gradient boosting model
        A fitted relational tree, forest or gradient boosting model, a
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

        For a clustering tree, ``"prediction"`` and ``"cluster"`` are the
        cluster of the sample and ``"value"`` the center of its leaf in the
        space of ``embedding_feature_names_``.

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

        For a gradient boosting model, the contributions are those of a forest,
        and each also has ``"effect"``: what the questions about the expression
        added to the raw prediction along the sample's paths, scaled by the
        learning rate, one entry per tree of an iteration (per class for more
        than two classes). The raw prediction is ``decision_function`` for a
        classifier (the log-odds of the last class for two classes, one score
        per class for more) and the prediction itself for a regressor.
        ``"baseline"`` is the raw prediction before any question (the initial
        prediction plus the mean step of each tree over its training rows), and
        ``"baseline"`` plus the sum of the effects equals ``"raw"``, the raw
        prediction of the sample. This is the decomposition of Saabas (2014)
        along the decision paths.

    Raises
    ------
    sklink.exceptions.DetachedDatabaseError
        If the model was detached from its database.
    TypeError
        If ``estimator`` is not a relational tree, forest or gradient boosting
        model.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    See Also
    --------
    sklink.plotting.ExplanationDisplay : Draw the explanation of one sample.
    sklink.inspection.export_text : The rules of the whole tree.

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
    model, before = resolve(estimator, (*MODELS, *BOOSTINGS), "explain")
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
    if isinstance(model, BOOSTINGS):
        return _explain_boosting(model, model._values(X))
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
        entry = {
            "sample": i,
            "prediction": _prediction(model, leaf_value, node),
            "value": [float(v) for v in leaf_value],
            "leaf": node,
            "path": path,
        }
        if hasattr(model, "leaf_to_cluster_"):
            entry["cluster"] = entry["prediction"]
        out.append(entry)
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


def _expected_steps(structure: Any) -> np.ndarray:
    """Step of every node: the mean leaf step below it, weighted by the samples.

    Only the leaves of a boosting tree hold the step of the loss; a split node
    keeps the mean negative gradient of its rows, which is on another scale
    than the step for every loss but the squared error, or, in a Newton
    tree, its own Newton step, which weighs its rows by their Hessians.
    """
    left, right = structure.children_left, structure.children_right
    weight = structure.weighted_n_node_samples
    value = np.array(structure.value[:, 0, 0], dtype=float)
    order = [0]
    for node in order:
        if left[node] != -1:
            order.extend((int(left[node]), int(right[node])))
    for node in reversed(order):
        if left[node] != -1:
            a, b = left[node], right[node]
            total = weight[a] + weight[b]
            if total > 0:
                value[node] = (weight[a] * value[a] + weight[b] * value[b]) / total
    return value


def _explain_boosting(model: Any, values: np.ndarray) -> list[dict[str, Any]]:
    n_samples, n_expressions = values.shape
    n_trees = model.estimators_.shape[1]
    rate = float(model.learning_rate)
    use = np.zeros((n_samples, n_expressions))
    trees_using = np.zeros((n_samples, n_expressions), dtype=np.int64)
    effect = np.zeros((n_samples, n_expressions, n_trees))
    baseline = np.array(model._baseline, dtype=float).reshape(n_trees)
    raw = np.tile(baseline, (n_samples, 1))
    baseline = baseline.copy()
    trees = zip(model.estimators_.ravel(), model._columns, strict=True)
    for t, (tree, columns) in enumerate(trees):
        k = t % n_trees
        structure = tree.tree_
        local = values[:, columns]
        value = _expected_steps(structure)
        # The root value is the mean step of the tree; every other node adds
        # its difference with its parent to the expression its parent asks.
        baseline[k] += rate * value[0]
        parent = np.full(value.shape[0], -1)
        inner = np.flatnonzero(structure.children_left != -1)
        parent[structure.children_left[inner]] = inner
        parent[structure.children_right[inner]] = inner
        samples, nodes = structure.decision_path(local)
        child = parent[nodes] != -1
        samples, nodes = samples[child], nodes[child]
        asked = columns[structure.expression[parent[nodes]]]
        np.add.at(
            effect[:, :, k],
            (samples, asked),
            rate * (value[nodes] - value[parent[nodes]]),
        )
        weight = structure.weighted_n_node_samples
        np.add.at(use, (samples, asked), weight[parent[nodes]] / weight[0])
        seen = np.zeros((n_samples, n_expressions), dtype=bool)
        seen[samples, asked] = True
        trees_using += seen
        raw[:, k] += rate * value[structure.apply(local)]
    if is_classifier(model):
        probabilities = model._proba(raw)
        predictions = model.classes_[np.argmax(probabilities, axis=1)]
        outputs = probabilities
    else:
        predictions = raw[:, 0]
        outputs = raw
    out = []
    for i in range(n_samples):
        total_use = use[i].sum()
        order = sorted(
            np.flatnonzero(use[i] > 0).tolist(),
            key=lambda j: (-use[i, j], model.expressions_[j].name),
        )
        prediction = predictions[i]
        out.append(
            {
                "sample": i,
                "prediction": label(prediction)
                if is_classifier(model)
                else float(prediction),
                "value": [float(v) for v in outputs[i]],
                "raw": [float(v) for v in raw[i]],
                "baseline": [float(v) for v in baseline],
                "contributions": [
                    {
                        "expression": model.expressions_[j].name,
                        "value": _decoded(model, values[i], j),
                        "contribution": float(use[i, j] / total_use),
                        "n_trees": int(trees_using[i, j]),
                        "effect": [float(v) for v in effect[i, j]],
                    }
                    for j in order
                ],
            }
        )
    return out
