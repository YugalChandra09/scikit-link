"""Text and dictionary exports of relational trees, forests and boosting models."""

import json
import math
import os
from collections.abc import Sequence
from io import StringIO
from typing import Any

import numpy as np
from sklearn.base import is_classifier, is_clusterer

from sklink._metadata import __version__
from sklink.inspection._common import (
    BOOSTINGS,
    FORESTS,
    MODELS,
    TREES,
    check_int,
    expression_type,
    jsonable,
    label,
    requires_time,
    resolve,
)

__all__ = ["FORMAT_VERSION", "export_dict", "export_json", "export_text"]

FORMAT_VERSION = 1
_SPACING = 3


# ------------------------------------------------------------------ text
def export_text(
    estimator: Any,
    *,
    max_depth: int | None = None,
    decimals: int = 3,
    show_weights: bool = False,
    class_names: Sequence[str] | None = None,
) -> str:
    """Build a text report of the rules of a fitted relational tree.

    The layout is the one of :func:`sklearn.tree.export_text`: one line per
    branch, ``|---`` prefixes and three spaces of indentation per level. Each
    question is written with the canonical name of its expression. Numeric
    questions read ``expr <= t`` / ``expr >  t``; categorical ones read
    ``expr in {...}`` / ``expr not in {...}`` with the category labels learned
    in ``fit``; a question that only separates missing values reads
    ``expr is not missing`` / ``expr is missing``.

    Missing values (and categories not seen in ``fit``) follow the branch that
    had more training weight, unless the tree learned otherwise; in that case
    the branch that receives them ends with ``or missing``.

    Parameters
    ----------
    estimator : relational decision tree or RelationalClusteringTree
        Fitted :class:`~sklink.tree.RelationalDecisionTreeClassifier`,
        :class:`~sklink.tree.RelationalDecisionTreeRegressor` or
        :class:`~sklink.cluster.RelationalClusteringTree`, a
        :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted search
        whose ``best_estimator_`` is one. The leaves of a clustering tree read
        ``cluster: k``.
    max_depth : int, default=None
        Number of levels of questions shown; deeper branches are summarized as
        ``truncated branch of depth d``, as in scikit-learn. ``None`` shows the
        whole tree.
    decimals : int, default=3
        Decimals of thresholds and of leaf values.
    show_weights : bool, default=False
        Also show, in the leaves, the weighted number of training samples of
        each class (classifiers) or of the cluster (clustering trees).
    class_names : sequence of str, default=None
        Names of the classes, in the order of ``classes_``. ``None`` uses
        ``classes_``.

    Returns
    -------
    report : str
        Text summary of every rule of the tree.

    Raises
    ------
    TypeError
        If ``estimator`` is not a relational tree.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    See Also
    --------
    sklink.inspection.export_dict : The complete description of a tree, a
        forest or a boosting model.
    sklink.inspection.export_json : The same description as JSON text.
    sklink.plotting.TreeDisplay : Draw the tree node by node.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> from sklink.inspection import export_text
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> db, X, y = make_relational_classification(
    ...     300, signal="conditional", random_state=0
    ... )
    >>> tree = RelationalDecisionTreeClassifier(
    ...     db, entity="customers", key=0, max_depth=1, max_conditions=2
    ... ).fit(X, y)
    >>> print(export_text(tree))
    |--- exists(orders[amount > 100.1 & type == 'express']) <= 0.500
    |   |--- class: 0
    |--- exists(orders[amount > 100.1 & type == 'express']) >  0.500
    |   |--- class: 1
    <BLANKLINE>
    """
    tree, _ = resolve(estimator, TREES, "export_text")
    check_int(max_depth, "max_depth", 0)
    if decimals is None:
        raise ValueError("decimals must be an int >= 0, got None.")
    check_int(decimals, "decimals", 0)
    classifier = is_classifier(tree)
    clusterer = is_clusterer(tree)
    names: list[str] = []
    if classifier:
        if class_names is None:
            names = [str(c) for c in tree.classes_]
        else:
            names = [str(c) for c in class_names]
            if len(names) != len(tree.classes_):
                raise ValueError(
                    f"class_names must have one name per class: got {len(names)} "
                    f"names for {len(tree.classes_)} classes."
                )
    structure = tree.tree_
    limit = math.inf if max_depth is None else int(max_depth)
    report = StringIO()

    def number(value: float) -> str:
        return f"{value:.{decimals}f}"

    def leaf(node: int, indent: str) -> None:
        value = structure.value[node, 0, :]
        if classifier:
            text = ""
            if show_weights:
                weight = structure.weighted_n_node_samples[node]
                text = "weights: [" + ", ".join(number(v * weight) for v in value)
                text += "] "
            text += "class: " + names[int(np.argmax(value))]
        elif clusterer:
            text = f"cluster: {int(tree.leaf_to_cluster_[node])}"
            if show_weights:
                weight = structure.weighted_n_node_samples[node]
                text = f"weight: {number(weight)} " + text
        else:
            text = "value: [" + ", ".join(number(v) for v in value) + "]"
        report.write(f"{indent} {text}\n")

    def recurse(node: int, depth: int) -> None:
        indent = ("|" + " " * _SPACING) * depth
        indent = indent[:-_SPACING] + "-" * _SPACING
        left = int(structure.children_left[node])
        if depth > limit + 1:
            subtree = _subtree_depth(structure, node)
            if subtree == 1:
                leaf(node, indent)
            else:
                report.write(f"{indent} truncated branch of depth {subtree}\n")
            return
        if left == -1:
            leaf(node, indent)
            return
        right = int(structure.children_right[node])
        left_text, right_text = _branch_texts(tree, node, number)
        report.write(f"{indent} {left_text}\n")
        recurse(left, depth + 1)
        report.write(f"{indent} {right_text}\n")
        recurse(right, depth + 1)

    recurse(0, 1)
    return report.getvalue()


def _subtree_depth(structure: Any, node: int) -> int:
    """Levels of ``node`` and its descendants (a leaf counts 1), as in sklearn."""
    left = int(structure.children_left[node])
    if left == -1:
        return 1
    right = int(structure.children_right[node])
    return 1 + max(_subtree_depth(structure, left), _subtree_depth(structure, right))


def _quote(value: Any) -> str:
    value = label(value)
    return repr(value) if isinstance(value, str) else str(value)


def _branch_texts(tree: Any, node: int, number: Any) -> tuple[str, str]:
    """Text of the left and right branches of a split node."""
    structure = tree.tree_
    expression = tree.expressions_[int(structure.expression[node])]
    name = expression.name
    missing_left = bool(structure.missing_go_to_left[node])
    threshold = float(structure.threshold[node])
    if structure.is_categorical[node]:
        vocabulary = tree.categories_[name]
        codes = np.asarray(structure.categories_left[node], dtype=np.int64)
        labels = "{" + ", ".join(_quote(v) for v in vocabulary[codes]) + "}"
        left, right = f"{name} in {labels}", f"{name} not in {labels}"
    elif math.isinf(threshold) and not missing_left:
        return f"{name} is not missing", f"{name} is missing"
    else:
        left, right = f"{name} <= {number(threshold)}", f"{name} >  {number(threshold)}"
    weights = structure.weighted_n_node_samples
    majority_left = bool(
        weights[structure.children_left[node]]
        >= weights[structure.children_right[node]]
    )
    if missing_left != majority_left:
        if missing_left:
            left += " or missing"
        else:
            right += " or missing"
    return left, right


# ------------------------------------------------------------ dictionary
def export_dict(estimator: Any) -> dict[str, Any]:
    """Describe a fitted relational tree, forest or boosting model with JSON types.

    The description is complete enough to reimplement ``predict`` outside
    Python, and holds no training data beyond thresholds, category labels and
    per-node sample counts. It is a one-way export: models are persisted with
    pickle (after :func:`sklink.detach`), not loaded from this dictionary.

    Every question refers to an entry of ``"expressions"``, identified by its
    canonical name and its :meth:`~sklink.expressions.Expression.to_dict`
    definition. To predict, evaluate each expression for the sample, then
    walk ``"nodes"`` from node 0:

    - a missing value goes left if and only if ``missing_go_to_left``;
      categorical values outside the expression's ``"categories"`` count as
      missing;
    - ``"split": "numeric"`` goes left when ``value <= threshold``;
    - ``"split": "categorical"`` goes left when the label is in
      ``left_categories``;
    - ``"split": "missing"`` sends every present value left.

    A leaf's ``"value"`` holds the class fractions (in the order of
    ``"classes"``) or the mean target. A forest averages the leaf values of
    its ``"estimators"``; a classifier predicts the class with the largest
    average. A gradient boosting model (``"aggregation": "sum"``) lists its
    iterations in ``"estimators"``, each a list of trees: one, or one per
    class for more than two classes. Its raw prediction for output ``k`` is
    ``baseline[k] + learning_rate * sum`` of the leaf values of tree ``k`` of
    every iteration; a classifier turns it into probabilities with the
    logistic function (two classes, probability of the second) or the softmax.
    A clustering tree (``"task": "clustering"``) stores the centroid of each
    node in the embedding space as its ``"value"``, and each leaf has a
    ``"cluster"``.

    When the trees were grown with ``record_candidates > 0``, every split node
    also has ``"candidates"``: the best questions scored there, the one the
    node asks first (with its exact threshold or categories, missing side and
    improvement), then the others by decreasing ``"improvement"``, one entry
    per distinct question (with ``condition_penalty``, the node asks the best
    question net of the cost of its conditions, so another may show a larger
    improvement; with ``max_search_samples``, a node with more samples records
    only the few questions with learned conditions that it scored on all its
    samples).
    Each is a dictionary with ``"expression"`` (the
    canonical name), ``"kind"`` (``"numeric"`` or ``"categorical"``),
    ``"threshold"`` (a number, or ``None`` for a categorical question and for
    a numeric one that only separates missing values), ``"categories"`` (the
    labels that go left, ``None`` for numeric questions),
    ``"missing_go_to_left"``, ``"improvement"`` (on the scale of the node's)
    and ``"refined"`` (whether the gain comes from the exact refinement of an
    aggregate's conditions and threshold rather than from the binned pass
    alone). Leaves never have the key. Candidates are informative only;
    predicting does not use them.

    Parameters
    ----------
    estimator : relational tree, forest or boosting model
        A fitted :class:`~sklink.tree.RelationalDecisionTreeClassifier`,
        :class:`~sklink.tree.RelationalDecisionTreeRegressor`,
        :class:`~sklink.cluster.RelationalClusteringTree`,
        :class:`~sklink.ensemble.RelationalRandomForestClassifier`,
        :class:`~sklink.ensemble.RelationalRandomForestRegressor`,
        :class:`~sklink.ensemble.RelationalGradientBoostingClassifier` or
        :class:`~sklink.ensemble.RelationalGradientBoostingRegressor`, a
        :class:`~sklearn.pipeline.Pipeline` ending with one, or a fitted search
        whose ``best_estimator_`` is one. A detached model works.

    Returns
    -------
    description : dict
        With keys ``format_version``, ``sklink_version``, ``estimator``,
        ``task``, ``params``, ``entity``, ``schema``, ``visibility``,
        ``expressions``, ``classes`` (classifiers only) and either ``nodes``
        (trees) or ``estimators`` (forests, each with its ``nodes``; boosting
        models, a list of trees per iteration, with ``learning_rate`` and
        ``baseline``).
        ``params`` describe non-JSON values instead of storing them: the
        database becomes the names of its tables.

    Raises
    ------
    TypeError
        If ``estimator`` is not a relational tree, forest or boosting model.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    See Also
    --------
    sklink.inspection.export_json : The same description as JSON text.
    sklink.inspection.export_text : The rules of a tree as text.
    sklink.plotting.TreeDisplay : Draw a tree from this description.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> from sklink.inspection import export_dict
    >>> root = export_dict(tree)["nodes"][0]
    >>> root["expression_name"], root["split"], root["threshold"]
    ('count(orders)', 'numeric', 2.5)
    """
    model, _ = resolve(estimator, (*MODELS, *BOOSTINGS), "export_dict")
    classifier = is_classifier(model)
    task = (
        "classification"
        if classifier
        else "clustering"
        if is_clusterer(model)
        else "regression"
    )
    expressions = []
    for expression in model.expressions_:
        kind = expression_type(model, expression)
        vocabulary = model.categories_.get(expression.name)
        expressions.append(
            {
                "name": expression.name,
                "definition": expression.to_dict(),
                "output_type": kind,
                "requires_time": requires_time(expression),
                "categories": None
                if vocabulary is None
                else [label(v) for v in vocabulary.tolist()],
            }
        )
    schema = model.schema_
    visibility = model.visibility_
    out: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "sklink_version": __version__,
        "estimator": type(model).__name__,
        "task": task,
        "params": {
            k: jsonable(v) for k, v in sorted(model.get_params(deep=False).items())
        },
        "entity": model.entity,
        "schema": None if schema is None else schema.to_dict(),
        "visibility": {
            "time": bool(visibility.time),
            "allow_reverse_paths": bool(visibility.allow_reverse_paths),
            "include_cutoff": bool(visibility.include_cutoff),
        },
        "expressions": expressions,
    }
    if classifier:
        out["classes"] = [label(c) for c in model.classes_.tolist()]
    if isinstance(model, FORESTS):
        out["aggregation"] = "mean"
        out["estimators"] = [
            {"nodes": _nodes(tree, model.expressions_, columns)}
            for tree, columns in zip(model.estimators_, model._columns, strict=True)
        ]
    elif isinstance(model, BOOSTINGS):
        out["aggregation"] = "sum"
        out["learning_rate"] = float(model.learning_rate)
        out["baseline"] = [float(v) for v in model._baseline]
        trees = iter(zip(model.estimators_.ravel(), model._columns, strict=True))
        out["estimators"] = [
            [
                {"nodes": _nodes(tree, model.expressions_, columns)}
                for tree, columns in (next(trees) for _ in range(len(stage)))
            ]
            for stage in model.estimators_
        ]
    else:
        out["nodes"] = _nodes(model, model.expressions_, None)
        if is_clusterer(model):
            for entry in out["nodes"]:
                if entry["leaf"]:
                    entry["cluster"] = int(model.leaf_to_cluster_[entry["id"]])
    return out


def _nodes(tree: Any, expressions: Any, columns: Any) -> list[dict[str, Any]]:
    """Nodes of one tree; ``columns`` maps tree to forest expression indices."""
    structure = tree.tree_
    nodes = []
    for node in range(structure.node_count):
        entry: dict[str, Any] = {
            "id": node,
            "n_samples": int(structure.n_node_samples[node]),
            "weighted_n_samples": float(structure.weighted_n_node_samples[node]),
            "impurity": float(structure.impurity[node]),
            "value": [float(v) for v in structure.value[node, 0, :]],
        }
        left = int(structure.children_left[node])
        if left == -1:
            entry["leaf"] = True
            nodes.append(entry)
            continue
        local = int(structure.expression[node])
        index = local if columns is None else int(columns[local])
        expression = expressions[index]
        threshold = float(structure.threshold[node])
        entry.update(
            leaf=False,
            left=left,
            right=int(structure.children_right[node]),
            expression=index,
            expression_name=expression.name,
            missing_go_to_left=bool(structure.missing_go_to_left[node]),
            improvement=float(structure.improvement[node]),
        )
        if structure.is_categorical[node]:
            vocabulary = tree.categories_[expression.name]
            codes = np.asarray(structure.categories_left[node], dtype=np.int64)
            entry.update(
                split="categorical",
                threshold=None,
                left_categories=[label(v) for v in vocabulary[codes].tolist()],
            )
        elif math.isinf(threshold):
            entry.update(split="missing", threshold=None, left_categories=None)
        else:
            entry.update(split="numeric", threshold=threshold, left_categories=None)
        if structure.candidates is not None:
            entry["candidates"] = _candidates(structure.candidates, node)
        nodes.append(entry)
    return nodes


def _candidates(candidates: Any, node: int) -> list[dict[str, Any]]:
    """Describe the recorded candidates of a split node, its question first."""
    out = []
    for j in candidates.of_node(node):
        expression = int(candidates.expression[j])
        threshold = float(candidates.threshold[j])
        categories = None
        if candidates.is_categorical[j]:
            vocabulary = candidates.vocabularies[expression]
            codes = candidates.categories(j)
            categories = [label(v) for v in vocabulary[codes].tolist()]
        out.append(
            {
                "expression": candidates.names[expression],
                "kind": "categorical" if categories is not None else "numeric",
                "threshold": None if not math.isfinite(threshold) else threshold,
                "categories": categories,
                "missing_go_to_left": bool(candidates.missing_go_to_left[j]),
                "improvement": float(candidates.improvement[j]),
                "refined": bool(candidates.refined[j]),
            }
        )
    return out


def export_json(
    estimator: Any, path: str | os.PathLike[str] | None = None
) -> str | None:
    """Write :func:`export_dict` as JSON text.

    Keys are sorted, so the same model always gives the same text.

    Parameters
    ----------
    estimator : relational tree, forest or boosting model
        Same as in :func:`export_dict`.
    path : str or path-like, default=None
        File to write, in UTF-8. ``None`` returns the text instead.

    Returns
    -------
    text : str or None
        The JSON text when ``path`` is ``None``, else ``None``.

    See Also
    --------
    sklink.inspection.export_dict : The same description as a dictionary.
    sklink.inspection.export_text : The rules of a tree as text.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.tree import RelationalDecisionTreeClassifier
    >>> shop = load_shop()
    >>> tree = RelationalDecisionTreeClassifier(
    ...     shop.database, entity="customers", key=0, max_depth=1
    ... ).fit(shop.X, shop.y)
    >>> import json
    >>> from sklink.inspection import export_json
    >>> json.loads(export_json(tree))["format_version"]
    1
    """
    text = json.dumps(export_dict(estimator), sort_keys=True, indent=2, allow_nan=False)
    if path is None:
        return text
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    return None
