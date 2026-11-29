"""Importances grouped by the parts of expressions, and expression catalogs."""

import string
from typing import Any, Literal

import numpy as np

from sklink.expressions import Aggregate, Expression, LeafSum, SampleFeature
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection._common import (
    BOOSTINGS,
    FORESTS,
    IMPORTANCE_MODELS,
    expression_type,
    flatten_steps,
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
    importances: Any = None,
) -> dict[str, float]:
    """Group the importances of a relational model by table, column or primitive.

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

    A relational tree, forest or boosting model gives its impurity-based
    importances. A :class:`~sklearn.pipeline.Pipeline` that puts a
    :class:`~sklink.feature_extraction.RelationalFeaturizer` in front of a
    scikit-learn model gives that model's ``feature_importances_``, or the
    ``importances`` you pass, such as ``abs(coef_)`` of a linear model; each
    column the model receives is matched by name to the featurizer column it
    comes from, so steps in between may scale, impute or drop columns, and a
    :class:`~sklearn.compose.ColumnTransformer` or
    :class:`~sklearn.pipeline.FeatureUnion` may add the ``name__`` prefixes
    of its transformers (or the names of a ``verbose_feature_names_out``
    format string), but one-hot encoding, names made by a function or other
    steps that rename columns cannot be undone. Nested pipelines and fitted searches are
    unwrapped. A fitted featurizer with ``importances`` in the order of its
    output columns covers every other case, for example
    :func:`sklearn.inspection.permutation_importance` of the rest of the
    pipeline on the featurizer's output.

    Impurity-based importances favour expressions with many possible cuts and
    are computed on the training data.
    :func:`sklearn.inspection.permutation_importance` on held-out data, which
    works with every relational estimator over the columns of ``X``, is less
    biased.

    Parameters
    ----------
    estimator : relational model, featurizer or pipeline
        A fitted relational tree, forest or gradient boosting model, a
        :class:`~sklearn.pipeline.Pipeline` ending with one or holding one
        ``RelationalFeaturizer`` in front of a scikit-learn model, a fitted
        ``RelationalFeaturizer`` (with ``importances``), or a fitted search
        whose ``best_estimator_`` is one of them. A detached model works.
    by : {"expression", "column", "table", "relationship", "primitive"}, \
default="expression"
        How to group the importances.
    normalize : bool, default=True
        ``True`` gives shares that sum to 1: for a relational model it starts
        from ``expression_importances_``, otherwise it divides by the total,
        which needs importances that are not negative. ``False`` gives the
        values unchanged: for a relational model, the mean decrease in
        impurity weighted by the fraction of samples of each node (averaged
        over the trees of a forest or of a boosting model), as scikit-learn
        does before normalizing; otherwise the importances as given, negative
        permutation importances included.
    importances : array-like of shape (n_columns,), default=None
        Importance of each column the last step of a featurizer pipeline
        receives, or of each output column of a featurizer. ``None`` reads
        ``feature_importances_`` of the pipeline's last step. Not accepted
        with a relational tree, forest or boosting model.

    Returns
    -------
    grouped : dict of str to float
        Importance of each group, largest first (ties by name).

    Raises
    ------
    ValueError
        If ``by`` is unknown, if ``importances`` has another length than the
        columns it describes, values that are not finite or, with
        ``normalize=True``, negative values or a zero total, or if a column
        that reaches the model does not come from one column of the
        featurizer.
    TypeError
        If ``estimator`` is none of the above, if ``importances`` is passed
        with a relational tree, forest or boosting model, or if it is not
        passed with a featurizer alone or with a model that has no
        ``feature_importances_``.
    sklearn.exceptions.NotFittedError
        If it is not fitted.

    See Also
    --------
    sklink.inspection.describe_expressions : What each expression reads.
    sklink.plotting.ImportanceDisplay : Draw the importance of tables, columns
        and primitives.
    sklearn.inspection.permutation_importance : Importance measured on the
        predictions, which does not favour expressions with many cuts.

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

    The same grouping for any scikit-learn model behind a featurizer:

    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklink.feature_extraction import RelationalFeaturizer
    >>> pipe = make_pipeline(
    ...     RelationalFeaturizer(shop.database, entity="customers", key=0),
    ...     RandomForestClassifier(n_estimators=10, random_state=0),
    ... ).fit(shop.X, shop.y)
    >>> shares = aggregate_importances(pipe, by="table")
    >>> {table: round(share, 1) for table, share in shares.items()}
    {'order_items': 0.5, 'orders': 0.4, 'products': 0.1, 'customers': 0.0}
    """
    if by not in _BY:
        raise ValueError(f"by must be one of {list(_BY)}, got {by!r}.")
    model, _ = resolve(
        estimator, (*IMPORTANCE_MODELS, RelationalFeaturizer), "aggregate_importances"
    )
    if isinstance(model, RelationalFeaturizer):
        given = _featurizer_importances(estimator, model, importances)
        expressions = {e.name: e for e in model.expressions_}
        per_expression = _per_expression(model, given, normalize)
        entity = model.entity
    else:
        if importances is not None:
            raise TypeError(
                "importances describe the columns of a RelationalFeaturizer or of "
                f"the model behind one; {type(model).__name__} has its own "
                "importances: leave importances=None."
            )
        expressions = {e.name: e for e in model.expressions_}
        per_expression = _model_importances(model, normalize)
        entity = model.entity
    grouped: dict[str, float] = {}
    for name, value in per_expression.items():
        parts = _parts(expressions[name], by, entity)
        for part in parts:
            grouped[part] = grouped.get(part, 0.0) + float(value) / len(parts)
    return dict(sorted(grouped.items(), key=lambda item: (-item[1], item[0])))


def _model_importances(model: Any, normalize: bool) -> dict[str, float]:
    """Return the importance of every expression of a relational model."""
    if normalize:
        return dict(model.expression_importances_)
    if isinstance(model, FORESTS):
        trees = list(model.estimators_)
    elif isinstance(model, BOOSTINGS):
        trees = list(model.estimators_.ravel())
    else:
        trees = [model]
    per_expression: dict[str, float] = {}
    for tree in trees:
        for name, value in _raw_importances(tree).items():
            per_expression[name] = per_expression.get(name, 0.0) + value / len(trees)
    return per_expression


def _featurizer_importances(
    estimator: Any, featurizer: RelationalFeaturizer, importances: Any
) -> dict[str, float]:
    """Return the importance of each output column of ``featurizer``."""
    steps = flatten_steps(estimator, "aggregate_importances")
    after = steps[[s is featurizer for s in steps].index(True) + 1 :]
    out = dict.fromkeys((str(n) for n in featurizer.get_feature_names_out()), 0.0)
    names = list(out)
    # The featurizer column each name comes from, None if there is not one.
    sources: list[str | None] = list(names)
    if not after:
        if importances is None:
            raise TypeError(
                "A RelationalFeaturizer has no importances of its own: pass "
                "importances, one per output column, or a Pipeline whose last "
                "step has feature_importances_."
            )
    else:
        model = after[-1]
        if importances is None:
            importances = getattr(model, "feature_importances_", None)
            if importances is None:
                raise TypeError(
                    f"{type(model).__name__} has no feature_importances_: pass "
                    "importances, one per column it receives, such as "
                    "abs(coef_) of a linear model or the importances_mean of "
                    "permutation_importance."
                )
        try:
            for step in after[:-1]:
                previous = dict(zip(names, sources, strict=True))
                names = [str(n) for n in step.get_feature_names_out(names)]
                sources = [_source(step, name, previous) for name in names]
        # A verbose_feature_names_out format with another field makes
        # get_feature_names_out raise KeyError or IndexError.
        except (AttributeError, LookupError, TypeError, ValueError) as error:
            raise ValueError(
                f"The columns that reach {type(model).__name__} have no names "
                f"({error}). Pass the featurizer itself with importances, one "
                "per output column of the featurizer."
            ) from None
    values = np.asarray(importances, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(names):
        raise ValueError(
            f"importances has shape {values.shape}, but there are {len(names)} "
            "columns to describe."
        )
    if not np.isfinite(values).all():
        raise ValueError("importances must be finite; got NaN or infinite values.")
    unmatched = []
    for name, source, value in zip(names, sources, values.tolist(), strict=True):
        if source is None:
            unmatched.append(name)
            continue
        out[source] += value
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} columns that reach the last step do not come from "
            f"one column of the featurizer, such as {unmatched[0]!r}. Steps that "
            "scale, impute or select columns keep their names; one-hot encoders, "
            "a function as verbose_feature_names_out and other steps that rename "
            "them do not. Pass the featurizer itself "
            "with importances, one per output column, for example from "
            "permutation_importance of the rest of the pipeline on its output."
        )
    return out


def _source(step: Any, name: str, previous: dict[str, str | None]) -> str | None:
    """Featurizer column of output ``name`` of ``step``, given its input names.

    ``previous`` maps the names ``step`` receives to their featurizer columns.
    A name that inputs from two featurizer columns could give has no source
    rather than a guessed one.
    """
    found = {previous[n] for n in _inputs(step, name) if n in previous}
    return found.pop() if len(found) == 1 else None


def _inputs(step: Any, name: str) -> set[str]:
    """Input names that ``step`` may turn into output ``name``.

    A :class:`~sklearn.compose.ColumnTransformer` or
    :class:`~sklearn.pipeline.FeatureUnion` with
    ``verbose_feature_names_out=True`` puts ``transformer_name__`` before the
    names of each transformer, nested ones included, and a
    ``ColumnTransformer`` may format them with a string instead. Any other
    step keeps the names it does not drop or rename.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import FeatureUnion, Pipeline

    if isinstance(step, ColumnTransformer):
        pairs = [(label, inner) for label, inner, _ in step.transformers_]
        # The same tests as ColumnTransformer.get_feature_names_out.
        verbose = step.verbose_feature_names_out
        style = (
            "{transformer_name}__{feature_name}"
            if verbose is True
            else verbose
            if isinstance(verbose, str) or callable(verbose)
            else None
        )
    elif isinstance(step, FeatureUnion):
        pairs = list(step.transformer_list)
        style = (
            "{transformer_name}__{feature_name}"
            if step.verbose_feature_names_out
            else None
        )
    elif isinstance(step, Pipeline):
        candidates = {name}
        for _, inner in reversed(step.steps):
            candidates = {n for c in candidates for n in _inputs(inner, c)}
        return candidates
    elif hasattr(step, "best_estimator_"):
        return _inputs(step.best_estimator_, name)
    else:
        return {name}
    if style is None:
        return {n for _, inner in pairs for n in _inputs(inner, name)}
    return {
        n
        for key, inner in pairs
        for tail in _unformat(style, key, name)
        for n in _inputs(inner, tail)
    }


def _unformat(style: Any, transformer: str, name: str) -> list[str]:
    """Names of ``transformer`` that ``style`` formats as ``name``.

    ``style`` is a ``verbose_feature_names_out`` format such as
    ``"{transformer_name}__{feature_name}"``. A function, or a format that
    does not insert ``feature_name`` once and as is, cannot be read back and
    gives no names.
    """
    if not isinstance(style, str):
        return []
    try:
        fields = [
            (field, spec, conversion)
            for _, field, spec, conversion in string.Formatter().parse(style)
            if field is not None
        ]
    except ValueError:
        return []
    if (
        any(
            field not in ("transformer_name", "feature_name") or spec or conversion
            for field, spec, conversion in fields
        )
        or [field for field, _, _ in fields].count("feature_name") != 1
    ):
        return []
    marker = "\0"
    parts = style.format(transformer_name=transformer, feature_name=marker).split(
        marker
    )
    if len(parts) != 2:
        return []
    head, tail = parts
    if len(name) < len(head) + len(tail) or not (
        name.startswith(head) and name.endswith(tail)
    ):
        return []
    return [name[len(head) : len(name) - len(tail)]]


def _per_expression(
    featurizer: RelationalFeaturizer, given: dict[str, float], normalize: bool
) -> dict[str, float]:
    """Key importances by canonical name, as shares when ``normalize``."""
    names = [str(n) for n in featurizer.get_feature_names_out()]
    canonical = [e.name for e in featurizer.expressions_]
    values = {c: given[n] for n, c in zip(names, canonical, strict=True)}
    if not normalize:
        return values
    if any(v < 0 for v in values.values()):
        raise ValueError(
            "normalize=True needs importances that are not negative; pass "
            "normalize=False to group raw values such as permutation importances."
        )
    total = sum(values.values())
    if total <= 0:
        raise ValueError(
            "normalize=True needs importances with a positive total; pass "
            "normalize=False to group them unchanged."
        )
    return {name: value / total for name, value in values.items()}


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
        if isinstance(expression, LeafSum):
            hops += [
                h for t, _ in expression.terms for c in t.where for h in c.lookup.hops
            ]
        names = list(dict.fromkeys(h.relationship for h in hops))
        return names or [NO_RELATIONSHIP]
    if by == "primitive":
        if isinstance(expression, LeafSum):
            return [f"{expression.primitive}_weights"]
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
        one or holding one featurizer in front of a scikit-learn model (whose
        featurizer is described), or a fitted search whose ``best_estimator_``
        is one of them. A detached model works.

    Returns
    -------
    expressions : list of dict
        One dictionary per entry of ``expressions_``, in order, with keys
        ``"name"`` (canonical name), ``"kind"`` (``"sample_feature"``,
        ``"attribute"``, ``"aggregate"`` or ``"leaf_sum"``), ``"primitive"``
        (``None`` unless an aggregate; ``"sum_weights"`` or ``"mean_weights"``
        for a leaf sum, whose ``"conditions"`` are those of all its terms),
        ``"table"`` (last table of the path; ``None`` for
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

    See Also
    --------
    sklink.inspection.aggregate_importances : Importance by table, column,
        relationship or primitive.
    sklink.plotting.SchemaDisplay : Draw the tables, keys and relationships
        of a database.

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
            entry["column"] = getattr(expression, "column", None)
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
        if isinstance(expression, LeafSum):
            # The conditions of all its terms, each once.
            entry["primitive"] = f"{expression.primitive}_weights"
            table = expression.path.last_table(entity)
            seen = dict.fromkeys(c for t, _ in expression.terms for c in t.where)
            entry["conditions"] = [
                {
                    "table": c.table(table),
                    "column": c.column,
                    "op": c.op,
                    "value": jsonable(c.value),
                    "lookup": [h.relationship for h in c.lookup.hops],
                }
                for c in seen
            ]
        out.append(entry)
    return out
