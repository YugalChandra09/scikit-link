"""sklink.inspection on fitted relational trees and forests (A-INS-1 to A-INS-6).

The models are fitted once per module on small seeded synthetic databases. The
``mixed`` population adds a categorical column ``segment`` to ``X`` and has
missing values, so that the trees ask categorical questions and send missing
values against the majority side.

``X`` is a pandas DataFrame when pandas is installed and a NumPy array
otherwise; the key is given by position so that both work. In an array the
``segment`` column is named ``x1``, as scikit-learn names unnamed columns.
"""

import importlib.util
import json
import re

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.tree import export_text as sklearn_export_text

from sklink import __version__, detach
from sklink.datasets import make_relational_classification
from sklink.engine import Population, get_backend
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.exceptions import DetachedDatabaseError
from sklink.expressions import SampleFeature
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import (
    aggregate_importances,
    describe_expressions,
    explain,
    export_dict,
    export_json,
    export_text,
)
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.utils._testing import export_tables  # noqa: PLC2701

RELATIONAL = {"entity": "customers", "key": 0}
PANDAS = importlib.util.find_spec("pandas") is not None
SEGMENT = "segment" if PANDAS else "x1"
POSITIONS = {"customer_id": 0, SEGMENT: 1}


def column(X, name):
    """Values of a column of ``X``, a DataFrame or a NumPy array, as a list."""
    if hasattr(X, "columns"):
        return X[name].tolist()
    return X[:, POSITIONS[name]].tolist()


def head(X, n):
    """First ``n`` rows of ``X``."""
    return X.iloc[:n] if hasattr(X, "iloc") else X[:n]


BY = ("expression", "column", "table", "relationship", "primitive")

CONDITIONAL_SNAPSHOT = """\
|--- exists(orders[amount > 100.1 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.1 & type == 'express']) >  0.500
|   |--- class: 1
"""


@pytest.fixture(scope="module")
def conditional():
    db, X, y = make_relational_classification(300, signal="conditional", random_state=0)
    tree = RelationalDecisionTreeClassifier(
        db, **RELATIONAL, max_depth=1, max_conditions=2
    ).fit(X, y)
    return db, X, y, tree


@pytest.fixture(scope="module")
def mixed():
    db, X, y = make_relational_classification(
        160, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    rng = np.random.RandomState(0)
    informative = np.where(y == 1, "a", "b")
    segment = np.where(
        rng.rand(len(X)) < 0.5, informative, rng.choice(["a", "b", "c"], len(X))
    )
    if PANDAS:
        X = X.assign(segment=segment)
    else:
        X = np.column_stack([X[:, 0].astype(object), segment.astype(object)])
    return db, X, {"classes": y, "values": y + 0.5 * (segment == "c")}


@pytest.fixture(scope="module")
def models(mixed):
    db, X, targets = mixed
    return {
        "tree": RelationalDecisionTreeClassifier(
            db, **RELATIONAL, max_depth=3, random_state=0
        ).fit(X, targets["classes"]),
        "regressor": RelationalDecisionTreeRegressor(
            db, **RELATIONAL, max_depth=3, random_state=0
        ).fit(X, targets["values"]),
        "forest": RelationalRandomForestClassifier(
            db, **RELATIONAL, n_estimators=5, max_depth=3, random_state=0
        ).fit(X, targets["classes"]),
    }


TARGET = {"tree": "classes", "regressor": "values", "forest": "classes"}


def new_population(X):
    """Rows of ``X`` with some segments that were not seen in ``fit``."""
    X_new = X.copy()
    if PANDAS:
        X_new.loc[X_new.index[::7], "segment"] = "unseen"
    else:
        X_new[::7, 1] = "unseen"
    return X_new


def evaluate(model, X):
    """Values of the model's relational expressions, from the public engine API."""
    keys = np.asarray(column(X, "customer_id"), dtype=np.int64)
    population = Population([keys], np.zeros(len(keys), dtype=bool))
    relational = [e for e in model.expressions_ if not isinstance(e, SampleFeature)]
    with get_backend().open(model.database) as session:
        resolved = session.resolve_population(
            model.entity, population, model.visibility_
        )
        return session.evaluate(relational, resolved, model.visibility_)


def expression_matrix(model, X):
    """Numeric values of ``expressions_``, one column each, NaN where missing."""
    block = evaluate(model, X)
    return np.column_stack(
        [
            np.where(block.masks[e.name], np.nan, block.values[e.name])
            for e in model.expressions_
        ]
    )


def engine_values(model, X, description):
    """Expression values per sample, keyed by name, as an outside program has them.

    Columns of ``X`` are read from ``X``; relational expressions come from the
    public engine API, categorical ones as labels.
    """
    block = evaluate(model, X)
    rows = [{} for _ in range(len(X))]
    for entry in description["expressions"]:
        name = entry["name"]
        if entry["definition"]["kind"] == "sample_feature":
            values_of_x = column(X, entry["definition"]["column"])
        else:
            labels = block.categories.get(name)
            values_of_x = [
                None
                if missing
                else (
                    labels[int(v)].item()
                    if isinstance(labels[int(v)], np.generic)
                    else labels[int(v)]
                )
                if labels is not None
                else float(v)
                for v, missing in zip(
                    block.values[name], block.masks[name], strict=True
                )
            ]
        for row, value in zip(rows, values_of_x, strict=True):
            row[name] = value
    return rows


def same(value, expected):
    """Whether an explained value equals an independently computed one."""
    if expected is None or isinstance(expected, str):
        return value == expected
    return value == pytest.approx(expected, rel=1e-9)


# ----------------------------------------------- A-INS-2: minimal interpreter
def walk(description, nodes, row):
    """Visited nodes of one tree for one sample, read only from the export."""
    expressions = description["expressions"]
    node = nodes[0]
    visited = [node]
    while not node["leaf"]:
        expression = expressions[node["expression"]]
        value = row[expression["name"]]
        known = expression["categories"]
        if value is not None and known is not None and value not in known:
            value = None
        if value is None:
            left = node["missing_go_to_left"]
        elif node["split"] == "numeric":
            left = value <= node["threshold"]
        elif node["split"] == "categorical":
            left = value in node["left_categories"]
        else:
            left = True
        node = nodes[node["left"] if left else node["right"]]
        visited.append(node)
    return visited


def interpret(description, rows):
    """Predictions of an exported tree or forest for samples given as dicts."""
    if "estimators" in description:
        forests = [tree["nodes"] for tree in description["estimators"]]
    else:
        forests = [description["nodes"]]
    for nodes in forests:
        assert [n["id"] for n in nodes] == list(range(len(nodes)))
    predictions = []
    for row in rows:
        leaves = [walk(description, nodes, row)[-1]["value"] for nodes in forests]
        mean = np.mean(leaves, axis=0)
        if description["task"] == "classification":
            predictions.append(description["classes"][int(np.argmax(mean))])
        else:
            predictions.append(float(mean[0]))
    return np.asarray(predictions)


# --------------------------------------------------------------- A-INS-1
def test_export_text_shows_generating_rule(conditional):
    """A-INS-1: the text of the tree holds the rule that generated the labels."""
    _, _, _, tree = conditional
    text = export_text(tree)
    match = re.search(
        r"exists\(orders\[amount > ([0-9.]+) & type == 'express'\]\) <= 0\.500", text
    )
    assert match is not None
    assert float(match.group(1)) == pytest.approx(100.0, abs=0.5)
    assert text == CONDITIONAL_SNAPSHOT


def test_export_text_has_the_layout_of_sklearn(conditional):
    """INS-02: same prefixes, spacing and leaves as sklearn.tree.export_text."""
    _, X, y, tree = conditional
    values = expression_matrix(tree, X)
    names = [tree.expressions_[0].name]
    flat = DecisionTreeClassifier(max_depth=1, random_state=0).fit(values, y)
    for kwargs in ({}, {"show_weights": True}, {"class_names": ["no", "yes"]}):
        expected = sklearn_export_text(flat, feature_names=names, decimals=3, **kwargs)
        assert export_text(tree, **kwargs) == expected
    target = values[:, 0] * 2.0 + 1.0
    regressor = RelationalDecisionTreeRegressor(
        tree.database, **RELATIONAL, max_depth=1, max_conditions=2
    ).fit(X, target)
    flat_regressor = DecisionTreeRegressor(max_depth=1).fit(
        expression_matrix(regressor, X), target
    )
    expected = sklearn_export_text(
        flat_regressor, feature_names=[regressor.expressions_[0].name], decimals=2
    )
    assert export_text(regressor, decimals=2) == expected


def test_export_text_categories_missing_and_truncation(models):
    """INS-02: categorical questions, missing values and max_depth."""
    tree = models["tree"]
    text = export_text(tree)
    description = export_dict(tree)
    lines = text.splitlines()
    assert all(re.fullmatch(r"(\|   )*\|--- .+", line) for line in lines)
    categorical = [n for n in description["nodes"] if n.get("split") == "categorical"]
    assert categorical
    for node in categorical:
        labels = "{" + ", ".join(repr(v) for v in node["left_categories"]) + "}"
        assert f"{node['expression_name']} in {labels}" in text
        assert f"{node['expression_name']} not in {labels}" in text
    nodes = description["nodes"]
    against_majority = [
        n
        for n in nodes
        if not n["leaf"]
        and n["missing_go_to_left"]
        != (
            nodes[n["left"]]["weighted_n_samples"]
            >= nodes[n["right"]]["weighted_n_samples"]
        )
    ]
    assert against_majority
    assert text.count(" or missing\n") == len(against_majority)

    short = export_text(tree, max_depth=1).splitlines()
    assert short[:2] == lines[:2]
    assert any("truncated branch of depth" in line for line in short)
    assert max(line.index("|---") for line in short) <= 2 * 4


# --------------------------------------------------------------- A-INS-2
@pytest.mark.parametrize("name", ["tree", "regressor", "forest"])
def test_interpreter_of_export_reproduces_predict(models, mixed, name):
    """A-INS-2: export_dict suffices to reimplement predict (INS-03)."""
    model = models[name]
    _, X, _ = mixed
    description = json.loads(export_json(model))
    for population in (X, new_population(X)):
        rows = engine_values(model, population, description)
        np.testing.assert_array_equal(
            interpret(description, rows), model.predict(population)
        )


def test_export_dict_describes_the_model(models):
    """INS-03: versions, parameters, schema, visibility and canonical names."""
    tree = models["tree"]
    description = export_dict(tree)
    assert description["format_version"] == 1
    assert description["sklink_version"] == __version__
    assert description["estimator"] == "RelationalDecisionTreeClassifier"
    assert description["params"]["max_depth"] == 3
    assert description["params"]["database"]["type"] == "Database"
    assert description["schema"] == tree.schema_.to_dict()
    assert description["visibility"]["time"] is False
    assert [e["name"] for e in description["expressions"]] == [
        e.name for e in tree.expressions_
    ]
    assert [e["definition"] for e in description["expressions"]] == [
        e.to_dict() for e in tree.expressions_
    ]
    forest = export_dict(models["forest"])
    assert len(forest["estimators"]) == 5
    assert {
        n["expression_name"]
        for t in forest["estimators"]
        for n in t["nodes"]
        if not n["leaf"]
    } == {e.name for e in models["forest"].expressions_}


# --------------------------------------------------------------- A-INS-3
def test_explain_paths_lead_to_the_leaf_of_apply(models, mixed, oracle):
    """A-INS-3: each explained path ends at apply's leaf with the right values."""
    db, X, _ = mixed
    tree = models["tree"]
    X_small = head(new_population(X), 40)
    explanations = explain(tree, X_small, max_samples=None)
    assert len(explanations) == len(X_small)
    assert len(explain(tree, X_small)) == 10
    nodes = export_dict(tree)["nodes"]
    leaves = tree.apply(X_small)
    predictions = tree.predict(X_small)
    naive = oracle(export_tables(db), db.schema)
    keys = [(k,) for k in column(X_small, "customer_id")]
    featurizer = RelationalFeaturizer(db, **RELATIONAL, conditional=True).fit(X)
    featurized = dict(
        zip(
            featurizer.get_feature_names_out(),
            featurizer.transform(X_small).T,
            strict=True,
        )
    )
    expected = {}
    for expression in tree.expressions_:
        if isinstance(expression, SampleFeature):
            known = set(tree.categories_[expression.name].tolist())
            values = column(X_small, expression.column)
            expected[expression.name] = [v if v in known else None for v in values]
        else:
            expected[expression.name] = naive.evaluate(expression, "customers", keys)
    checked_with_featurizer = 0
    for i, explanation in enumerate(explanations):
        assert explanation["sample"] == i
        assert explanation["prediction"] == predictions[i]
        node = 0
        for step in explanation["path"]:
            assert step["node"] == node
            value = step["value"]
            assert same(value, expected[step["expression"]][i])
            assert step["missing"] is (value is None)
            if step["expression"] in featurized and not step["missing"]:
                engine = featurized[step["expression"]][i]
                if step["categories"] is None:
                    assert same(value, engine)
                checked_with_featurizer += 1
            if value is None:
                assert step["operator"] == "is missing"
            elif step["categories"] is not None:
                assert (value in step["categories"]) is (step["branch"] == "left")
            else:
                assert (value <= step["threshold"]) is (step["branch"] == "left")
            node = nodes[node][step["branch"]]
        assert nodes[node]["leaf"]
        assert node == explanation["leaf"] == leaves[i]
    assert checked_with_featurizer > 0


def test_explain_forest_aggregates_expression_use(models, mixed):
    """INS-05: a forest explanation weighs the expressions of every path."""
    _, X, _ = mixed
    forest = models["forest"]
    X_small = head(X, 15)
    description = export_dict(forest)
    rows = engine_values(forest, X_small, description)
    explanations = explain(forest, X_small, max_samples=None)
    proba = forest.predict_proba(X_small)
    for i, explanation in enumerate(explanations):
        np.testing.assert_allclose(explanation["value"], proba[i], rtol=1e-12)
        contributions = explanation["contributions"]
        assert sum(c["contribution"] for c in contributions) == pytest.approx(1.0)
        used = {}
        for tree in description["estimators"]:
            for node in walk(description, tree["nodes"], rows[i])[:-1]:
                used.setdefault(node["expression_name"], set()).add(id(tree))
        assert {c["expression"]: c["n_trees"] for c in contributions} == {
            name: len(trees) for name, trees in used.items()
        }
        for c in contributions:
            assert c["value"] == pytest.approx(rows[i][c["expression"]])


def test_explain_needs_the_database(models, mixed):
    """INS-10: explain on a detached model raises DetachedDatabaseError."""
    _, X, _ = mixed
    with pytest.raises(DetachedDatabaseError, match="rebind"):
        explain(detach(models["tree"]), X)


# --------------------------------------------------------------- A-INS-4
def test_aggregate_importances_keep_the_total_and_find_the_signal():
    """A-INS-4: every grouping sums the same; orders.type carries the signal."""
    db, X, y = make_relational_classification(
        200, signal="child_categorical", flip_y=0.1, random_state=0
    )
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=5, max_depth=3, random_state=0
    ).fit(X, y)
    tree = forest.estimators_[0]
    for model in (forest, tree):
        for normalize in (True, False):
            totals = [
                sum(aggregate_importances(model, by=by, normalize=normalize).values())
                for by in BY
            ]
            assert totals == pytest.approx([totals[0]] * len(BY))
        assert aggregate_importances(model) == pytest.approx(
            model.expression_importances_
        )
        assert next(iter(aggregate_importances(model, by="table"))) == "orders"
        assert next(iter(aggregate_importances(model, by="column"))) == "orders.type"
    with pytest.raises(ValueError, match="by must be one of"):
        aggregate_importances(forest, by="feature")


def test_aggregate_importances_name_columns_of_x(models):
    """INS-07: columns of X and entity attributes get their own groups."""
    tree = models["tree"]
    names = {e.name for e in tree.expressions_}
    assert SEGMENT in names
    assert SEGMENT in aggregate_importances(tree)
    assert f"X.{SEGMENT}" in aggregate_importances(tree, by="column")
    assert "X" in aggregate_importances(tree, by="table")
    assert "sample_feature" in aggregate_importances(tree, by="primitive")


def test_describe_expressions_lists_what_the_model_reads(models, mixed):
    """INS-09: name, primitive, path, column, conditions, type and time."""
    db, X, _ = mixed
    featurizer = RelationalFeaturizer(db, **RELATIONAL).fit(X)
    for model in (models["tree"], models["forest"], featurizer):
        described = describe_expressions(detach(model))
        assert [d["name"] for d in described] == [e.name for e in model.expressions_]
        for entry, expression in zip(described, model.expressions_, strict=True):
            if entry["kind"] == "aggregate":
                assert entry["primitive"] == expression.primitive
                assert entry["path"] == [h.relationship for h in expression.path.hops]
                assert [c["column"] for c in entry["conditions"]] == [
                    c.column for c in expression.where
                ]
            assert entry["requires_time"] is False
    segment = next(d for d in describe_expressions(featurizer) if d["name"] == SEGMENT)
    assert segment["output_type"] == "categorical"
    assert segment["kind"] == "sample_feature"


# --------------------------------------------------------------- A-INS-5
@pytest.mark.parametrize("name", ["tree", "forest"])
def test_permutation_importance_works_on_dataframe_x(conditional, name):
    """A-INS-5: sklearn's permutation_importance over the columns of X."""
    db, X, y, tree = conditional
    model = (
        tree
        if name == "tree"
        else RelationalRandomForestClassifier(
            db,
            **RELATIONAL,
            n_estimators=3,
            max_depth=2,
            max_conditions=2,
            random_state=0,
        ).fit(X, y)
    )
    result = permutation_importance(model, X, y, n_repeats=2, random_state=0)
    assert result.importances_mean.shape == (X.shape[1],)
    # Shuffling the key gives every sample another entity's related rows.
    assert result.importances_mean[POSITIONS["customer_id"]] > 0.2


# --------------------------------------------------------------- A-INS-6
@pytest.mark.parametrize("name", ["tree", "regressor", "forest"])
def test_export_is_strict_json_and_stable(models, mixed, name, tmp_path):
    """A-INS-6: plain json.dumps works and refitting gives the same text."""
    _, X, targets = mixed
    model = models[name]
    description = export_dict(model)
    json.dumps(description, allow_nan=False)
    refit = clone(model).fit(X, targets[TARGET[name]])
    text = export_json(model)
    assert export_json(refit) == text
    assert export_dict(detach(model)) == description
    path = tmp_path / "model.json"
    assert export_json(model, path) is None
    assert path.read_text(encoding="utf-8") == text + "\n"


# ---------------------------------------------------- INS-11 and errors
def test_pipelines_and_searches_are_unwrapped(conditional):
    """INS-11: a Pipeline uses its last step, a search its best_estimator_."""
    _, X, y, tree = conditional
    pipeline = Pipeline([("tree", clone(tree))]).fit(X, y)
    search = GridSearchCV(clone(tree), {"max_depth": [1, 2]}, cv=2).fit(X, y)
    for wrapped, inner in ((pipeline, pipeline[-1]), (search, search.best_estimator_)):
        assert export_text(wrapped) == export_text(inner)
        assert export_dict(wrapped) == export_dict(inner)
        assert explain(wrapped, X, max_samples=3) == explain(inner, X, max_samples=3)
        assert aggregate_importances(wrapped) == aggregate_importances(inner)
        assert describe_expressions(wrapped) == describe_expressions(inner)


def test_errors(conditional):
    """Spec 08 section 5: unfitted, unsupported types and detached models."""
    db, X, _, tree = conditional
    unfitted = RelationalDecisionTreeClassifier(db, **RELATIONAL)
    functions = (export_text, export_dict, aggregate_importances, describe_expressions)
    for function in functions:
        with pytest.raises(NotFittedError):
            function(unfitted)
        with pytest.raises(NotFittedError):
            function(GridSearchCV(unfitted, {"max_depth": [1]}))
        with pytest.raises(TypeError, match="RelationalDecisionTreeClassifier"):
            function(DecisionTreeClassifier().fit([[0], [1]], [0, 1]))
    with pytest.raises(NotFittedError):
        explain(unfitted, X)
    with pytest.raises(TypeError, match="export_text accepts"):
        export_text(RelationalRandomForestClassifier(db, **RELATIONAL))
    with pytest.raises(ValueError, match="class_names"):
        export_text(tree, class_names=["only one"])
    detached = detach(tree)
    assert export_text(detached) == export_text(tree)
    assert aggregate_importances(detached, by="table") == aggregate_importances(
        tree, by="table"
    )
