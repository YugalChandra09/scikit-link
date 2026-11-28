"""The relational tree, and the forest built from it, through their public API.

TREE-01, ENS-01: hyperparameters named as in scikit-learn accept exactly the
values scikit-learn accepts. TREE-01 and TREE-15: ``max_features`` keeps
scikit-learn's meaning, so a node goes on drawing candidate groups until it
finds a valid split. API-08: inputs with more categories or bins than 16-bit
codes can hold are split exactly, not on wrapped-around codes. TREE-20, ENS-14:
``feature_importances_`` has one entry per column of ``X`` and the importance of
questions that are not columns of ``X`` goes to the key column. A-TREE-5
(TREE-03): integer weights are repeated rows, and duplicating every child row
does not change a tree that only asks scale-free questions. As in scikit-learn,
a row of weight zero is as good as absent: it leaves no trace in bins,
condition cuts, rounded thresholds or category vocabularies. Recording split
candidates (``record_candidates``) changes nothing else that is learned; the
first candidate of a node is exactly its split, in any kind of fit, and the
candidates add little to a pickled tree. What a fixed-seed relational fit learns
(nodes and candidates) is pinned, so that speed-ups of the split search stay
exact; sibling subtraction learns the same trees as the direct search, and what
the search keeps in memory stays bounded for deep trees and for samples that
reach thousands of rows.
"""

import dataclasses
import hashlib
import json
import pickle
import tracemalloc

import numpy as np
import pytest
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklink import detach
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.inspection import export_dict, export_text
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.utils._testing import export_tables, rebuild  # noqa: PLC2701

# ------------------------------------------------------- shared parameters
TREE_VALUES = [
    ("min_samples_leaf", 1),
    ("min_samples_leaf", 0),
    ("min_samples_leaf", 0.5),
    ("min_samples_leaf", 1.0),
    ("min_samples_split", 1),
    ("min_samples_split", 1.0),
    ("min_samples_split", 0.0),
    ("min_weight_fraction_leaf", 0.5),
    ("min_weight_fraction_leaf", 0.6),
    ("max_depth", 0),
    ("max_leaf_nodes", 1),
    ("max_features", 0.0),
    ("max_features", 1.0),
    ("max_features", "log2"),
    ("min_impurity_decrease", -1.0),
]
# scikit-learn 1.9 accepts more draws than rows; sklink always does.
_BEFORE_19 = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) < (1, 9)
_SINCE_19 = pytest.mark.skipif(_BEFORE_19, reason="range of scikit-learn 1.9")
FOREST_VALUES = [
    ("max_samples", 0),
    pytest.param("max_samples", 500, marks=_SINCE_19),
    ("max_samples", 0.5),
    pytest.param("max_samples", 2.5, marks=_SINCE_19),
    ("max_samples", 0.0),
    ("n_estimators", 0),
]


def _accepts(estimator, X, y):
    try:
        estimator.fit(X, y)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    ("ours", "reference", "name", "value"),
    [
        (RelationalDecisionTreeClassifier, DecisionTreeClassifier, *case)
        for case in TREE_VALUES
    ]
    + [
        (RelationalRandomForestClassifier, RandomForestClassifier, *case)
        for case in TREE_VALUES[:4]
    ]
    + [
        pytest.param(
            RelationalRandomForestClassifier,
            RandomForestClassifier,
            *(case.values if hasattr(case, "values") else case),
            marks=getattr(case, "marks", ()),
        )
        for case in FOREST_VALUES
    ],
    ids=lambda v: v.__name__ if isinstance(v, type) else repr(v),
)
def test_valid_values_match_scikit_learn(ours, reference, name, value):
    rng = np.random.default_rng(0)
    X = rng.random((60, 3))
    y = rng.integers(0, 2, 60)
    params = {name: value}
    if issubclass(reference, RandomForestClassifier):
        params["n_estimators"] = params.get("n_estimators", 3)
    expected = _accepts(reference(random_state=0, **params), X, y)
    assert _accepts(ours(random_state=0, **params), X, y) == expected


# ------------------------------------------------------------- split search
@pytest.mark.parametrize("max_features", [1, "sqrt"])
def test_max_features_search_goes_on_until_a_valid_split(max_features):
    """Distinct rows with random labels are fitted perfectly, as by scikit-learn,
    even when every drawn binary feature is constant at a deep node."""
    rng = np.random.default_rng(0)
    X = np.unique(rng.integers(0, 2, size=(400, 12)).astype(np.float64), axis=0)
    y = rng.integers(0, 2, size=len(X))
    reference = DecisionTreeClassifier(max_features=max_features, random_state=0)
    assert reference.fit(X, y).score(X, y) == 1.0
    tree = RelationalDecisionTreeClassifier(max_features=max_features, random_state=0)
    assert tree.fit(X, y).score(X, y) == 1.0


def test_codes_wider_than_16_bits():
    """A categorical column with more than 65 536 labels and ``max_bins`` above
    65 536 give the exact one-node rule."""
    n = 66_000
    values = np.arange(n, dtype=np.float64)
    y = (values >= 65_800).astype(np.int64)

    tree = RelationalDecisionTreeClassifier(max_depth=1, max_bins=70_000)
    tree.fit(values[:, None], y)
    assert tree.tree_.threshold[0] == 65_799.5
    assert tree.score(values[:, None], y) == 1.0

    labels = np.asarray([f"c{i:05d}" for i in range(n)], dtype=object)[:, None]
    tree = RelationalDecisionTreeClassifier(max_depth=1).fit(labels, y)
    assert tree.score(labels, y) == 1.0


# -------------------------------------------------------------- importances
@pytest.mark.parametrize(
    "key", [None, "customer_id", 0], ids=["inferred", "name", "position"]
)
@pytest.mark.parametrize(
    "estimator",
    [RelationalDecisionTreeClassifier, RelationalRandomForestClassifier],
    ids=["tree", "forest"],
)
def test_relational_importance_goes_to_the_key_column(estimator, key):
    database, keys, y = make_relational_classification(
        150, signal="conditional", n_noise_root=1, output="numpy", random_state=0
    )
    score = np.random.default_rng(0).random(len(y))
    X = np.column_stack((keys[:, 0], score))
    if key != 0:
        # Key names (given or inferred from the primary key) need a data frame.
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame({"customer_id": keys[:, 0], "score": score})
    params = (
        {"n_estimators": 3} if estimator is RelationalRandomForestClassifier else {}
    )
    model = estimator(
        database, entity="customers", key=key, max_depth=3, random_state=0, **params
    ).fit(X, y)
    importances = model.feature_importances_
    assert importances.shape == (2,)
    assert importances.sum() == pytest.approx(1.0)
    assert np.all(importances >= 0)
    relational = sum(
        value
        for name, value in model.expression_importances_.items()
        if name not in {"score", "x1"}
    )
    assert importances[0] == pytest.approx(relational)


# ------------------------------------------------------------------ weights
TREE = {
    "entity": "customers",
    "key": 0,
    "max_depth": 4,
    "max_conditions": 2,
    "random_state": 0,
}


@pytest.mark.parametrize("seed", [0, 1])
def test_integer_sample_weight_is_repeating_rows(seed):
    """A-TREE-5, TREE-03: a tree fitted with integer weights is the tree fitted
    on ``X`` with each row repeated that many times."""
    database, X, y = make_relational_classification(
        120, signal="mixed", flip_y=0.1, output="numpy", random_state=seed
    )
    weight = np.random.default_rng(seed).integers(1, 4, len(y))
    weighted = RelationalDecisionTreeClassifier(database, **TREE)
    weighted.fit(X, y, sample_weight=weight)
    rows = np.repeat(np.arange(len(y)), weight)
    repeated = RelationalDecisionTreeClassifier(database, **TREE).fit(X[rows], y[rows])
    assert export_text(weighted, show_weights=True) == export_text(
        repeated, show_weights=True
    )
    np.testing.assert_array_equal(weighted.predict_proba(X), repeated.predict_proba(X))


def test_duplicated_child_rows_leave_a_mean_tree_unchanged():
    """A-TREE-5: each entity's orders appear twice; means do not move, so a tree
    on unconditioned means is the same tree."""
    database, X, y = make_relational_classification(
        150, signal="child_numeric", flip_y=0.05, output="numpy", random_state=0
    )
    tables = export_tables(database)
    orders = tables["orders"]
    doubled = {
        name: np.concatenate([column, column]) for name, column in orders.items()
    }
    n = len(orders["order_id"])
    doubled["order_id"] = np.concatenate(
        [orders["order_id"], orders["order_id"].max() + 1 + np.arange(n)]
    )
    twice = rebuild(database, {**tables, "orders": doubled})
    params = {**TREE, "max_conditions": 0, "primitives": ["mean"]}
    params["max_relationship_depth"] = 1
    tree = RelationalDecisionTreeClassifier(database, **params).fit(X, y)
    assert any("mean(orders." in e.name for e in tree.expressions_)
    other = RelationalDecisionTreeClassifier(twice, **params).fit(X, y)
    assert [e.name for e in other.expressions_] == [e.name for e in tree.expressions_]
    np.testing.assert_array_equal(other.tree_.feature, tree.tree_.feature)
    # A mean over twice the rows may differ in the last bit, nothing more.
    np.testing.assert_allclose(other.tree_.threshold, tree.tree_.threshold, rtol=1e-12)
    np.testing.assert_array_equal(other.tree_.value, tree.tree_.value)
    np.testing.assert_array_equal(other.predict_proba(X), tree.predict_proba(X))


def _zero_weight_case(kind):
    """Model, X, y and weights where the zero-weight rows stand out."""
    rng = np.random.default_rng(0)
    if kind == "flat":
        n = 200
        X = np.empty((n, 2), dtype=object)
        X[:, 0] = rng.normal(size=n)
        X[:, 1] = rng.choice(["a", "b", "c"], n)
        y = X[:, 0].astype(float) + (X[:, 1] == "b") + rng.normal(0, 0.1, n)
        weight = (rng.random(n) > 0.2).astype(np.float64)
        # Values and labels seen only in rows of weight zero.
        X[weight == 0, 0] = rng.normal(10.0, 5.0, int((weight == 0).sum()))
        X[weight == 0, 1] = "zero"
        model = RelationalDecisionTreeRegressor(max_depth=4, max_bins=8)
        return model, X, y, weight
    database, X, y = make_relational_classification(
        160, signal="mixed", flip_y=0.1, output="numpy", random_state=0
    )
    weight = rng.integers(0, 3, len(y)).astype(np.float64)
    params = {**TREE, "max_bins": 8, "max_condition_bins": 8, "max_categories": 2}
    if kind == "forest":
        params.pop("max_depth")
        model = RelationalRandomForestClassifier(
            database, n_estimators=3, bootstrap=False, max_depth=4, **params
        )
    else:
        model = RelationalDecisionTreeClassifier(database, **params)
    return model, X, y, weight


@pytest.mark.parametrize("kind", ["flat", "tree", "forest"])
def test_zero_weight_rows_are_as_if_absent(kind):
    model, X, y, weight = _zero_weight_case(kind)
    kept = weight > 0
    weighted = sklearn.clone(model).fit(X, y, sample_weight=weight)
    without = sklearn.clone(model).fit(X[kept], y[kept], sample_weight=weight[kept])
    trees = getattr(weighted, "estimators_", [weighted])
    others = getattr(without, "estimators_", [without])
    for tree, other in zip(trees, others, strict=True):
        assert export_text(tree, show_weights=True) == export_text(
            other, show_weights=True
        )
    predict = "predict_proba" if kind != "flat" else "predict"
    np.testing.assert_allclose(
        getattr(weighted, predict)(X), getattr(without, predict)(X)
    )


# ------------------------------------------------------- split candidates
def _without_candidates(description):
    """An export with no candidates and no record_candidates parameter."""
    out = json.loads(json.dumps(description))
    out["params"].pop("record_candidates")
    for nodes in [t["nodes"] for t in out.get("estimators", [])] or [out["nodes"]]:
        for node in nodes:
            node.pop("candidates", None)
    return out


@pytest.mark.parametrize(
    "estimator", [RelationalDecisionTreeClassifier, RelationalRandomForestClassifier]
)
def test_record_candidates_changes_nothing_else(estimator):
    """record_candidates only adds the candidates: the same model, export and
    predictions for 0, 1 and 5; 0 records nothing and 1 only each node's
    question. It is validated in fit like the other parameters."""
    database, X, y = make_relational_classification(
        200, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    params = {"entity": "customers", "key": 0, "max_conditions": 2, "random_state": 0}
    if estimator is RelationalRandomForestClassifier:
        params["n_estimators"] = 3
    fitted = {k: estimator(database, record_candidates=k, **params) for k in (0, 1, 5)}
    exports = {k: export_dict(model.fit(X, y)) for k, model in fitted.items()}
    for k in (1, 5):
        assert _without_candidates(exports[k]) == _without_candidates(exports[0])
        np.testing.assert_array_equal(
            fitted[k].predict_proba(X), fitted[0].predict_proba(X)
        )
    for k, model in fitted.items():
        for tree in getattr(model, "estimators_", [model]):
            table = tree.tree_.candidates
            if k == 0:
                assert table is None
                continue
            splits = tree.tree_.children_left != -1
            counts = np.diff(table.offsets)
            assert np.all(counts[~splits] == 0)
            assert np.all((counts[splits] >= 1) & (counts[splits] <= k))
            assert k == 1 or counts.max() > 1
    for value in (-1, 1.5, True, "5", None):
        with pytest.raises(ValueError, match="record_candidates must be an integer"):
            estimator(database, record_candidates=value, **params).fit(X, y)


def _random_case(seed):
    """A random fit: flat or relational, classification or regression, with
    random max_features, max_leaf_nodes, sample weights and record_candidates."""
    rng = np.random.default_rng(seed)
    classification = bool(seed % 2)
    params = {
        "max_depth": int(rng.integers(2, 7)),
        "max_features": [None, 0.5, "sqrt", 2][seed % 4],
        "max_leaf_nodes": [None, int(rng.integers(3, 12))][(seed // 2) % 2],
        "record_candidates": int(rng.choice([1, 3, 5, 8])),
        "random_state": seed,
    }
    if seed % 3:
        database, X, y = make_relational_classification(
            150, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=seed
        )
        params.update(
            database=database,
            entity="customers",
            key=0,
            max_conditions=int(rng.integers(0, 3)),
        )
        n = len(y)
    else:
        n = 200
        X = np.empty((n, 4), dtype=object)
        X[:, 0] = rng.normal(size=n)
        X[:, 1] = np.where(rng.random(n) < 0.15, np.nan, rng.integers(0, 6, n))
        X[:, 2] = rng.choice(["a", "b", "c", "d"], n)
        X[:, 3] = rng.integers(0, 3, n).astype(float)
        y = (X[:, 0].astype(float) > 0) ^ (X[:, 2] == "b") ^ (rng.random(n) < 0.1)
    y = y.astype(np.int64) if classification else y + rng.normal(scale=0.3, size=n)
    weight = [None, rng.integers(0, 4, n).astype(float), rng.uniform(0.1, 3, n)][
        (seed // 4) % 3
    ]
    estimator = (
        RelationalDecisionTreeClassifier
        if classification
        else RelationalDecisionTreeRegressor
    )
    return estimator(**params), X, y, weight


def test_candidates_pickle_small_and_exact():
    """Recorded candidates add little to a saved tree (they pickle as a
    compressed table of names and numbers) and come back exactly."""
    database, X, y = make_relational_classification(
        400, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    params = {"entity": "customers", "key": 0, "random_state": 0}
    sizes = {}
    for k in (0, 5):
        tree = RelationalDecisionTreeClassifier(database, record_candidates=k, **params)
        sizes[k] = len(pickle.dumps(detach(tree.fit(X, y))))
    assert sizes[5] < 1.2 * sizes[0]
    # Categorical candidates, and the arrays with their dtypes, round trip.
    model, X, y, weight = _random_case(9)
    table = model.fit(X, y, sample_weight=weight).tree_.candidates
    assert table.is_categorical.any()
    restored = pickle.loads(pickle.dumps(model))
    assert export_dict(restored) == export_dict(model)
    again = restored.tree_.candidates
    assert again.names == table.names
    for field in dataclasses.fields(table):
        mine, theirs = getattr(table, field.name), getattr(again, field.name)
        if isinstance(mine, np.ndarray):
            assert mine.dtype == theirs.dtype
            assert theirs.flags.writeable
            np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("seed", range(16))
def test_first_candidate_is_the_split_of_the_node(seed):
    """In random fits (flat and relational, classification and regression, with
    max_features, max_leaf_nodes and sample weights), the first candidate of
    every split node is exactly its split, no other candidate beats it, and
    leaves have none."""
    model, X, y, weight = _random_case(seed)
    model.fit(X, y, sample_weight=weight)
    k = model.record_candidates
    nodes = export_dict(model)["nodes"]
    n_split = 0
    for node in nodes:
        if node["leaf"]:
            assert "candidates" not in node
            continue
        n_split += 1
        first, *rest = node["candidates"]
        assert len(rest) < k
        assert first == {
            "expression": node["expression_name"],
            "kind": "categorical" if node["split"] == "categorical" else "numeric",
            "threshold": node["threshold"],
            "categories": node["left_categories"],
            "missing_go_to_left": node["missing_go_to_left"],
            "improvement": node["improvement"],
            "refined": first["refined"],
        }
        improvements = [c["improvement"] for c in rest]
        assert improvements == sorted(improvements, reverse=True)
        tolerance = 1e-9 * max(1.0, first["improvement"])
        assert all(i <= first["improvement"] + tolerance for i in improvements)
    assert n_split == int(np.sum(model.tree_.children_left != -1)) >= 1


def _rounded(value):
    """``value`` with every float written to 10 significant digits."""
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


@pytest.mark.parametrize(
    ("max_leaf_nodes", "expected"),
    [(None, "4149f061f9a0fa9d"), (12, "1ecee2193247a9c1")],
)
def test_fixed_seed_fit_is_pinned(max_leaf_nodes, expected):
    """The split search takes shortcuts that must not change any result
    (histograms of a node from its parent's minus its sibling's, small nodes
    scored on their own values, compact condition codes). A fully grown
    relational tree, depth-first and best-first, with two conditions, missing
    values and recorded candidates, keeps exactly the nodes it had when pinned.
    Floats are pinned to 10 significant digits: last-bit differences between
    platforms (in the generated data or in NumPy's sums) do not count, any
    real change of a split does. A deliberate change of what is learned updates
    the digests."""
    database, X, y = make_relational_classification(
        300, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    model = RelationalDecisionTreeClassifier(
        database,
        entity="customers",
        key=0,
        max_conditions=2,
        max_leaf_nodes=max_leaf_nodes,
        random_state=0,
    ).fit(X, y)
    nodes = _rounded(export_dict(model)["nodes"])
    text = json.dumps(nodes, sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == expected, text[:2000]


@pytest.mark.parametrize("max_leaf_nodes", [None, 30])
@pytest.mark.parametrize("weights", ["none", "integer", "class"])
def test_sibling_subtraction_is_exact(max_leaf_nodes, weights):
    """With integer statistics and every group searched, a node's condition
    histograms are its parent's minus its sibling's. ``max_features=1.0``
    searches the same groups the direct way, so both fits learn exactly the
    same tree, candidates included, on every platform (no reference values)."""
    database, X, y = make_relational_classification(
        800, signal="mixed", flip_y=0.15, missing_rate=0.1, random_state=3
    )
    rng = np.random.default_rng(0)
    params = {
        "entity": "customers",
        "key": 0,
        "max_conditions": 2,
        "max_leaf_nodes": max_leaf_nodes,
        "record_candidates": 4,
        "random_state": 0,
    }
    weight = None
    if weights == "integer":
        weight = rng.integers(0, 4, len(y)).astype(float)
    elif weights == "class":
        params["class_weight"] = {0: 1, 1: 3}
    exports = [
        export_dict(
            RelationalDecisionTreeClassifier(
                database, max_features=max_features, **params
            ).fit(X, y, sample_weight=weight)
        )["nodes"]
        for max_features in (None, 1.0)
    ]
    assert sum(not node["leaf"] for node in exports[0]) > 10
    assert exports[0] == exports[1]


def test_one_sample_with_many_rows_keeps_memory_low():
    """A sample that reaches thousands of rows does not make the fit hold
    tables that grow with the square of its number of rows."""
    database, X, y = make_relational_classification(
        400, signal="mixed", flip_y=0.1, random_state=0
    )
    tables = export_tables(database)
    orders = tables["orders"]
    n_extra = 4000
    picked = np.random.default_rng(0).integers(0, len(orders["order_id"]), n_extra)
    extra = {name: values[picked] for name, values in orders.items()}
    extra["order_id"] = np.arange(n_extra) + int(orders["order_id"].max()) + 1
    extra["customer_id"] = np.full(n_extra, orders["customer_id"][0])
    tables["orders"] = {k: np.concatenate([orders[k], extra[k]]) for k in orders}
    model = RelationalDecisionTreeClassifier(
        rebuild(database, tables), entity="customers", key=0, random_state=0
    )
    tracemalloc.start()
    try:
        model.fit(X, y)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100 * 2**20


def test_deep_growth_caps_the_histograms_it_keeps():
    """Sibling subtraction keeps histograms for the pairs of nodes waiting on
    the depth-first stack; their total is capped, so a deep fit with many
    conditions holds a bounded amount on top of its training data."""
    database, X, y = make_relational_classification(
        400, signal="mixed", flip_y=0.4, n_noise_child=14, random_state=1
    )
    model = RelationalDecisionTreeClassifier(
        database, entity="customers", key=0, max_bins=1000, random_state=0
    )
    tracemalloc.start()
    try:
        model.fit(X, y)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert model.get_depth() >= 8
    assert peak < 150 * 2**20
