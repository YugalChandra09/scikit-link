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
condition cuts, rounded thresholds or category vocabularies.
"""

import numpy as np
import pytest
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.inspection import export_text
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
