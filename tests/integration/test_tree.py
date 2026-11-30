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
reach thousands of rows or look up many numeric columns. Without lookups, a
backend written before lookups existed still fits trees and forests, and a
model pickled before lookups existed loads as one without them.
"""

import copy
import dataclasses
import hashlib
import json
import pickle
import re
import tracemalloc

import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import sklink.engine
from sklink import Database, config_context, detach
from sklink.datasets import make_relational_classification, make_relational_regression
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalRandomForestClassifier,
)
from sklink.feature_extraction import RelationalFeaturizer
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
        for case in TREE_VALUES[1:3]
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


def test_quantiles_at_minimum_keep_a_split_for_a_varying_feature():
    """A heavy minimum must stay separable from the other training values."""
    X = np.arange(8, dtype=float)[:, None]
    y = X[:, 0] > 0
    weights = np.array([80, 1, 1, 1, 1, 1, 1, 1])
    model = RelationalDecisionTreeClassifier(max_bins=4, max_depth=1, random_state=0)
    weighted = clone(model).fit(X, y, sample_weight=weights)
    repeated = clone(model).fit(np.repeat(X, weights, axis=0), np.repeat(y, weights))
    for tree in (weighted, repeated):
        np.testing.assert_array_equal(tree.predict(X), y)
        assert tree.tree_.threshold[0] == 0.5


def test_codes_wider_than_16_bits():
    """A categorical column with more than 65 536 labels and ``max_bins`` above
    65 536 give the exact one-node rule. The labels of the positive class, the
    last ten codes, have 20 samples each: a category needs 10 to be ordered
    in a split, and the others, of one sample each, go right."""
    n = 66_000
    values = np.arange(n, dtype=np.float64)
    y = (values >= 65_800).astype(np.int64)

    tree = RelationalDecisionTreeClassifier(max_depth=1, max_bins=70_000)
    tree.fit(values[:, None], y)
    assert tree.tree_.threshold[0] == 65_799.5
    assert tree.score(values[:, None], y) == 1.0

    names = np.asarray([f"c{i:05d}" for i in range(n)], dtype=object)
    labels = np.concatenate((names[:-10], np.repeat(names[-10:], 20)))[:, None]
    y = np.repeat([0, 1], [n - 10, 200])
    tree = RelationalDecisionTreeClassifier(max_depth=1).fit(labels, y)
    assert max(tree.tree_.categories_left[0]) >= 2**16
    assert tree.score(labels, y) == 1.0


# -------------------------------------------------------------- importances
@pytest.mark.parametrize("key", [None, 0], ids=["inferred", "position"])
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


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    "params",
    [
        {"max_conditions": 1},
        {"max_conditions": 2},
        {"max_conditions": 2, "max_categories": 1, "max_condition_bins": 3},
        {"max_conditions": 2, "condition_penalty": 2.0},
    ],
    ids=["one-condition", "two-conditions", "ranked-categories", "penalized"],
)
def test_integer_sample_weight_is_repeating_rows(task, params):
    """A-TREE-5, TREE-03: a tree fitted with integer weights is the tree fitted
    on ``X`` with each row repeated that many times, also when categories are
    ranked and get fewer cuts than ranks, and when conditions pay a cost in
    units of the mean weight per row. Gains equal in exact arithmetic but
    summed in another order are tied, not decided by rounding: in regression,
    ``argmax`` over such gains grew another tree on most seeds."""
    if task == "classification":
        database, X, y = make_relational_classification(
            120, signal="mixed", flip_y=0.1, output="numpy", random_state=0
        )
        model = RelationalDecisionTreeClassifier
    else:
        database, X, y = make_relational_regression(
            120, signal="mixed", noise=0.3, output="numpy", random_state=0
        )
        model = RelationalDecisionTreeRegressor
    weight = np.random.default_rng(0).integers(1, 4, len(y))
    weighted = model(database, **{**TREE, **params})
    weighted.fit(X, y, sample_weight=weight)
    rows = np.repeat(np.arange(len(y)), weight)
    repeated = model(database, **{**TREE, **params}).fit(X[rows], y[rows])
    if params.get("max_categories") == 1:
        assert any(" in (" in e.name for e in weighted.expressions_)
    assert export_text(weighted, show_weights=True) == export_text(
        repeated, show_weights=True
    )
    if task == "classification":
        np.testing.assert_array_equal(
            weighted.predict_proba(X), repeated.predict_proba(X)
        )
    else:
        # Leaf means of weighted and repeated targets differ by rounding.
        np.testing.assert_allclose(weighted.predict(X), repeated.predict(X), rtol=1e-12)


def _shared_merchants(n, seed):
    """Customers labelled by their age, most of whose orders are at a merchant
    they share with two others: high-cardinality categories, ranked in
    conditions and ordered in splits on ``mode(orders.merchant)``."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n).astype(float)
    y = ((age > 50) ^ (rng.random(n) < 0.2)).astype(int)
    n_orders = rng.integers(1, 6, n)
    customer = np.repeat(np.arange(n), n_orders)
    merchant = np.where(
        rng.random(customer.size) < 0.8,
        customer // 3,
        rng.integers(0, n // 3, customer.size),
    )
    database = Database(
        {
            "customers": {"customer_id": np.arange(n), "age": age},
            "orders": {
                "order_id": np.arange(customer.size),
                "customer_id": customer,
                "merchant": np.array([f"m{j:04d}" for j in merchant], dtype=object),
                "amount": rng.lognormal(3, 0.5, customer.size),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    return database, np.arange(n)[:, None], y


@pytest.mark.parametrize(
    "model",
    [
        RelationalDecisionTreeClassifier(max_depth=6),
        RelationalDecisionTreeClassifier(max_depth=6, class_weight="balanced"),
        RelationalDecisionTreeRegressor(max_depth=6),
        RelationalRandomForestClassifier(n_estimators=3, max_depth=6),
        RelationalGradientBoostingClassifier(n_estimators=5),
    ],
    ids=["tree", "balanced-tree", "regressor", "forest", "boosting"],
)
def test_the_scale_of_sample_weights_changes_nothing(model):
    """TREE-03: the minimum sizes of the search (categories ordered in a
    categorical split, nodes scored by sorting) and the smoothing of ranked
    categories are in units of the mean weight per distinct sample, so that
    normalized weights, or small uniform weights, grow the trees of the
    weights they scale. With sizes in units of weight, every category of
    normalized weights fell below the minimum. Scaling by a power of two is
    exact; another scale can still differ by rounding where two gains or
    quantiles are equal in exact arithmetic."""
    database, X, y = _shared_merchants(400, seed=0)
    weight = np.random.default_rng(1).integers(1, 4, len(y)).astype(float)
    model.set_params(database=database, entity="customers", key=0, random_state=0)

    def trees(sample_weight):
        fitted = clone(model).fit(X, y, sample_weight=sample_weight)
        estimators = np.ravel(getattr(fitted, "estimators_", [fitted]))
        return [export_text(e).replace("-0.000", "0.000") for e in estimators]

    reference = trees(weight)
    assert any("mode(orders.merchant)" in t for t in reference) or any(
        " in (" in t for t in reference
    )
    assert trees(weight / weight.sum()) == reference
    # The forest draws its samples with probabilities set by any given weights.
    unit = np.ones(len(y)) if hasattr(model, "bootstrap") else None
    # A power of two: a node whose samples share one residual can split on a
    # gain of rounding alone, and at another scale, such as 0.01, that split
    # moves or vanishes.
    assert trees(np.full(len(y), 2.0**-7)) == trees(unit)


def test_condition_penalty_takes_conditions_out_of_the_tree():
    """Each learned condition pays a cost before it is chosen: the higher the
    penalty, the fewer splits on conditioned aggregates, down to none, while
    the questions without conditions still split. A question whose conditions
    do not pay for themselves is not asked."""
    database, X, y = make_relational_classification(300, signal="mixed", random_state=0)
    conditioned, splits = [], []
    for penalty in [0.0, 8.0, 1000.0]:
        tree = RelationalDecisionTreeClassifier(
            database,
            entity="customers",
            key=0,
            max_conditions=2,
            condition_penalty=penalty,
            random_state=0,
        ).fit(X, y)
        names = [
            n["expression_name"] for n in export_dict(tree)["nodes"] if not n["leaf"]
        ]
        conditioned.append(sum("[" in name for name in names))
        splits.append(len(names))
    assert conditioned[0] > conditioned[1] > conditioned[2] == 0
    assert splits[2] > 0


@pytest.mark.parametrize(
    ("model", "leaves"),
    [
        (RelationalDecisionTreeClassifier, {}),
        (RelationalGradientBoostingClassifier, {}),
        (RelationalDecisionTreeClassifier, {"min_samples_leaf": 0.1}),
        (RelationalDecisionTreeClassifier, {"min_weight_fraction_leaf": 0.1}),
    ],
    ids=["tree", "boosting", "fraction-leaves", "weight-leaves"],
)
def test_searching_on_a_sample_still_finds_the_conditions(model, leaves):
    """With ``max_search_samples`` below the number of samples, large nodes
    search their related rows on a random sample of that size and score the
    best questions on all their samples: the planted conditional signal is
    still found, and its improvement is measured on all samples. The leaf
    limits shrink with the share of samples searched on, or a sample of 200
    rows could never hold two leaves of 10 % of 2000. With the cap at least the
    number of samples, the model is the one that searches on all of them."""
    database, X, y = make_relational_classification(
        2000, signal="conditional", random_state=0
    )
    params = {
        "entity": "customers",
        "key": 0,
        "max_depth": 3,
        "random_state": 0,
        **leaves,
    }
    if model is RelationalGradientBoostingClassifier:
        params["n_estimators"] = 5

    def fit(search):
        return model(database, max_search_samples=search, **params).fit(X, y)

    def nodes(fitted):
        trees = np.ravel(getattr(fitted, "estimators_", [fitted]))
        return [n for t in trees for n in export_dict(t)["nodes"]]

    exact, sampled = fit(None), fit(200)
    assert _rounded(nodes(sampled)) != _rounded(nodes(exact))
    root = next(n for n in nodes(sampled) if not n["leaf"])
    assert "[" in root["expression_name"]
    assert sampled.score(X, y) >= exact.score(X, y) - 0.02
    assert _rounded(nodes(fit(len(y)))) == _rounded(nodes(exact))


@pytest.mark.parametrize(
    "random_state",
    [0, np.random.RandomState(np.random.PCG64(0))],
    ids=["seed", "pcg64-random-state"],
)
def test_the_search_sample_moves_no_other_random_draw(random_state):
    """The search sample has a random stream of its own, seeded by the tree's
    without drawing from it, whatever its bit generator. With the cap just
    below the number of samples only the root searches on a sample; its
    question is on the entity's own columns, so the children get the same
    samples, and their ``max_features`` draws are those of a tree that never
    searches on a sample."""
    database, X, y = make_relational_classification(800, signal="root", random_state=0)

    def fit(search):
        tree = RelationalDecisionTreeClassifier(
            database,
            entity="customers",
            key=0,
            max_depth=4,
            max_features=0.5,
            max_search_samples=search,
            record_candidates=0,
            random_state=copy.deepcopy(random_state),
        ).fit(X, y)
        return _rounded(export_dict(tree)["nodes"])

    exact, sampled = fit(None), fit(len(y) - 1)
    assert "[" not in exact[0]["expression_name"]
    assert sampled == exact


@pytest.mark.parametrize(
    "model",
    [
        RelationalDecisionTreeClassifier,
        RelationalRandomForestClassifier,
        RelationalGradientBoostingClassifier,
    ],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "5"])
def test_max_search_samples_must_be_a_positive_integer_or_none(model, value):
    database, X, y = make_relational_classification(60, random_state=0)
    estimator = model(database, entity="customers", key=0, max_search_samples=value)
    message = f"max_search_samples must be an integer >= 1 or None, got {value!r}."
    with pytest.raises(ValueError, match=re.escape(message)):
        estimator.fit(X, y)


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


# _random_case repeats its kinds of fit every 12 seeds.
@pytest.mark.parametrize("seed", range(12))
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
    ("max_leaf_nodes", "max_lookup_depth", "expected"),
    [
        (None, 0, "4149f061f9a0fa9d"),
        (12, 0, "1ecee2193247a9c1"),
        (None, 1, "28f81d88633bda98"),
        (12, 1, "f393471348501e2f"),
    ],
)
def test_fixed_seed_fit_is_pinned(max_leaf_nodes, max_lookup_depth, expected):
    """The split search takes shortcuts that must not change any result
    (histograms of a node from its parent's minus its sibling's, small nodes
    scored on their own values, compact condition codes). A fully grown
    relational tree, depth-first and best-first, with two conditions, missing
    values and recorded candidates, keeps exactly the nodes it had when pinned.
    Floats are pinned to 10 significant digits: last-bit differences between
    platforms (in the generated data or in NumPy's sums) do not count, any
    real change of a split does. A deliberate change of what is learned updates
    the digests. Without lookups the digests are those pinned before lookups
    existed, and without ``condition_penalty`` those pinned before it."""
    database, X, y = make_relational_classification(
        300, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    model = RelationalDecisionTreeClassifier(
        database,
        entity="customers",
        key=0,
        max_conditions=2,
        max_leaf_nodes=max_leaf_nodes,
        max_lookup_depth=max_lookup_depth,
        condition_penalty=0.0,
        random_state=0,
    ).fit(X, y)
    nodes = _rounded(export_dict(model)["nodes"])
    text = json.dumps(nodes, sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == expected, text[:2000]


@pytest.mark.parametrize(
    ("weights", "max_leaf_nodes"),
    [("none", None), ("integer", 30), ("class", 30)],
)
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


@pytest.mark.parametrize("temporal", [False, True], ids=["static", "temporal"])
def test_lookup_conditions_learn_what_predict_evaluates(temporal):
    """Conditions on a looked-up parent (the product of an order line) are
    learned from the training rows and evaluated by the engine at predict time
    with the same values: order lines without a product (orphan or null key)
    and, in temporal mode, products launched after the cutoff are missing in
    both. Every training sample reaches, through ``apply``, the leaf it was
    grown into, and the fitted schema keeps the looked-up table."""
    database, X, y = make_relational_classification(
        400, signal="multihop", with_time=temporal, output="numpy", random_state=0
    )
    tables = export_tables(database)
    rng = np.random.default_rng(0)
    product = tables["order_items"]["product_id"].astype(object)
    gap = rng.random(len(product))
    product[gap < 0.1] = 10_000
    product[(gap >= 0.1) & (gap < 0.15)] = None
    tables["order_items"]["product_id"] = product
    options = {"orphans": "ignore"}
    if temporal:
        n_products = len(tables["products"]["product_id"])
        launch = np.datetime64("2024-01-01") + rng.integers(0, 120, n_products)
        tables["products"]["launched_at"] = launch.astype("datetime64[ns]")
        options["time_columns"] = {"orders": "created_at", "products": "launched_at"}
    database = rebuild(database, tables, **options)
    model = RelationalDecisionTreeClassifier(
        database,
        entity="customers",
        key=0,
        time=1 if temporal else None,
        max_depth=4,
        max_conditions=2,
        random_state=0,
    ).fit(X, y)
    looked_up = [
        e
        for e in model.expressions_
        if any(c.lookup.hops for c in getattr(e, "where", ()))
    ]
    assert looked_up, [e.name for e in model.expressions_]
    leaves = np.flatnonzero(model.tree_.children_left == -1)
    reached = np.bincount(model.apply(X), minlength=model.tree_.node_count)
    np.testing.assert_array_equal(reached[leaves], model.tree_.n_node_samples[leaves])
    assert "products" in model.schema_.table_names


class _LegacySession:
    """A session whose methods take no ``lookup``, as before lookups existed."""

    def __init__(self, session):
        self.session = session
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.session, name)

    def child_block(self, path, columns, resolved, visibility):
        self.calls += 1
        return self.session.child_block(path, columns, resolved, visibility)

    def column_stats(self, path, column, resolved, visibility, *, kind, k=None):
        self.calls += 1
        return self.session.column_stats(
            path, column, resolved, visibility, kind=kind, k=k
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.session.close()


class _LegacyBackend:
    name = "legacy"

    def __init__(self):
        self.sessions = []

    def open(self, database, *, n_threads=1):
        session = _LegacySession(
            sklink.engine.get_backend("numpy").open(database, n_threads=n_threads)
        )
        self.sessions.append(session)
        return session


@pytest.mark.parametrize("estimator", ["tree", "forest", "featurizer"])
def test_a_backend_without_lookups_fits_with_max_lookup_depth_zero(
    monkeypatch, estimator
):
    """With ``max_lookup_depth=0`` no ``lookup`` keyword reaches the backend,
    so a backend written against the protocol before lookups learns the same
    model (or, for the featurizer, the same category conditions) as the
    built-in one."""
    database, X, y = make_relational_classification(200, signal="mixed", random_state=0)
    params = {"entity": "customers", "key": 0, "max_lookup_depth": 0}
    if estimator == "tree":
        make = lambda: RelationalDecisionTreeClassifier(  # noqa: E731
            database, max_depth=3, max_conditions=2, **params
        )
    elif estimator == "forest":
        make = lambda: RelationalRandomForestClassifier(  # noqa: E731
            database, n_estimators=3, max_depth=3, random_state=0, **params
        )
    else:
        make = lambda: RelationalFeaturizer(database, **params)  # noqa: E731
    reference = make().fit(X, y)
    backend = _LegacyBackend()
    monkeypatch.setitem(sklink.engine._BACKENDS, "legacy", backend)
    with config_context(backend="legacy"):
        model = make().fit(X, y)
        predicted = (
            model.transform(X) if estimator == "featurizer" else model.predict_proba(X)
        )
    assert sum(s.calls for s in backend.sessions) > 0
    if estimator == "featurizer":
        assert model.get_feature_names_out().tolist() == (
            reference.get_feature_names_out().tolist()
        )
        np.testing.assert_array_equal(predicted, reference.transform(X))
        return
    assert json.dumps(export_dict(model), sort_keys=True) == json.dumps(
        export_dict(reference), sort_keys=True
    )
    np.testing.assert_array_equal(predicted, reference.predict_proba(X))


@pytest.mark.parametrize("estimator", ["tree", "forest", "boosting", "featurizer"])
def test_a_model_pickled_before_lookups_loads_without_them(estimator):
    """A model pickled before ``max_lookup_depth``, ``condition_penalty`` or
    ``max_search_samples`` existed has no such attribute: it loads as
    ``max_lookup_depth=0``, ``condition_penalty=0`` and
    ``max_search_samples=None``, which is what it learned, so that it predicts
    (or transforms), exports and clones as before."""
    database, X, y = make_relational_classification(150, signal="mixed", random_state=0)
    params = {"entity": "customers", "key": 0, "max_lookup_depth": 0}
    added = {"max_lookup_depth": 0}
    if estimator != "featurizer":
        params["condition_penalty"] = 0.0
        added["condition_penalty"] = 0.0
        params["max_search_samples"] = None
        added["max_search_samples"] = None
    if estimator == "boosting":
        # Of the three, only the penalty and the search sample came after
        # boosting.
        del params["max_lookup_depth"], added["max_lookup_depth"]
        model = RelationalGradientBoostingClassifier(
            database, n_estimators=3, max_depth=3, random_state=0, **params
        )
    elif estimator == "tree":
        model = RelationalDecisionTreeClassifier(
            database, max_depth=3, random_state=0, **params
        )
    elif estimator == "forest":
        model = RelationalRandomForestClassifier(
            database, n_estimators=3, max_depth=3, random_state=0, **params
        )
    else:
        model = RelationalFeaturizer(database, **params)
    model.fit(X, y)

    def learned(m):
        if estimator == "featurizer":
            return m.get_feature_names_out().tolist(), m.transform(X)
        return export_dict(m), m.predict_proba(X)

    expected, output = learned(model)
    trees = list(np.ravel(getattr(model, "estimators_", [])))
    for part in [model, *trees]:
        for name in added:
            del part.__dict__[name]
    loaded = pickle.loads(pickle.dumps(model))
    for name, value in added.items():
        assert loaded.get_params()[name] == value
        for tree in np.ravel(getattr(loaded, "estimators_", [])):
            assert getattr(tree, name) == value
    exported, loaded_output = learned(loaded)
    assert exported == expected
    np.testing.assert_array_equal(loaded_output, output)
    refit, _ = learned(sklearn.clone(loaded).fit(X, y))
    assert refit == expected


def test_numeric_lookup_columns_keep_memory_low():
    """A numeric column of a looked-up table holds its values once per
    distinct value, not once per aggregated row: order lines look up few
    products, so eight numeric product columns barely change what a fit
    keeps in memory."""
    database, X, y = make_relational_classification(
        6000, signal="mixed", n_child_rows=(20, 60), random_state=0
    )
    tables = export_tables(database)
    rng = np.random.default_rng(0)
    n_products = len(tables["products"]["product_id"])
    for j in range(8):
        tables["products"][f"x{j}"] = rng.normal(size=n_products).round(2)
    database = rebuild(database, tables)
    peaks = []
    for depth in (0, 1):
        tracemalloc.start()
        try:
            RelationalDecisionTreeClassifier(
                database,
                entity="customers",
                key=0,
                max_depth=1,
                max_lookup_depth=depth,
                random_state=0,
            ).fit(X, y)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert peaks[1] < 1.1 * peaks[0]


def test_a_name_per_entity_is_not_learned_from_its_samples_at_many_cutoffs():
    """A column with one value per entity, such as a name, reaches each
    category through one entity: with many cutoffs per entity it has enough
    samples per category, yet ordering its categories by their targets only
    memorizes the entities. Categories that fewer than five training entities
    reach are not ordered, so the tree does not split on the name, while a
    category shared by many entities still splits."""
    pd = pytest.importorskip("pandas")

    rng = np.random.default_rng(0)
    n_entities, n_cutoffs = 60, 12
    group = rng.integers(0, 3, n_entities)
    customers = pd.DataFrame(
        {
            "customer_id": np.arange(n_entities),
            "name": [f"customer {i}" for i in range(n_entities)],
            "segment": np.array(["a", "b", "c"])[group],
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": np.arange(n_entities * 4),
            "customer_id": np.repeat(np.arange(n_entities), 4),
            "placed_at": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 300, n_entities * 4), unit="D"),
        }
    )
    database = Database(
        {"customers": customers, "orders": orders},
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
        time_columns={"orders": "placed_at"},
        column_types={"customers": {"name": "categorical"}},
    )
    entity = np.repeat(np.arange(n_entities), n_cutoffs)
    X = pd.DataFrame(
        {
            "customer_id": entity,
            "cutoff": pd.Timestamp("2024-06-01")
            + pd.to_timedelta(np.tile(np.arange(n_cutoffs) * 7, n_entities), unit="D"),
        }
    )
    # Every entity has its own random target, the same at every cutoff, plus
    # a shift per segment.
    y = ((rng.random(n_entities) < 0.5) | (group == 0))[entity].astype(int)
    model = RelationalDecisionTreeClassifier(
        database,
        entity="customers",
        key="customer_id",
        time="cutoff",
        max_lookup_depth=0,
        random_state=0,
    ).fit(X, y)
    used = {model.expressions_[i].name for i in model.tree_.expression if i >= 0}
    assert not any("name" in name for name in used)
    assert any("segment" in name for name in used)


def test_keys_missing_from_the_entity_table_count_as_entities_of_their_own():
    """With ``handle_unknown_entity="empty"``, every key that is not in the
    entity table is an entity of its own when categories count their
    entities: a categorical column of known and unknown samples still
    splits."""
    pd = pytest.importorskip("pandas")

    rng = np.random.default_rng(0)
    customers = pd.DataFrame({"customer_id": np.arange(40)})
    orders = pd.DataFrame(
        {
            "order_id": np.arange(120),
            "customer_id": np.repeat(np.arange(40), 3),
            "amount": rng.random(120),
        }
    )
    database = Database(
        {"customers": customers, "orders": orders},
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    color = np.array(["x", "y", "z"])[rng.integers(0, 3, 120)]
    X = pd.DataFrame(
        {
            "customer_id": np.concatenate(
                [rng.integers(0, 40, 60), 1000 + np.arange(60)]
            ),
            "color": pd.Categorical(color),
        }
    )
    y = (color == "x").astype(int)
    model = RelationalDecisionTreeClassifier(
        database,
        entity="customers",
        key="customer_id",
        handle_unknown_entity="empty",
        random_state=0,
    ).fit(X, y)
    assert model.score(X, y) == 1.0


@pytest.mark.parametrize("keys", [(70, 71), (1000, 1001)], ids=["known", "unknown"])
def test_categories_count_entities_of_weighted_samples_as_of_repeated_rows(keys):
    """A sample of weight 20 is one entity, as its row repeated 20 times is,
    whether its key is in the entity table or not: the two categories of one
    such sample each are not ordered either way."""
    pd = pytest.importorskip("pandas")

    rng = np.random.default_rng(0)
    database = Database(
        {"customers": pd.DataFrame({"customer_id": np.arange(100)})},
        primary_keys={"customers": "customer_id"},
    )
    n = 60
    key = np.arange(n)
    key[0], key[1] = keys
    color = np.array(["a", "b"], dtype=object)[rng.integers(0, 2, n)]
    color[0], color[1] = "q", "r"
    y = (rng.random(n) < 0.5).astype(int)
    y[0], y[1] = 1, 0
    X = pd.DataFrame({"customer_id": key, "color": pd.Categorical(color)})
    weight = np.ones(n)
    weight[:2] = 20
    repeat = np.concatenate([np.repeat([0, 1], 20), np.arange(2, n)])

    def fit(X, y, sample_weight=None):
        return RelationalDecisionTreeClassifier(
            database,
            entity="customers",
            key="customer_id",
            handle_unknown_entity="empty",
            max_depth=1,
            random_state=0,
        ).fit(X, y, sample_weight=sample_weight)

    weighted = fit(X, y, weight).predict_proba(X.iloc[:2])
    repeated = fit(X.iloc[repeat], y[repeat]).predict_proba(X.iloc[:2])
    np.testing.assert_allclose(weighted, repeated)
    np.testing.assert_allclose(weighted[0], weighted[1])


def test_leaf_weights_are_questions_that_predict_as_they_were_fitted():
    """ENS: with ``leaf_weights``, boosting trees ask about the sum or mean of
    the leaf weights of a small tree over related rows. Predicting from the
    database routes the training rows to the leaves they were grown in, also
    with missing values and with categories beyond ``max_categories`` (which
    match neither side of a split on their column), integer weights grow
    the trees of repeated rows, the expression survives ``to_dict``,
    pickling and ``detach``, and inspection describes it. Without the
    parameter, no such question is asked."""
    pd = pytest.importorskip("pandas")

    from sklink import rebind
    from sklink.expressions import LeafSum, expression_from_dict
    from sklink.inspection import describe_expressions

    rng = np.random.default_rng(0)
    n = 300
    customer = np.repeat(np.arange(n), rng.integers(0, 15, n))
    labels = np.array([f"c{i:02d}" for i in range(60)], dtype=object)
    category = labels[np.minimum(rng.geometric(0.08, len(customer)) - 1, 59)]
    category[rng.random(len(customer)) < 0.1] = None
    amount = rng.normal(size=len(customer))
    amount[rng.random(len(customer)) < 0.2] = np.nan
    orders = pd.DataFrame(
        {
            "order_id": np.arange(len(customer)),
            "customer_id": customer,
            "category": category,
            "amount": amount,
        }
    )
    database = Database(
        {"customers": pd.DataFrame({"customer_id": np.arange(n)}), "orders": orders},
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
        column_types={"orders": {"category": "categorical"}},
    )
    score = np.zeros(n)
    np.add.at(
        score,
        customer,
        np.isin(category, labels[:3])
        - 0.5 * (category == None)  # noqa: E711
        + 0.3 * np.nan_to_num(amount),
    )
    X = pd.DataFrame({"customer_id": np.arange(n)})
    y = (score + rng.normal(size=n) > np.median(score)).astype(int)
    params = {
        "entity": "customers",
        "key": "customer_id",
        "random_state": 0,
        "condition_penalty": 0.0,
        "max_categories": 8,
    }
    boosting = RelationalGradientBoostingClassifier(
        database, n_estimators=15, leaf_weights=2, **params
    ).fit(X, y)
    leaf_sums = [e for e in boosting.expressions_ if isinstance(e, LeafSum)]
    assert leaf_sums
    # The side opposite to a category is the other categories with a code.
    assert any(c.op == "in" for e in leaf_sums for t, _ in e.terms for c in t.where)
    leaves = boosting.apply(X)[:, :, 0]
    for i, tree in enumerate(boosting.estimators_[:, 0]):
        structure = tree.tree_
        at_leaves = np.flatnonzero(structure.children_left == -1)
        counts = np.bincount(leaves[:, i], minlength=structure.node_count)
        np.testing.assert_array_equal(
            counts[at_leaves], structure.n_node_samples[at_leaves]
        )
    weight = np.ones(n)
    weight[:100] = 2
    repeated = np.concatenate([np.arange(100), np.arange(n)])
    small = {**params, "n_estimators": 5, "leaf_weights": 2}
    np.testing.assert_allclose(
        RelationalGradientBoostingClassifier(database, **small)
        .fit(X, y, sample_weight=weight)
        .predict_proba(X),
        RelationalGradientBoostingClassifier(database, **small)
        .fit(X.iloc[repeated], y[repeated])
        .predict_proba(X),
        rtol=0,
        atol=1e-12,
    )
    for expression in leaf_sums:
        assert expression_from_dict(expression.to_dict()) == expression
        assert expression.name.startswith(("sum_weights(", "mean_weights("))
    kinds = {d["name"]: d["kind"] for d in describe_expressions(boosting)}
    assert {kinds[e.name] for e in leaf_sums} == {"leaf_sum"}
    restored = rebind(pickle.loads(pickle.dumps(detach(boosting))), database)
    np.testing.assert_array_equal(restored.predict_proba(X), boosting.predict_proba(X))
    plain = RelationalGradientBoostingClassifier(
        database, n_estimators=5, **params
    ).fit(X, y)
    assert not any(isinstance(e, LeafSum) for e in plain.expressions_)
