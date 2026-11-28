"""Predictive quality of the relational tree and forest on known rules.

A-TREE-1 (the tree recovers a conditional rule a fixed catalog cannot, a
rule on a parent of the aggregated rows through a lookup, an aggregate of a
looked-up column and a set of categories of a high-cardinality column),
A-TREE-2 (flat mode reproduces scikit-learn's CART), A-TREE-8 (missing
related rows) and A-ENS-1 (the forest improves on the tree and on featurizer
pipelines when the signal is conditional), and the same for gradient
boosting: flat mode with ``criterion="squared_error"`` reproduces
scikit-learn's gradient boosting, the default Newton trees split and set their
leaves as XGBoost does, and the relational model beats a featurizer pipeline.
Margins are fixed and every component is seeded.
"""

import re

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.datasets import (
    load_diabetes,
    load_iris,
    make_classification,
    make_regression,
)
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklink import Database
from sklink.datasets import make_relational_classification, make_relational_regression
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalGradientBoostingRegressor,
    RelationalRandomForestClassifier,
)
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import explain
from sklink.plotting import ExplanationDisplay
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

# By position, so that the tests also run without pandas (ndarray X).
ENTITY = {"entity": "customers", "key": 0}


def split(n_entities, signal, *, flip_y=0.0, seed=0):
    database, X, y = make_relational_classification(
        n_entities, signal=signal, flip_y=flip_y, random_state=seed
    )
    return (database, *train_test_split(X, y, test_size=0.3, random_state=seed))


def test_tree_recovers_conditional_rule():
    """A-TREE-1, A-DS-1: one node finds count(orders[type & amount]) and
    generalizes; the default catalog with a tree of the same depth does not."""
    database, X_train, X_test, y_train, y_test = split(800, "conditional")
    tree = RelationalDecisionTreeClassifier(
        database, max_depth=1, max_conditions=2, **ENTITY
    ).fit(X_train, y_train)
    (question,) = (e.name for e in tree.expressions_)
    match = re.fullmatch(
        r"(exists|count)\(orders\[amount > ([0-9.]+) & type == 'express'\]\)", question
    )
    assert match is not None, question
    assert float(match.group(2)) == pytest.approx(100.0, abs=1.0)
    assert tree.score(X_test, y_test) > 0.99

    # A fixed catalog has no threshold inside the condition. Its conditional
    # aggregates (sum(orders.amount[type == 'express'])) bring a tree of the
    # same depth close (0.946 on three seeds), not to the rule; without them it
    # cannot express it at all.
    def baseline(**params):
        return make_pipeline(
            RelationalFeaturizer(database, **ENTITY, **params),
            DecisionTreeClassifier(max_depth=1, random_state=0),
        ).fit(X_train, y_train)

    assert baseline().score(X_test, y_test) < 0.97
    assert baseline(conditional=False).score(X_test, y_test) < 0.8


def test_tree_and_forest_recover_multihop_rule_through_a_lookup():
    """The multihop label is the share of a customer's order lines whose
    product is a toy: three tables away. With the default two hops the tree
    asks it in one node, conditioning the order lines on their product (a
    lookup, not a hop); without lookups no depth-two question expresses it."""
    database, X_train, X_test, y_train, y_test = split(800, "multihop")
    tree = RelationalDecisionTreeClassifier(database, max_depth=1, **ENTITY).fit(
        X_train, y_train
    )
    (question,) = (e.name for e in tree.expressions_)
    assert question == "proportion(orders.order_items[products.category == 'toys'])"
    assert tree.score(X_test, y_test) > 0.98
    forest = RelationalRandomForestClassifier(
        database, n_estimators=10, random_state=0, **ENTITY
    ).fit(X_train, y_train)
    assert forest.score(X_test, y_test) > 0.95

    without = RelationalDecisionTreeClassifier(
        database, max_depth=1, max_lookup_depth=0, **ENTITY
    ).fit(X_train, y_train)
    assert without.score(X_test, y_test) < 0.7


@pytest.mark.parametrize(
    "params",
    [{"max_depth": 3}, {"min_samples_leaf": 7}, {"max_leaf_nodes": 9}],
    ids=["depth", "leaf", "best-first"],
)
@pytest.mark.parametrize("dataset", ["diabetes", "regression"])
def test_flat_regressor_matches_scikit_learn(dataset, params):
    """A-TREE-2: same splits and predictions as DecisionTreeRegressor.

    Fully grown trees are left out: their two-sample nodes have many splits
    with equal gain, where the choice of feature is arbitrary in both. Missing
    values seen only at predict time go to the side with more samples, ties
    to the right, as in scikit-learn (TREE-14).
    """
    if dataset == "diabetes":
        X, y = load_diabetes(return_X_y=True)
    else:
        X, y = make_regression(300, 5, noise=5.0, random_state=0)
    # scikit-learn stores X as float32; give both the same values.
    X = X.astype(np.float32).astype(np.float64)
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)
    ours = RelationalDecisionTreeRegressor(max_bins=1000, **params).fit(
        X_train, y_train
    )
    reference = DecisionTreeRegressor(random_state=0, **params).fit(X_train, y_train)
    assert ours.tree_.node_count == reference.tree_.node_count
    np.testing.assert_allclose(ours.predict(X_test), reference.predict(X_test))
    X_missing = X_test.copy()
    X_missing[np.random.default_rng(0).random(X_missing.shape) < 0.3] = np.nan
    np.testing.assert_allclose(ours.predict(X_missing), reference.predict(X_missing))


def test_missing_related_rows_are_one_question():
    """A-TREE-8: "has no orders" is learned in one node and applied to new keys."""
    rng = np.random.default_rng(0)
    n = 200
    has_orders = rng.random(n) < 0.5
    owners = np.repeat(np.flatnonzero(has_orders), 3)
    database = Database(
        {
            "customers": {"customer_id": np.arange(n)},
            "orders": {
                "order_id": np.arange(owners.size),
                "customer_id": owners,
                "amount": rng.gamma(2.0, 30.0, owners.size),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    X = np.arange(n)[:, None]
    y = (~has_orders).astype(int)
    train = np.arange(n) < 150
    tree = RelationalDecisionTreeClassifier(
        database, entity="customers", key=0, max_depth=1
    ).fit(X[train], y[train])
    assert tree.get_n_leaves() == 2
    # Customers never seen in fit, with and without orders.
    assert set(y[~train]) == {0, 1}
    assert tree.score(X[~train], y[~train]) == 1.0


def test_forest_beats_tree_and_featurizer_pipeline_on_conditional_signal():
    """A-ENS-1: with label noise the forest beats a single tree and the default
    catalog in front of scikit-learn's random forest."""
    database, X_train, X_test, y_train, y_test = split(
        600, "conditional", flip_y=0.1, seed=1
    )
    forest = RelationalRandomForestClassifier(
        database, n_estimators=10, max_conditions=2, random_state=0, **ENTITY
    ).fit(X_train, y_train)
    tree = RelationalDecisionTreeClassifier(
        database, max_conditions=2, random_state=0, **ENTITY
    ).fit(X_train, y_train)

    def pipeline(**params):
        return make_pipeline(
            RelationalFeaturizer(database, **ENTITY, **params),
            RandomForestClassifier(200, random_state=0),
        ).fit(X_train, y_train)

    score = forest.score(X_test, y_test)
    assert score > tree.score(X_test, y_test)
    # The default catalog has conditional aggregates, but no threshold inside
    # the condition (forest ahead by 0.05 to 0.07 on three seeds); without
    # them it is far behind.
    assert score > pipeline().score(X_test, y_test) + 0.04
    assert score > pipeline(conditional=False).score(X_test, y_test) + 0.1


def risky_merchants(n_customers, seed):
    """Customers labelled by their share of orders at 30 risky merchants of 300.

    Merchant popularity is long-tailed, so most risky merchants are outside
    any short list of frequent categories.
    """
    rng = np.random.default_rng(seed)
    n_merchants = 300
    weights = 1.0 / (np.arange(n_merchants) + 5.0)
    weights = rng.permutation(weights / weights.sum())
    risky = rng.choice(n_merchants, 30, replace=False)
    n_orders = rng.integers(1, 15, n_customers)
    customer = np.repeat(np.arange(n_customers), n_orders)
    merchant = rng.choice(n_merchants, customer.size, p=weights)
    share = np.bincount(customer, weights=np.isin(merchant, risky)) / n_orders
    y = (share > np.quantile(share, 0.7)).astype(int)
    database = Database(
        {
            "customers": {"customer_id": np.arange(n_customers)},
            "orders": {
                "order_id": np.arange(customer.size),
                "customer_id": customer,
                "merchant": np.array([f"m{j:03d}" for j in merchant], dtype=object),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    return database, np.arange(n_customers)[:, None], y


def test_tree_ranks_the_categories_of_a_high_cardinality_column():
    """A categorical column with more categories than ``max_categories`` gets
    conditions on sets of categories ranked by the target: the tree finds the
    risky merchants as one set, which conditions on one merchant at a time
    (``max_categories`` above the number of merchants) cannot."""
    database, X, y = risky_merchants(800, seed=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )

    def tree(**params):
        return RelationalDecisionTreeClassifier(
            database, max_depth=3, random_state=0, **ENTITY, **params
        ).fit(X_train, y_train)

    ranked = tree()
    assert ranked.expressions_[0].name.startswith("proportion(orders[merchant in (")
    # 0.887 against 0.812 here; 0.04 to 0.15 apart on five seeds.
    one_by_one = tree(max_categories=1000)
    assert ranked.score(X_test, y_test) > 0.85
    assert ranked.score(X_test, y_test) > one_by_one.score(X_test, y_test) + 0.03


FEW_SAMPLE_MODELS = pytest.mark.parametrize(
    "model",
    [
        RelationalDecisionTreeClassifier(max_depth=5),
        RelationalRandomForestClassifier(n_estimators=10),
        RelationalGradientBoostingClassifier(n_estimators=20, max_depth=3),
    ],
    ids=["tree", "forest", "boosting"],
)


@FEW_SAMPLE_MODELS
def test_categories_of_few_samples_are_neither_ranked_nor_ordered(model):
    """Most orders of a customer are at a merchant of its own, and the target
    depends on the age of the customer. Ordered by the mean target, merchants
    of one sample each would sort the training samples by their own target,
    both as ranked categories in conditions and in the splits on
    ``mode(orders.merchant)``: the models would split on them and score near
    chance on new customers (0.45 to 0.67 on three seeds; 0.47 to 0.57 with
    ranking alone, without ``mode``). Categories that fewer than 5 training
    entities reach are not ranked, and a split orders only the categories of
    at least 10 rows of the node, so the models find the age (0.71 to 0.82
    on three seeds)."""
    rng = np.random.default_rng(0)
    n = 800
    age = rng.integers(18, 80, n).astype(float)
    y = ((age > 50) ^ (rng.random(n) < 0.2)).astype(int)
    n_orders = rng.integers(1, 6, n)
    customer = np.repeat(np.arange(n), n_orders)
    merchant = np.where(
        rng.random(customer.size) < 0.8, customer, rng.integers(0, n, customer.size)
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
    X_train, X_test, y_train, y_test = train_test_split(
        np.arange(n)[:, None], y, test_size=0.5, random_state=0
    )
    model.set_params(database=database, random_state=0, **ENTITY)
    model.fit(X_train, y_train)
    assert model.score(X_test, y_test) > 0.7


@pytest.mark.parametrize(
    "model",
    [
        RelationalDecisionTreeClassifier(max_depth=5),
        RelationalRandomForestClassifier(n_estimators=10, max_depth=5),
        RelationalGradientBoostingClassifier(n_estimators=20, max_depth=3),
    ],
    ids=["tree", "forest", "boosting"],
)
def test_entities_at_several_cutoffs_count_once_for_ranking(model):
    """Each customer is a sample at three cutoffs, its orders are all at a
    merchant it shares with one other customer, and its target is its age
    (above 50) flipped for a quarter of the customers at every cutoff. A
    merchant is reached by six training samples but by two entities only:
    counted by samples, it would be ranked by the targets of its own two
    customers, which the models would memorize. Counted by entities, no
    merchant is ranked, and the models score on new customers about as
    well as their age allows (0.75 at best): 0.70 to 0.75 on four seeds,
    against 0.38 to 0.68 counted by samples."""
    rng = np.random.default_rng(0)
    n = 500
    start = np.datetime64("2024-01-01", "s")
    age = rng.integers(18, 80, n).astype(float)
    flipped = rng.random(n) < 0.25
    n_orders = rng.integers(3, 12, n)
    customer = np.repeat(np.arange(n), n_orders)
    days = rng.uniform(0, 360, customer.size)
    database = Database(
        {
            "customers": {"customer_id": np.arange(n), "age": age},
            "orders": {
                "order_id": np.arange(customer.size),
                "customer_id": customer,
                "merchant": np.array(
                    [f"m{j:04d}" for j in customer // 2], dtype=object
                ),
                "created_at": start + (days * 86400).astype("timedelta64[s]"),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
        time_columns={"orders": "created_at"},
    )
    cutoffs = start + np.array([120, 240, 360]) * np.timedelta64(86400, "s")
    X = np.empty((3 * n, 2), dtype=object)
    X[:, 0] = np.tile(np.arange(n), 3)
    X[:, 1] = np.repeat(cutoffs, n)
    y = np.tile((age > 50) ^ flipped, 3).astype(int)
    test = np.isin(X[:, 0], rng.choice(n, n * 2 // 5, replace=False))
    model.set_params(
        database=database, entity="customers", key=0, time=1, random_state=0
    )
    model.fit(X[~test], y[~test])
    assert not any("merchant in (" in e.name for e in model.expressions_)
    assert model.score(X[test], y[test]) > 0.7


def test_boosting_ranks_the_categories_of_a_high_cardinality_column():
    """Each boosting tree ranks the categories of a high-cardinality column by
    the residuals (negative gradients) of its iteration, and finds the risky
    merchants as one set."""
    database, X, y = risky_merchants(600, seed=1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )

    def boosting(**params):
        return RelationalGradientBoostingClassifier(
            database, n_estimators=30, max_depth=3, random_state=0, **ENTITY, **params
        ).fit(X_train, y_train)

    ranked = boosting()
    assert any("merchant in (" in e.name for e in ranked.expressions_)
    # 0.922 against 0.850 here; 0.02 to 0.07 apart on data seeds 0 to 4.
    one_by_one = boosting(max_categories=1000)
    assert ranked.score(X_test, y_test) > 0.9
    assert ranked.score(X_test, y_test) > one_by_one.score(X_test, y_test) + 0.05


def test_tree_aggregates_the_columns_of_looked_up_rows():
    """With ``max_lookup_depth=1`` (the default), the columns of the products
    that order items look up are candidate aggregates of a depth-2 tree, such
    as their mean price; with ``0`` they are out of reach."""
    database, X, _ = make_relational_regression(
        600, signal="child_numeric", output="numpy", random_state=0
    )
    orders = database.table("orders", output="numpy")
    items = database.table("order_items", output="numpy")
    products = database.table("products", output="numpy")
    price = products["price"][
        np.searchsorted(products["product_id"], items["product_id"])
    ]
    order = np.searchsorted(orders["order_id"], items["order_id"])
    customer = orders["customer_id"][order]
    count = np.bincount(customer, minlength=600)
    total = np.bincount(customer, weights=price, minlength=600)
    y = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )

    def tree(**params):
        return RelationalDecisionTreeRegressor(
            database, max_depth=4, random_state=0, **ENTITY, **params
        ).fit(X_train, y_train)

    with_lookups = tree()
    assert (
        with_lookups.expressions_[0].name == "mean(orders.order_items.products.price)"
    )
    # 0.957 against 0.068 here; above 0.95 and below 0.45 on three seeds.
    assert with_lookups.score(X_test, y_test) > 0.9
    assert tree(max_lookup_depth=0).score(X_test, y_test) < 0.6


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_flat_boosting_matches_scikit_learn(task):
    """In flat mode, with ``criterion="squared_error"``, the boosting models
    are scikit-learn's gradient boosting: the same trees on the negative
    gradient and the same leaf steps (mean, Newton, Newton scaled by
    (K - 1) / K), so the same predictions after every iteration. For the
    squared error, the default Newton trees are the same trees."""
    if task == "regression":
        X, y = load_diabetes(return_X_y=True)
        ours = RelationalGradientBoostingRegressor(n_estimators=30, max_bins=1000)
        reference = GradientBoostingRegressor(n_estimators=30, random_state=0)
    else:
        X, y = (
            make_classification(300, 5, random_state=0)
            if task == "binary"
            else load_iris(return_X_y=True)
        )
        ours = RelationalGradientBoostingClassifier(
            n_estimators=30, max_bins=1000, criterion="squared_error"
        )
        reference = GradientBoostingClassifier(n_estimators=30, random_state=0)
    X = X.astype(np.float32).astype(np.float64)
    ours.fit(X, y)
    reference.fit(X, y)
    method = "predict" if task == "regression" else "predict_proba"
    for a, b in zip(
        getattr(ours, f"staged_{method}")(X),
        getattr(reference, f"staged_{method}")(X),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(a, getattr(ours, method)(X))
    if task == "regression":
        # The same trees and leaves, to the last bit.
        flat = clone(ours).set_params(criterion="squared_error").fit(X, y)
        np.testing.assert_array_equal(flat.predict(X), a)
    assert ours.apply(X).shape == reference.apply(X).shape
    # explain splits each raw prediction exactly into a baseline and one
    # signed effect per expression along the paths (Saabas).
    raw = (
        ours.predict(X[:20]) if task == "regression" else ours.decision_function(X[:20])
    )
    for i, explanation in enumerate(explain(ours, X[:20], max_samples=None)):
        effects = sum(np.array(c["effect"]) for c in explanation["contributions"])
        total = np.array(explanation["baseline"]) + effects
        np.testing.assert_allclose(total, np.atleast_1d(raw[i]), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            explanation["raw"], np.atleast_1d(raw[i]), rtol=1e-12
        )
    # The baseline is the raw prediction before any question: the mean over
    # the training rows, as split nodes count the mean step of their leaves
    # rather than the mean negative gradient that they store.
    scores = ours.predict(X) if task == "regression" else ours.decision_function(X)
    np.testing.assert_allclose(
        explanation["baseline"], np.atleast_1d(scores.mean(axis=0)), atol=1e-9
    )
    # The figure shows the effect on the predicted class's score, in log-odds
    # only for two classes.
    figure = ExplanationDisplay.from_estimator(ours, X, sample=0).to_text()
    assert ("log-odds" in figure) == (task == "binary")
    first = explain(ours, X[:1])[0]
    k = int(np.argmax(first["value"])) if task == "multiclass" else 0
    assert f"{first['contributions'][0]['effect'][k]:+.3g}" in figure.splitlines()[1]
    # Only the leaves hold the loss's step; a split node keeps the mean
    # negative gradient of the rows through it, as in scikit-learn.
    targets = (
        y[:, None]
        if task == "regression"
        else (y[:, None] == np.unique(y)).astype(float)
    )
    targets = targets[:, -ours.estimators_.shape[1] :]
    for k, tree in enumerate(ours.estimators_[0]):
        residual = targets[:, k] - targets[:, k].mean()
        path = tree.decision_path(X).toarray().astype(bool)
        split = np.flatnonzero(tree.tree_.children_left != -1)
        assert split.size > 1
        means = [residual[path[:, node]].mean() for node in split]
        np.testing.assert_allclose(tree.tree_.value[split, 0, 0], means, atol=1e-9)
    if task != "regression":
        # Like scikit-learn, classes that only have rows of weight zero do
        # not count: one class of positive weight is an error.
        weight = (y == y[0]).astype(float)
        for model in (ours, reference):
            with pytest.raises(ValueError, match="1 class"):
                model.fit(X, y, sample_weight=weight)


@pytest.mark.parametrize("l2", [0.0, 20.0])
def test_flat_newton_boosting_maximizes_the_second_order_gain(l2):
    """With the default Newton trees, the second stump of the log loss splits
    where the second-order gain ``G_L**2 / (H_L + l2) + G_R**2 / (H_R + l2)``
    of the predictions after the first one is largest over all thresholds,
    and each leaf takes ``G / (H + l2)``, scaled by ``(K - 1) / K`` for
    ``K > 2`` classes: the split and leaf rules of XGBoost and LightGBM, with
    ``l2`` in sample weight times Hessian (weights scaled by 10 need
    ``10 * l2``)."""
    X, y = make_classification(
        200, 3, n_informative=2, n_redundant=0, weights=[0.7], random_state=0
    )
    X = X.astype(np.float32).astype(np.float64)
    params = {"n_estimators": 2, "learning_rate": 1.0, "max_depth": 1, "max_bins": 1000}
    model = RelationalGradientBoostingClassifier(l2_regularization=l2, **params)
    model.fit(X, y)
    stump = model.estimators_[1, 0].tree_
    p = expit(next(model.staged_decision_function(X)))
    # The Hessians differ between samples, so the squared error of the
    # gradient would weigh the samples differently.
    g, h = y - p, p * (1 - p)
    assert h.std() > 0.01

    def best_split(penalty):
        best = -np.inf
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, j] <= t
                gain = sum(
                    g[side].sum() ** 2 / (h[side].sum() + penalty)
                    for side in (left, ~left)
                )
                if gain > best:
                    best, leaf = gain, left
        return leaf

    leaf = best_split(l2)
    if l2 > 0:
        # Here the penalty moves the best split (by 1.7% of its gain).
        assert not np.array_equal(leaf, best_split(0.0))
    goes_left = model.estimators_[1, 0].apply(X) == 1
    np.testing.assert_array_equal(goes_left, leaf)
    steps = [g[side].sum() / (h[side].sum() + l2) for side in (leaf, ~leaf)]
    np.testing.assert_allclose(stump.value[[1, 2], 0, 0], steps, rtol=1e-9)
    heavy = RelationalGradientBoostingClassifier(l2_regularization=10 * l2, **params)
    heavy.fit(X, y, sample_weight=np.full(len(y), 10.0))
    np.testing.assert_allclose(
        heavy.decision_function(X), model.decision_function(X), rtol=1e-9
    )
    # Three classes: the first trees start from the class priors.
    X3, y3 = make_classification(
        200, 4, n_informative=3, n_redundant=0, n_classes=3, random_state=0
    )
    multi = RelationalGradientBoostingClassifier(l2_regularization=l2, **params)
    multi.fit(X3, y3)
    for k, prior in enumerate(np.bincount(y3) / len(y3)):
        tree = multi.estimators_[0, k]
        goes_left = tree.apply(X3) == 1
        g3, h3 = (y3 == k) - prior, prior * (1 - prior)
        steps = [
            2 / 3 * g3[side].sum() / (h3 * side.sum() + l2)
            for side in (goes_left, ~goes_left)
        ]
        np.testing.assert_allclose(tree.tree_.value[[1, 2], 0, 0], steps, rtol=1e-9)
    # The nodes weigh the samples, not their Hessians: the baseline of
    # explain is the mean raw prediction over the training rows. With l2 > 0
    # a node splits only when its penalized gain is positive.
    deep = RelationalGradientBoostingClassifier(
        n_estimators=5, max_depth=3, l2_regularization=l2, max_bins=1000
    ).fit(X, y)
    np.testing.assert_allclose(
        explain(deep, X[:1])[0]["baseline"],
        [deep.decision_function(X).mean()],
        atol=1e-9,
    )
    if l2 > 0:
        for tree in deep.estimators_.ravel():
            split = tree.tree_.children_left != -1
            assert np.all(tree.tree_.improvement[split] > 0)
    with pytest.raises(ValueError, match="Newton trees"):
        RelationalGradientBoostingRegressor(
            loss="absolute_error", l2_regularization=1.0, n_estimators=1
        ).fit(X, y)


def test_newton_boosting_floors_the_hessians_of_confident_predictions():
    """Once the log loss predicts the training labels with Hessians below
    ``1e-6``, each Newton leaf counts every Hessian as ``1e-6``: its step
    ``G / sum(max(h, 1e-6))`` shrinks with the gradients instead of staying
    a full step of about 1 in log-odds, and the predictions stay finite."""
    X = np.arange(40.0)[:, None]
    y = (X[:, 0] >= 20).astype(int)
    model = RelationalGradientBoostingClassifier(
        n_estimators=20, learning_rate=1.0, max_depth=1
    ).fit(X, y)
    raw = list(model.staged_decision_function(X))
    for i in (15, 19):
        p = expit(raw[i - 1])
        g, h = y - p, p * (1 - p)
        assert h.max() < 1e-6
        tree = model.estimators_[i, 0]
        leaves = tree.apply(X)
        steps = [
            g[leaves == node].sum() / np.maximum(h[leaves == node], 1e-6).sum()
            for node in (1, 2)
        ]
        np.testing.assert_allclose(tree.tree_.value[[1, 2], 0, 0], steps, rtol=1e-9)
        assert np.all(np.abs(steps) < 0.5)
    assert np.all(np.isfinite(model.decision_function(X)))


def test_newton_trees_order_the_categories_of_enough_rows():
    """A Newton tree weighs its samples by their Hessians, but a split still
    orders the categories of at least 10 rows of the node, as the trees of
    ``criterion="squared_error"`` do: counted in rows, a category of 15 rows
    is not rare, although its Hessians add up to about 3."""
    rng = np.random.default_rng(0)
    shop = np.repeat(np.array([f"s{i}" for i in range(12)], dtype=object), 15)
    risky = ["s0", "s4", "s7", "s9"]
    y = np.isin(shop, risky).astype(int)
    X = np.column_stack((shop, rng.random(shop.size))).astype(object)
    for criterion in ("newton", "squared_error"):
        model = RelationalGradientBoostingClassifier(
            n_estimators=1, max_depth=1, criterion=criterion
        ).fit(X, y)
        tree = model.estimators_[0, 0]
        assert tree.expressions_[tree.tree_.expression[0]].name == "x0"
        left = tree.categories_["x0"][tree.tree_.categories_left[0]]
        assert set(left) == set(shop) - set(risky)


@pytest.mark.parametrize("loss", ["absolute_error", "huber", "quantile"])
def test_flat_boosting_robust_losses_match_scikit_learn_closely(loss):
    """The median, Huber and quantile losses fit the same model as
    scikit-learn's up to the convention for a median between two values, so
    the training loss and, for ``"quantile"``, the share of targets below the
    prediction stay within fixed margins of scikit-learn's."""
    X, y = load_diabetes(return_X_y=True)
    X = X.astype(np.float32).astype(np.float64)
    params = {"loss": loss, "n_estimators": 30, "alpha": 0.8}
    ours = RelationalGradientBoostingRegressor(max_bins=1000, **params).fit(X, y)
    reference = GradientBoostingRegressor(random_state=0, **params).fit(X, y)
    assert ours.train_score_.shape == (30,)
    assert ours.train_score_[-1] < 0.7 * ours.train_score_[0]
    assert ours.train_score_[-1] == pytest.approx(reference.train_score_[-1], rel=0.05)
    assert np.corrcoef(ours.predict(X), reference.predict(X))[0, 1] > 0.98
    if loss == "quantile":
        assert np.mean(y <= ours.predict(X)) == pytest.approx(0.8, abs=0.03)


def test_boosting_stops_early_and_beats_featurizer_pipeline_on_conditional_signal():
    """With label noise, boosting stops on its validation split long before
    ``n_estimators`` and learns the conditional rule that a catalog without
    conditional aggregates, in front of scikit-learn's gradient boosting,
    cannot express."""
    database, X_train, X_test, y_train, y_test = split(
        400, "conditional", flip_y=0.1, seed=1
    )
    boosting = RelationalGradientBoostingClassifier(
        database,
        n_estimators=200,
        max_conditions=2,
        n_iter_no_change=5,
        random_state=0,
        **ENTITY,
    ).fit(X_train, y_train)
    assert boosting.n_estimators_ < 100
    assert boosting.validation_score_.shape == (boosting.n_estimators_,)
    pipeline = make_pipeline(
        RelationalFeaturizer(database, conditional=False, **ENTITY),
        HistGradientBoostingClassifier(random_state=0),
    ).fit(X_train, y_train)
    assert boosting.score(X_test, y_test) > pipeline.score(X_test, y_test) + 0.2
