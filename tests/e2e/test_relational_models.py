"""Predictive quality of the relational tree and forest on known rules.

A-TREE-1 (the tree recovers a conditional rule a fixed catalog cannot, and a
rule on a parent of the aggregated rows through a lookup),
A-TREE-2 (flat mode reproduces scikit-learn's CART), A-TREE-8 (missing
related rows) and A-ENS-1 (the forest improves on the tree and on featurizer
pipelines when the signal is conditional). Margins are fixed and every
component is seeded.
"""

import re

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklink import Database
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.feature_extraction import RelationalFeaturizer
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

    # The default catalog followed by a tree of the same depth cannot express it.
    baseline = make_pipeline(
        RelationalFeaturizer(database, **ENTITY),
        DecisionTreeClassifier(max_depth=1, random_state=0),
    ).fit(X_train, y_train)
    assert baseline.score(X_test, y_test) < 0.8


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
    pipeline = make_pipeline(
        RelationalFeaturizer(database, **ENTITY),
        RandomForestClassifier(200, random_state=0),
    ).fit(X_train, y_train)
    score = forest.score(X_test, y_test)
    assert score > tree.score(X_test, y_test)
    assert score > pipeline.score(X_test, y_test) + 0.1
