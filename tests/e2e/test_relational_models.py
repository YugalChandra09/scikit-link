"""Predictive quality of the relational tree and forest on known rules.

A-TREE-1 (the tree recovers a conditional rule a fixed catalog cannot, and a
rule on a parent of the aggregated rows through a lookup),
A-TREE-2 (flat mode reproduces scikit-learn's CART), A-TREE-8 (missing
related rows) and A-ENS-1 (the forest improves on the tree and on featurizer
pipelines when the signal is conditional), and the same for gradient
boosting: flat mode reproduces scikit-learn's gradient boosting, and the
relational model beats a featurizer pipeline. Margins are fixed and every
component is seeded.
"""

import re

import numpy as np
import pytest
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
from sklink.datasets import make_relational_classification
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


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_flat_boosting_matches_scikit_learn(task):
    """In flat mode the boosting models are scikit-learn's gradient boosting:
    the same trees on the negative gradient and the same leaf steps (mean,
    Newton, Newton scaled by (K - 1) / K), so the same predictions after
    every iteration."""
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
        ours = RelationalGradientBoostingClassifier(n_estimators=30, max_bins=1000)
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
    ``n_estimators`` and learns the conditional rule that the default catalog
    in front of scikit-learn's gradient boosting cannot express."""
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
        RelationalFeaturizer(database, **ENTITY),
        HistGradientBoostingClassifier(random_state=0),
    ).fit(X_train, y_train)
    assert boosting.score(X_test, y_test) > pipeline.score(X_test, y_test) + 0.2
