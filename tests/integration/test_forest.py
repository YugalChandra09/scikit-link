"""The relational forest: how it combines its trees, bootstrap, OOB, workers.

ENS-12: the forest averages the probabilities or predictions of its trees,
which are usable on their own (section 4 of the ensemble contract), with the
classes of the forest, even for a class some trees never drew (A-ENS-5).
``max_samples`` draws that many rows with replacement, as in scikit-learn, even
when it exceeds the number of rows of ``X``. With ``sample_weight``, rows are
drawn in proportion to their weight and trees weigh them by their draw counts,
as in scikit-learn 1.9 (ENS-03, ENS-15). ENS-13 and A-ENS-4: out-of-bag
estimates are the trees that did not draw a row, and they agree with
cross-validation. A-ENS-3 and ENS-10: worker processes grow trees from the
training data alone, so neither ``n_jobs`` nor sklink's resource configuration
changes the forest, and no table is copied (A-ENS-6); the trees that come back
from the workers share the forest's category labels. A-ENS-8: in flat mode the
forest scores like scikit-learn's.
"""

import pickle

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    make_classification,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score

import sklink
from sklink import Database
from sklink.datasets import (
    make_relational_classification,
    make_relational_regression,
)
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalGradientBoostingRegressor,
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.exceptions import UnknownEntityError
from sklink.inspection import export_text
from sklink.utils._testing import assert_no_table_copies  # noqa: PLC2701

ENTITY = {"entity": "customers", "key": 0}


@pytest.mark.parametrize("n_estimators", [1, 4])
def test_forest_is_the_mean_of_its_trees(n_estimators):
    """ENS-12: probabilities and predictions are the mean over the trees."""
    database, X, y = make_relational_classification(
        150, signal="mixed", n_classes=2, random_state=0
    )
    labels = np.asarray(["no", "yes"])[y]
    forest = RelationalRandomForestClassifier(
        database, n_estimators=n_estimators, max_conditions=2, random_state=0, **ENTITY
    ).fit(X, labels)
    for tree in forest.estimators_:
        np.testing.assert_array_equal(tree.classes_, forest.classes_)
        assert set(tree.predict(X)) <= set(forest.classes_)
    expected = np.mean([tree.predict_proba(X) for tree in forest.estimators_], axis=0)
    probabilities = forest.predict_proba(X)
    np.testing.assert_allclose(probabilities, expected)
    probabilities.fill(0)
    np.testing.assert_allclose(forest.predict_proba(X), expected)
    target = y + np.linspace(0.0, 1.0, len(y))
    regressor = RelationalRandomForestRegressor(
        database, n_estimators=n_estimators, max_depth=4, random_state=0, **ENTITY
    ).fit(X, target)
    np.testing.assert_allclose(
        regressor.predict(X),
        np.mean([tree.predict(X) for tree in regressor.estimators_], axis=0),
    )


def test_max_samples_above_n_samples_is_not_clipped():
    """ENS-04: an integer ``max_samples`` is a number of draws, not a cap."""
    database, X, y = make_relational_classification(80, random_state=0)
    forest = RelationalRandomForestClassifier(
        database, n_estimators=3, max_samples=200, random_state=0, **ENTITY
    ).fit(X, y)
    for tree in forest.estimators_:
        assert tree.tree_.weighted_n_node_samples[0] == 200


def test_workers_give_the_same_forest_under_any_configuration():
    """A-ENS-3: identical probabilities with one and four workers, also under
    another cache, chunk and engine-thread configuration. A-ENS-6 (ENS-06):
    the workers receive no ``Database``, none is built or unpickled here, and
    every tree reads the forest's own. A backend that cannot return results as
    a generator (``multiprocessing``) gives the same forest too."""
    database, X, y = make_relational_classification(120, signal="mixed", random_state=0)

    def fit(n_jobs):
        return RelationalRandomForestClassifier(
            database,
            n_estimators=4,
            max_conditions=2,
            n_jobs=n_jobs,
            random_state=0,
            **ENTITY,
        ).fit(X, y)

    reference = fit(1).predict_proba(X)
    configuration = {
        "cache_bytes": 0,
        "chunk_rows": 7,
        "engine_threads": 1,
        "tree_kernels": "numpy",
    }
    with sklink.config_context(**configuration), assert_no_table_copies():
        forest = fit(4)
        proba = forest.predict_proba(X)
    np.testing.assert_array_equal(proba, reference)
    assert all(tree.database is database for tree in forest.estimators_)
    # A joblib backend that cannot return a generator grows the same forest.
    with joblib.parallel_backend("multiprocessing"):
        np.testing.assert_array_equal(fit(2).predict_proba(X), reference)


def _learned(model, X):
    """Everything a fitted forest or tree learned, and what it predicts."""
    trees = getattr(model, "estimators_", [model])
    out = [model.apply(X)]
    out += [model.predict_proba(X) if hasattr(model, "classes_") else model.predict(X)]
    for tree in trees:
        t = tree.tree_
        out += [t.children_left, t.children_right, t.expression, t.threshold]
        out += [t.missing_go_to_left, t.value, t.impurity, t.improvement]
        out += [t.weighted_n_node_samples, *t.categories_left]
        out += [[e.name for e in tree.expressions_]]
    return out


def _flat_with_categories(n, n_classes):
    rng = np.random.default_rng(1)
    X, y = make_classification(
        n, 8, n_informative=5, n_classes=n_classes, random_state=1
    )
    X[rng.random(X.shape) < 0.05] = np.nan
    X = X.astype(object)
    X[:, 0] = np.asarray(["a", "b", "c", "d"], dtype=object)[rng.integers(0, 4, n)]
    return None, X, y


@pytest.mark.parametrize(
    "case",
    [
        "relational-weights",
        "relational-3-classes",
        "relational-regression",
        "relational-ranked",
        "flat-categories",
        "flat-entropy",
        "flat-regression",
    ],
)
def test_tree_kernels_never_change_what_is_learned(case):
    """CFG-01 for ``tree_kernels``: the Numba kernels (used by ``"auto"``
    when Numba is installed) and the NumPy code learn bit for bit the same
    forests, trees and predictions, for every criterion, with weights,
    fractional class weights, missing values, categories, categories ranked
    on the draws of each tree, and several workers. Without Numba both runs
    take the NumPy path."""
    forest = RelationalRandomForestClassifier
    params = {"n_estimators": 3, "random_state": 0}
    fit_params = {}
    if case.startswith("relational"):
        maker = (
            make_relational_regression
            if case.endswith("regression")
            else make_relational_classification
        )
        extra = {} if case.endswith("regression") else {"missing_rate": 0.1}
        signal = "mixed"
        if case.endswith("3-classes"):
            extra["n_classes"] = 3
            signal = "child_numeric"
        database, X, y = maker(300, signal=signal, random_state=0, **extra)
        params.update(database=database, max_conditions=2, **ENTITY)
    else:
        database, X, y = _flat_with_categories(500, 3)
        if case.endswith("regression"):
            y = X[:, 1].astype(float) * 2 + np.random.default_rng(0).normal(size=len(y))
            y[np.isnan(y)] = 0.0
    if case.endswith("regression"):
        forest = RelationalRandomForestRegressor
    if case == "relational-weights":
        fit_params["sample_weight"] = np.random.default_rng(2).integers(0, 3, len(y))
        params.update(class_weight={0: 0.7, 1: 1.6}, max_features=None, n_jobs=2)
    if case == "relational-3-classes":
        params.update(class_weight="balanced_subsample", min_weight_fraction_leaf=0.01)
    if case == "relational-ranked":
        # Each tree ranks the categories on its draws, in its worker.
        fit_params["sample_weight"] = np.random.default_rng(2).integers(0, 3, len(y))
        params.update(max_categories=1, max_condition_bins=3, n_jobs=2)
    if case == "flat-entropy":
        params.update(criterion="entropy", max_samples=0.5)
    models = []
    for kernels in ("numpy", "auto"):
        with sklink.config_context(tree_kernels=kernels):
            model = forest(**params).fit(X, y, **fit_params)
            tree = model.estimators_[0]
            single = type(tree)(**tree.get_params()).fit(X, y)
            models.append([*_learned(model, X), *_learned(single, X)])
    if case == "relational-ranked":
        assert any(" in (" in e.name for e in model.expressions_)
    for numpy_part, auto_part in zip(*models, strict=True):
        if isinstance(numpy_part, list):
            assert numpy_part == auto_part
        else:
            np.testing.assert_array_equal(numpy_part, auto_part)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tree_kernels_never_change_what_boosting_learns_with_l2(task):
    """CFG-01 for ``tree_kernels`` with ``l2_regularization``: the Numba
    kernels score the penalized Newton splits and learn bit for bit the
    boosting of the NumPy code, with weights and missing values."""
    maker = (
        make_relational_regression
        if task == "regression"
        else make_relational_classification
    )
    extra = {} if task == "regression" else {"missing_rate": 0.1}
    database, X, y = maker(300, signal="mixed", random_state=0, **extra)
    model = (
        RelationalGradientBoostingRegressor
        if task == "regression"
        else RelationalGradientBoostingClassifier
    )
    params = {"n_estimators": 4, "max_depth": 3, "l2_regularization": 5.0}
    weight = np.random.default_rng(2).integers(0, 3, len(y))
    models = []
    for kernels in ("numpy", "auto"):
        with sklink.config_context(tree_kernels=kernels):
            fitted = model(database, random_state=0, **params, **ENTITY).fit(
                X, y, sample_weight=weight
            )
            learned = [
                fitted.predict(X),
                *(part for t in fitted.estimators_.ravel() for part in _learned(t, X)),
            ]
            models.append(learned)
    for numpy_part, auto_part in zip(*models, strict=True):
        if isinstance(numpy_part, list):
            assert numpy_part == auto_part
        else:
            np.testing.assert_array_equal(numpy_part, auto_part)


def test_trees_grown_in_one_group_are_the_trees_grown_alone():
    """A-ENS-3: each task grows a group of trees side by side and scores their
    nodes in shared batches. Without ``n_jobs`` the forest follows joblib's
    ``parallel_config``, whose workers then grow smaller groups, and the
    forest stays the same: also with many classes (larger histograms per
    batch), sample weights and a minimum leaf weight."""
    X, y = make_classification(
        600, 10, n_informative=8, n_classes=12, n_clusters_per_class=1, random_state=0
    )
    weight = np.random.default_rng(0).integers(1, 4, len(y)).astype(float)
    forest = RelationalRandomForestClassifier(
        n_estimators=6,
        max_features=0.5,
        min_weight_fraction_leaf=0.01,
        random_state=0,
    )
    together = clone(forest).fit(X, y, sample_weight=weight)
    with joblib.parallel_config(backend="threading", n_jobs=6):
        alone = clone(forest).fit(X, y, sample_weight=weight)
    for one, other in zip(_learned(together, X), _learned(alone, X), strict=True):
        if isinstance(one, list):
            assert one == other
        else:
            np.testing.assert_array_equal(one, other)


def test_a_failing_parallel_call_raises_once():
    """An error of joblib's call itself (here ``n_jobs=0``) is raised as is,
    not caught by the fallback for backends without generators, which would
    grow every tree a second time and chain the two errors."""
    database, X, y = make_relational_classification(40, random_state=0)
    forest = RelationalRandomForestClassifier(
        database, n_estimators=2, n_jobs=0, **ENTITY
    )
    with pytest.raises(ValueError, match="n_jobs == 0") as info:
        forest.fit(X, y)
    assert info.value.__context__ is None


SKLEARN_19 = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 9)


@pytest.mark.skipif(not SKLEARN_19, reason="the reference bootstrap is 1.9's")
@pytest.mark.parametrize(
    ("params", "weighted"),
    [
        ({}, False),
        ({}, True),
        ({"class_weight": "balanced"}, False),
        ({"class_weight": {0: 1.0, 1: 3.0}}, True),
        ({"class_weight": "balanced_subsample"}, True),
        ({"max_samples": 0.5}, True),
        ({"max_samples": 300}, False),
    ],
)
def test_bootstrap_draws_match_scikit_learn(params, weighted):
    """Same rows drawn, and the same root weight, as RandomForestClassifier."""
    X, y = make_classification(120, 4, random_state=0)
    weight = np.random.default_rng(0).integers(0, 4, len(y)).astype(np.float64)
    fit_params = {"sample_weight": weight} if weighted else {}
    ours = RelationalRandomForestClassifier(n_estimators=4, random_state=0, **params)
    reference = RandomForestClassifier(n_estimators=4, random_state=0, **params)
    ours.fit(X, y, **fit_params)
    reference.fit(X, y, **fit_params)
    for drawn, expected in zip(
        ours.estimators_samples_, reference.estimators_samples_, strict=True
    ):
        np.testing.assert_array_equal(drawn, expected)
    np.testing.assert_allclose(
        [t.tree_.weighted_n_node_samples[0] for t in ours.estimators_],
        [t.tree_.weighted_n_node_samples[0] for t in reference.estimators_],
    )


def test_saved_forest_does_not_grow_with_the_training_rows():
    """The rows drawn for each tree are drawn again from its seed when asked
    for, so a saved forest holds no index per training row and tree, and a
    loaded one gives the same draws."""
    X, y = make_classification(4000, 4, random_state=0)
    forest = RelationalRandomForestClassifier(
        n_estimators=20, max_depth=1, random_state=0
    ).fit(X, y)
    blob = pickle.dumps(forest)
    assert len(blob) < len(X) * forest.n_estimators
    for drawn, again in zip(
        forest.estimators_samples_, pickle.loads(blob).estimators_samples_, strict=True
    ):
        np.testing.assert_array_equal(drawn, again)


def test_sample_weight_sets_how_often_rows_are_drawn():
    """Weights choose the draws, trees weigh rows by draw counts only, a float
    max_samples is a fraction of the total weight, out-of-bag rows are the rows
    a tree did not draw, and without bootstrap trees see the weights."""
    database, X, y = make_relational_classification(100, random_state=0)
    weight = np.tile([0.0, 1.0, 3.0, 2.0], 25)
    forest = RelationalRandomForestClassifier(
        database,
        n_estimators=30,
        max_samples=0.3,
        oob_score=True,
        random_state=0,
        **ENTITY,
    ).fit(X, y, sample_weight=weight)
    for tree, drawn in zip(forest.estimators_, forest.estimators_samples_, strict=True):
        assert len(drawn) == int(0.3 * weight.sum())
        assert np.all(weight[drawn] > 0)
        assert tree.tree_.weighted_n_node_samples[0] == len(drawn)
    # Rows of weight zero are never drawn, so every tree predicts them out of bag.
    never = weight == 0
    expected = np.mean(
        [tree.predict_proba(X[never]) for tree in forest.estimators_], axis=0
    )
    np.testing.assert_allclose(forest.oob_decision_function_[never], expected)

    no_bootstrap = RelationalRandomForestClassifier(
        database, n_estimators=2, bootstrap=False, random_state=0, **ENTITY
    ).fit(X, y, sample_weight=weight)
    for tree in no_bootstrap.estimators_:
        assert tree.tree_.weighted_n_node_samples[0] == weight.sum()


def test_rare_class_keeps_every_column_of_predict_proba():
    """A-ENS-5: a class with under 1 % of the samples, absent from the bootstrap
    of some trees, still has its column, in the order of ``classes_``."""
    database, X, y = make_relational_classification(
        300, signal="child_numeric", output="numpy", random_state=0
    )
    labels = np.where(y == 1, "b", "a").astype(object)
    labels[[5, 17]] = "rare"
    forest = RelationalRandomForestClassifier(
        database, n_estimators=8, max_depth=3, random_state=0, **ENTITY
    ).fit(X, labels)
    rare = np.flatnonzero(labels == "rare")
    missed = [not np.isin(rare, s).any() for s in forest.estimators_samples_]
    assert any(missed), "every tree drew the rare class: the case is not exercised"
    np.testing.assert_array_equal(forest.classes_, ["a", "b", "rare"])
    assert forest.n_classes_ == 3
    proba = forest.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    for tree, skipped in zip(forest.estimators_, missed, strict=True):
        tree_proba = tree.predict_proba(X)
        assert tree_proba.shape == (len(X), 3)
        if skipped:
            assert np.all(tree_proba[:, 2] == 0)
    assert np.all(proba[rare, 2] > 0)
    np.testing.assert_array_equal(
        forest.predict(X), forest.classes_[proba.argmax(axis=1)]
    )


def test_oob_score_agrees_with_cross_validation():
    """A-ENS-4: the OOB accuracy is within a fixed margin of 3-fold CV, and far
    from the training accuracy an in-bag estimate would give. With 400
    samples the two differ by 0.01 to 0.03 on four seeds (with 200, by up to
    0.09, which is noise in either estimate)."""
    database, X, y = make_relational_classification(
        400, signal="mixed", flip_y=0.1, output="numpy", random_state=0
    )
    params = {
        "n_estimators": 30,
        "max_conditions": 0,
        "max_depth": 4,
        "max_relationship_depth": 1,
        "random_state": 0,
        **ENTITY,
    }
    forest = RelationalRandomForestClassifier(database, oob_score=True, **params)
    oob = forest.fit(X, y).oob_score_
    cv = cross_val_score(
        RelationalRandomForestClassifier(database, **params),
        X,
        y,
        cv=KFold(3, shuffle=True, random_state=0),
    ).mean()
    assert abs(oob - cv) < 0.08
    assert forest.score(X, y) - oob > 0.08


def test_trees_rank_categories_without_the_targets_of_their_out_of_bag_samples():
    """A-ENS-4: each tree ranks the categories of a high-cardinality column on
    its own bootstrap sample, so that its out-of-bag samples, which estimate
    the forest's error, take no part in what it learns: changing their
    targets leaves the tree unchanged."""
    rng = np.random.default_rng(0)
    n = 300
    n_orders = rng.integers(1, 6, n)
    customer = np.repeat(np.arange(n), n_orders)
    # Most orders of a customer are at a merchant shared by six customers.
    merchant = np.where(
        rng.random(customer.size) < 0.8,
        customer // 6,
        rng.integers(0, n // 6, customer.size),
    )
    database = Database(
        {
            "customers": {
                "customer_id": np.arange(n),
                "age": rng.integers(18, 80, n).astype(float),
            },
            "orders": {
                "order_id": np.arange(customer.size),
                "customer_id": customer,
                "merchant": np.array([f"m{j:03d}" for j in merchant], dtype=object),
                "amount": rng.lognormal(3, 0.5, customer.size),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    X, y = np.arange(n)[:, None], rng.integers(0, 2, n)
    params = {"n_estimators": 2, "max_depth": 4, "random_state": 0, **ENTITY}
    forest = RelationalRandomForestClassifier(database, **params).fit(X, y)
    tree = forest.estimators_[0]
    assert any(" in (" in e.name for e in tree.expressions_)
    out_of_bag = np.setdiff1d(np.arange(n), forest.estimators_samples_[0])
    changed = y.copy()
    changed[out_of_bag] = 1 - changed[out_of_bag]
    again = RelationalRandomForestClassifier(database, **params).fit(X, changed)
    assert export_text(again.estimators_[0]) == export_text(tree)


def test_oob_prediction_is_the_mean_of_the_trees_that_did_not_draw_the_row():
    """ENS-13: ``oob_prediction_`` of the regressor and its R^2 ``oob_score_``."""
    database, X, y = make_relational_regression(
        80, signal="child_numeric", output="numpy", random_state=0
    )
    forest = RelationalRandomForestRegressor(
        database, n_estimators=12, max_depth=3, oob_score=True, random_state=0, **ENTITY
    ).fit(X, y)
    predictions = np.array([tree.predict(X) for tree in forest.estimators_])
    out_of_bag = np.ones_like(predictions, dtype=bool)
    for i, drawn in enumerate(forest.estimators_samples_):
        out_of_bag[i, drawn] = False
    assert out_of_bag.any(axis=0).all()
    expected = (predictions * out_of_bag).sum(axis=0) / out_of_bag.sum(axis=0)
    np.testing.assert_allclose(forest.oob_prediction_, expected)
    assert forest.oob_score_ == pytest.approx(r2_score(y, expected))


@pytest.mark.parametrize(
    "load", [load_breast_cancer, load_iris], ids=lambda f: f.__name__
)
def test_flat_mode_scores_like_scikit_learn(load):
    """A-ENS-8: 5-fold accuracy within 0.03 of RandomForestClassifier."""
    X, y = load(return_X_y=True)
    cv = KFold(5, shuffle=True, random_state=0)
    ours = cross_val_score(
        RelationalRandomForestClassifier(n_estimators=10, random_state=0), X, y, cv=cv
    )
    reference = cross_val_score(
        RandomForestClassifier(n_estimators=10, random_state=0), X, y, cv=cv
    )
    assert abs(ours.mean() - reference.mean()) < 0.03


def test_trees_from_workers_share_the_category_labels_of_their_candidates():
    """Trees grown in worker processes keep their split candidates with the
    category labels of the forest, held once, so that a forest with
    ``n_jobs=2`` pickles larger than with ``n_jobs=1`` by less than one copy
    of the labels (a copy per tree would add one for each tree but the
    first)."""
    rng = np.random.default_rng(0)
    n = 600
    X = np.empty((n, 2), dtype=object)
    X[:, 0] = rng.normal(size=n)
    X[:, 1] = np.asarray([f"c{i:04d}" for i in rng.integers(0, 400, n)], dtype=object)
    y = ((X[:, 0].astype(float) > 0) ^ (rng.random(n) < 0.2)).astype(np.int64)
    params = {"n_estimators": 4, "max_depth": 3, "record_candidates": 5}
    forests = {
        n_jobs: RelationalRandomForestClassifier(
            **params, n_jobs=n_jobs, random_state=0
        ).fit(X, y)
        for n_jobs in (1, 2)
    }
    labels = {}
    copy = 0
    for tree in forests[2].estimators_:
        table = tree.tree_.candidates
        for name, vocabulary in zip(table.names, table.vocabularies, strict=True):
            if vocabulary is not None:
                labels.setdefault(name, set()).add(id(vocabulary))
                copy = max(copy, len(pickle.dumps(vocabulary)))
    assert labels
    assert all(len(ids) == 1 for ids in labels.values())
    sizes = {k: len(pickle.dumps(f)) for k, f in forests.items()}
    assert sizes[2] - sizes[1] < copy


@pytest.mark.parametrize("chunk_rows", [1, 7])
def test_ensembles_predict_the_same_in_chunks_of_rows(chunk_rows):
    """Forests and gradient boosting (``predict``, ``predict_proba``,
    ``decision_function``, ``apply``, the OOB score) evaluate the
    expressions a chunk of rows at a time, so that thousands of expressions
    over many rows fit in memory. With chunks of one row, or of 7 rows with a
    last chunk of one, temporal ensembles that also read numeric and
    categorical columns of ``X`` give exactly the same output; unknown keys
    are counted over all the rows."""
    pytest.importorskip("pandas")  # adds columns to X as a DataFrame
    database, X, y = make_relational_regression(
        60, with_time=True, n_cutoffs=2, random_state=0
    )
    assert len(X) % 7 == 1
    rng = np.random.default_rng(0)
    X = X.assign(
        score=rng.normal(size=len(X)), tier=rng.choice(["a", "b", "c"], len(X))
    )
    labels = (y > np.median(y)).astype(int) + (y > np.quantile(y, 0.8))
    entities = {"entity": "customers", "key": "customer_id", "time": "cutoff"}
    params = {
        **entities,
        "n_estimators": 20,
        "oob_score": True,
        "random_state": 0,
    }

    def run():
        regressor = RelationalRandomForestRegressor(database, **params).fit(X, y)
        classifier = RelationalRandomForestClassifier(database, **params).fit(X, labels)
        return (
            regressor.predict(X),
            regressor.apply(X),
            regressor.oob_prediction_,
            classifier.predict_proba(X),
            classifier.apply(X),
            classifier.oob_decision_function_,
            *boosting(),
        )

    def boosting():
        boosted = {"n_estimators": 10, "max_depth": 2, "random_state": 0}
        regressor = RelationalGradientBoostingRegressor(
            database, **entities, **boosted
        ).fit(X, y)
        classifier = RelationalGradientBoostingClassifier(
            database, **entities, **boosted
        ).fit(X, labels)
        return (
            regressor.predict(X),
            regressor.apply(X),
            classifier.predict_proba(X),
            classifier.decision_function(X),
            classifier.apply(X),
        )

    expected = run()
    with sklink.config_context(chunk_rows=chunk_rows):
        chunked = run()
    for got, want in zip(chunked, expected, strict=True):
        np.testing.assert_array_equal(got, want)

    forest = RelationalRandomForestClassifier(database, **params).fit(X, labels)
    unknown = X.assign(customer_id=X["customer_id"].where(np.arange(len(X)) % 3 > 0))
    unknown["customer_id"] = unknown["customer_id"].fillna(10**9)
    n_unknown = int((np.arange(len(X)) % 3 == 0).sum())
    expected_error = pytest.raises(UnknownEntityError, match=f"^{n_unknown} ")
    with sklink.config_context(chunk_rows=chunk_rows), expected_error:
        forest.predict(unknown)
