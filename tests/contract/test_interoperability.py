"""Relational estimators inside scikit-learn meta-estimators (TEST-01).

A-TREE-4 and A-ENS-7 (T03): grid, randomized and halving searches, bagging,
boosting, calibration, stacking, voting, self-training, one-vs-rest and
decision thresholds fit and predict a relational tree and forest, with
``X`` as a NumPy array and as a DataFrame, the key given by position. The
meta-estimators clone, slice and reorder ``X`` and pass ``sample_weight``;
every copy of the estimator still reads the same ``Database`` object and the
predictions keep the signal that only the related rows carry. Worker
processes and pickling hand back models that share the original database, and
scikit-learn's model inspection tools permute the key column like any other
column of ``X``.

Libraries around scikit-learn that sklink does not depend on are tried only
when they are installed, so that an environment with them catches regressions.
"""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GridSearchCV,
    HalvingGridSearchCV,
    RandomizedSearchCV,
    TunedThresholdClassifierCV,
    cross_validate,
    train_test_split,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.tree import DecisionTreeClassifier

from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.exceptions import UnknownEntityError
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

ENTITY = {"entity": "customers", "key": 0}


@pytest.fixture(scope="module", params=["numpy", "pandas"])
def problem(request):
    if request.param == "pandas":
        pytest.importorskip("pandas")
    database, X, y = make_relational_classification(
        200, signal="child_numeric", output=request.param, random_state=0
    )
    return database, *train_test_split(X, y, test_size=0.3, random_state=0)


ESTIMATORS = {
    "tree": lambda db, **p: RelationalDecisionTreeClassifier(
        db, random_state=0, **ENTITY, **{"max_depth": 2, **p}
    ),
    "forest": lambda db, **p: RelationalRandomForestClassifier(
        db, n_estimators=3, random_state=0, **ENTITY, **{"max_depth": 2, **p}
    ),
}

META = {
    "grid_search": lambda est, db: GridSearchCV(est, {"max_depth": [1, 2]}, cv=2),
    "randomized_search": lambda est, db: RandomizedSearchCV(
        est, {"max_depth": [1, 2]}, n_iter=2, cv=2, random_state=0
    ),
    "bagging": lambda est, db: BaggingClassifier(est, n_estimators=3, random_state=0),
    "adaboost": lambda est, db: AdaBoostClassifier(
        clone(est).set_params(max_depth=1), n_estimators=3, random_state=0
    ),
    "calibrated": lambda est, db: CalibratedClassifierCV(est, cv=2),
    "stacking": lambda est, db: StackingClassifier(
        [
            (
                "featurizer",
                make_pipeline(
                    RelationalFeaturizer(db, **ENTITY),
                    DecisionTreeClassifier(max_depth=3, random_state=0),
                ),
            ),
            ("relational", est),
        ],
        cv=2,
    ),
    # Validates X into an array and refits on growing subsets of the rows.
    "self_training": lambda est, db: SelfTrainingClassifier(est, max_iter=2),
    # Cross-validates the decision threshold, then refits on all the rows.
    "tuned_threshold": lambda est, db: TunedThresholdClassifierCV(est, cv=2),
    "fixed_threshold": lambda est, db: FixedThresholdClassifier(est, threshold=0.4),
    # Fits on growing subsets of the rows and keeps the best half of the grid.
    "halving_search": lambda est, db: HalvingGridSearchCV(
        est, {"max_depth": [1, 2]}, cv=2, min_resources=40, random_state=0
    ),
    "voting": lambda est, db: VotingClassifier(
        [
            ("relational", est),
            (
                "featurizer",
                make_pipeline(
                    RelationalFeaturizer(db, **ENTITY),
                    DecisionTreeClassifier(max_depth=3, random_state=0),
                ),
            ),
        ],
        voting="soft",
    ),
    "one_vs_rest": lambda est, db: OneVsRestClassifier(est),
}


def fitted_relational_estimators(meta):
    """Every fitted relational estimator held by a fitted meta-estimator."""
    found = []
    for name in (
        "best_estimator_",
        "estimator_",
        "estimators_",
        "calibrated_classifiers_",
    ):
        value = getattr(meta, name, None)
        if value is None:
            continue
        for item in value if isinstance(value, list) else [value]:
            item = getattr(item, "estimator", item)  # calibrated classifiers
            found.extend([item, *getattr(item, "estimators_", [])])
    for item in getattr(meta, "named_estimators_", {}).values():
        found.extend([item, *getattr(item, "steps", [])])
    return [
        e[1] if isinstance(e, tuple) else e
        for e in found
        if hasattr(e[1] if isinstance(e, tuple) else e, "database")
    ]


@pytest.mark.parametrize("meta", list(META))
@pytest.mark.parametrize("estimator", list(ESTIMATORS))
def test_meta_estimators_fit_and_predict_relational_models(problem, estimator, meta):
    """A-TREE-4, A-ENS-7: fit, predict and predict_proba through the wrapper,
    one row per sample, the related-rows signal kept, the database shared."""
    database, X_train, X_test, y_train, y_test = problem
    if meta == "self_training":
        # Unlabeled samples (-1) are labeled by the model itself.
        y_train = np.where(np.arange(len(y_train)) % 4 == 0, -1, y_train)
    model = META[meta](ESTIMATORS[estimator](database), database).fit(X_train, y_train)
    prediction = model.predict(X_test)
    assert prediction.shape == (len(y_test),)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(y_test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    # The population holds only the key: the score comes from the orders.
    assert model.score(X_test, y_test) > 0.9
    inner = fitted_relational_estimators(model)
    assert inner, "the meta-estimator holds no fitted relational estimator"
    assert all(e.database is database for e in inner)


@pytest.mark.parametrize("problem", ["numpy"], indirect=True)
def test_wrappers_of_several_targets_a_transformed_target_and_a_fitted_model(
    problem,
):
    """Multi-output wrappers fit one relational model per target, and a chain
    appends the predicted targets to X as columns after the key;
    TransformedTargetRegressor fits a relational regressor on a transformed
    target; FrozenEstimator keeps a fitted model as it is."""
    database, X_train, X_test, y_train, y_test = problem
    Y_train = np.column_stack([y_train, 1 - y_train])
    Y_test = np.column_stack([y_test, 1 - y_test])
    for wrapper in (MultiOutputClassifier, ClassifierChain):
        model = wrapper(ESTIMATORS["tree"](database)).fit(X_train, Y_train)
        assert model.predict(X_test).shape == Y_test.shape
        assert (model.predict(X_test) == Y_test).mean() > 0.9
        assert all(e.database is database for e in model.estimators_)
    target = np.where(y_train == 1, 50.0, 5.0)
    regressor = TransformedTargetRegressor(
        RelationalDecisionTreeRegressor(database, max_depth=2, **ENTITY),
        func=np.log,
        inverse_func=np.exp,
    ).fit(X_train, target)
    expected = np.where(y_test == 1, 50.0, 5.0)
    assert np.mean(np.isclose(regressor.predict(X_test), expected)) > 0.9
    fitted = ESTIMATORS["tree"](database).fit(X_train, y_train)
    frozen = FrozenEstimator(fitted).fit(X_test[:10], y_test[:10])
    np.testing.assert_array_equal(frozen.predict(X_test), fitted.predict(X_test))


@pytest.mark.parametrize("problem", ["numpy"], indirect=True)
@pytest.mark.parametrize("estimator", list(ESTIMATORS))
def test_worker_processes_and_pickle_give_back_the_same_database(problem, estimator):
    """T03, DB-14: estimators fitted in joblib worker processes come back
    sharing the caller's database, not one copy of the tables each, and so
    does a model pickled and loaded in the same process."""
    database, X_train, _, y_train, _ = problem
    result = cross_validate(
        ESTIMATORS[estimator](database),
        X_train,
        y_train,
        cv=2,
        n_jobs=2,
        return_estimator=True,
    )
    assert all(e.database is database for e in result["estimator"])
    assert result["test_score"].min() > 0.9
    restored = pickle.loads(pickle.dumps(result["estimator"][0]))
    assert restored.database is database


# A DataFrame X is covered by A-INS-5 in tests/integration/test_inspection.py.
@pytest.mark.parametrize("problem", ["numpy"], indirect=True)
@pytest.mark.parametrize("estimator", list(ESTIMATORS))
def test_inspection_tools_permute_and_vary_columns_of_the_population(
    problem, estimator
):
    """``permutation_importance`` credits the key column, through which the
    related rows carry the signal, and not a noise column of ``X``;
    ``partial_dependence`` varies a sample feature with the keys unchanged."""
    database, X_train, X_test, y_train, y_test = problem
    rng = np.random.default_rng(0)
    X_train = np.hstack([X_train, rng.normal(size=(len(X_train), 1))])
    X_test = np.hstack([X_test, rng.normal(size=(len(X_test), 1))])
    model = ESTIMATORS[estimator](database).fit(X_train, y_train)
    result = permutation_importance(model, X_test, y_test, n_repeats=3, random_state=0)
    key, noise = result.importances_mean
    assert key > 0.3
    assert abs(noise) < 0.05
    dependence = partial_dependence(model, X_test, [1], grid_resolution=4)
    assert dependence["average"].shape == (1, 4)


@pytest.mark.parametrize(
    "key", [0, np.int64(0), np.array([0])], ids=["int", "numpy-int", "array"]
)
def test_bagging_on_some_columns_explains_the_missing_key(key):
    """A meta-estimator that passes some columns of ``X`` can leave the key
    out, and the positional key then reads another column: the error says so,
    for a position given as an integer, a NumPy integer or in an array."""
    database, X, y = make_relational_classification(60, output="numpy", random_state=0)
    X = np.column_stack([X, np.linspace(0.5, 1.5, len(y))])
    tree = RelationalDecisionTreeClassifier(
        database, entity="customers", key=key, max_depth=2, random_state=0
    )
    # Each estimator draws one of the two columns; with 8 of them the chance
    # that all keep the key is 1 in 256, whatever scikit-learn's draws.
    model = BaggingClassifier(tree, n_estimators=8, max_features=0.5, random_state=0)
    with pytest.raises(UnknownEntityError, match="move the key column or leave it"):
        model.fit(X, y)


def test_column_transformer_in_front_of_a_relational_model():
    """A ColumnTransformer that encodes the sample features of X keeps the key
    column by name with verbose_feature_names_out=False and pandas output.
    With its default prefixes, or with array output, the error says which
    setting keeps the key, instead of only listing the columns."""
    pytest.importorskip("pandas")
    database, X, y = make_relational_classification(
        200, signal="child_numeric", output="pandas", random_state=0
    )
    rng = np.random.default_rng(0)
    X = X.assign(
        age=np.where(np.arange(len(X)) % 7 == 0, np.nan, rng.normal(40, 10, len(X))),
        segment=rng.choice(["a", "b", "c"], len(X)),
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    def model(**options):
        encode = ColumnTransformer(
            [
                ("age", SimpleImputer(), ["age"]),
                ("segment", OneHotEncoder(sparse_output=False), ["segment"]),
            ],
            remainder="passthrough",
            **options,
        )
        tree = RelationalDecisionTreeClassifier(
            database,
            entity="customers",
            key="customer_id",
            max_depth=3,
            random_state=0,
        )
        return make_pipeline(encode, tree)

    fitted = model(verbose_feature_names_out=False).set_output(transform="pandas")
    assert fitted.fit(X_train, y_train).score(X_test, y_test) > 0.9
    assert "segment_a" in fitted[-1].feature_names_in_
    with pytest.raises(
        ValueError,
        match=r"verbose_feature_names_out=False.* or pass key='remainder__customer_id'",
    ):
        model().set_output(transform="pandas").fit(X_train, y_train)
    with pytest.raises(ValueError, match=r"set_output\(transform='pandas'\)"):
        model(verbose_feature_names_out=False).fit(X_train, y_train)


@pytest.mark.parametrize("problem", ["numpy"], indirect=True)
def test_skrub_table_vectorizer_reads_the_featurizer_frame(problem):
    """skrub's ``TableVectorizer`` encodes the frame of the featurizer, native
    categorical columns included, in front of a tabular estimator."""
    skrub = pytest.importorskip("skrub")
    pytest.importorskip("pandas")
    database, X_train, X_test, y_train, y_test = problem
    model = make_pipeline(
        RelationalFeaturizer(database, **ENTITY),
        skrub.TableVectorizer(),
        HistGradientBoostingClassifier(max_iter=20, random_state=0),
    ).set_output(transform="pandas")
    model.fit(X_train, y_train)
    assert model.score(X_test, y_test) > 0.9


@pytest.mark.parametrize("problem", ["numpy"], indirect=True)
def test_shap_explains_predict_proba_over_the_population(problem):
    """SHAP's model-agnostic ``Explainer`` masks columns of ``X`` with
    background rows; the key column gets the attribution of the related rows."""
    shap = pytest.importorskip("shap")
    database, X_train, X_test, y_train, _ = problem
    X_train = np.column_stack([X_train, np.zeros(len(X_train))])
    X_test = np.column_stack([X_test, np.zeros(len(X_test))])
    model = ESTIMATORS["forest"](database).fit(X_train, y_train)
    explainer = shap.Explainer(
        lambda Z: model.predict_proba(Z)[:, 1], X_train[:20].astype(np.float64)
    )
    values = explainer(X_test[:8].astype(np.float64)).values
    assert values.shape == (8, 2)
    assert np.abs(values[:, 0]).sum() > 0
    np.testing.assert_allclose(values[:, 1], 0.0)
