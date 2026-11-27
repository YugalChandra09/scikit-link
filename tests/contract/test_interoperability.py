"""Relational estimators inside scikit-learn meta-estimators (TEST-01).

A-TREE-4 and A-ENS-7 (T03): grid search, bagging, boosting, calibration and
stacking fit and predict a relational tree and forest, with ``X`` as a NumPy
array and as a DataFrame, the key given by position. The meta-estimators clone,
slice and reorder ``X`` and pass ``sample_weight``; every copy of the estimator
still reads the same ``Database`` object and the predictions keep the signal
that only the related rows carry.
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    StackingClassifier,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import RelationalDecisionTreeClassifier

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
}


def fitted_relational_estimators(meta):
    """Every fitted relational estimator held by a fitted meta-estimator."""
    found = []
    for name in ("best_estimator_", "estimators_", "calibrated_classifiers_"):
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
