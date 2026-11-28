"""scikit-learn's estimator checks on every public estimator in flat mode.

A-FE-2, A-TREE-3, A-ENS-2 (first half) and SK-13: with ``database=None`` an
estimator is a plain tabular estimator and passes the whole ``check_estimator``
suite. SK-09: the checks that pass metadata (``sample_weight``) also run with
metadata routing enabled, and a meta-estimator routes ``sample_weight`` to the
estimators that request it. The other checks pass no metadata, and sklink does
not read the routing setting, so running them twice would test nothing new.
A new estimator is added to ``FLAT_ESTIMATORS``;
``test_every_public_estimator_is_registered`` fails until it is.
"""

import functools

import numpy as np
import pytest
import sklearn
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.utils.estimator_checks import (
    check_sample_weight_equivalence_on_dense_data,
    parametrize_with_checks,
)

from sklink.cluster import RelationalClusteringTree, RelationalKMeans
from sklink.compose import TransformedTablesEstimator
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalGradientBoostingRegressor,
    RelationalIsolationForest,
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.utils._testing import public_estimators  # noqa: PLC2701

FLAT_ESTIMATORS = [
    RelationalFeaturizer(),
    RelationalDecisionTreeClassifier(random_state=0),
    RelationalDecisionTreeRegressor(random_state=0),
    RelationalRandomForestClassifier(n_estimators=5, random_state=0),
    RelationalRandomForestRegressor(n_estimators=5, random_state=0),
    RelationalGradientBoostingClassifier(n_estimators=5, random_state=0),
    RelationalGradientBoostingRegressor(n_estimators=10, random_state=0),
    # Two clusters, as scikit-learn's own checks configure KMeans: the check
    # data has duplicate points and three clusters would warn.
    RelationalKMeans(n_clusters=2, random_state=0),
    RelationalClusteringTree(n_clusters=3, random_state=0),
    RelationalIsolationForest(n_estimators=10, random_state=0),
    # Without a database there are no tables to transform: the wrapper fits
    # the estimator as it is.
    TransformedTablesEstimator(RelationalDecisionTreeClassifier(random_state=0)),
]

# {estimator class: {check name: reason}}. Only for checks that genuinely do not
# apply (for example sample-weight equivalence under bootstrap, as scikit-learn
# itself declares for its forests); never to make a failing check pass.
_BOOTSTRAP = (
    "Weights set how often a row is drawn, so they are equivalent to repeated "
    "rows in distribution, but the same seed draws different rows from the "
    "weighted and the repeated data; scikit-learn 1.9 declares the same for "
    "its forests. Without bootstrap the check passes (see below)."
)
EXPECTED_FAILED_CHECKS: dict[type, dict[str, str]] = {
    RelationalKMeans: {
        "check_sample_weight_equivalence_on_dense_data": (
            "The k-means++ initialization draws the same seeds differently from "
            "the weighted and the repeated data; scikit-learn declares the same "
            "for KMeans."
        ),
    },
    RelationalIsolationForest: {
        "check_sample_weight_equivalence_on_dense_data": (
            "Without bootstrap, each tree draws distinct rows with probabilities "
            "set by the weights, which is not equivalent to repeated rows (a "
            "repeated row can be drawn twice), and max_samples='auto' depends on "
            "the number of rows; scikit-learn declares the same for IsolationForest."
        ),
    },
    RelationalRandomForestClassifier: {
        "check_sample_weight_equivalence_on_dense_data": _BOOTSTRAP,
    },
    RelationalRandomForestRegressor: {
        "check_sample_weight_equivalence_on_dense_data": _BOOTSTRAP,
    },
}


_MARK = parametrize_with_checks(
    FLAT_ESTIMATORS,
    expected_failed_checks=lambda est: EXPECTED_FAILED_CHECKS.get(type(est), {}),
).mark
# scikit-learn 1.8 passes the cases as a generator: read it once and build both
# parametrizations from the list.
_ARGNAMES, _CASES, _IDS = _MARK.args[0], list(_MARK.args[1]), _MARK.kwargs["ids"]


def _check_name(case):
    check = case.values[1] if hasattr(case, "values") else case[1]
    while isinstance(check, functools.partial):
        check = check.func
    return check.__name__


_ROUTED = [case for case in _CASES if "weight" in _check_name(case)]


@pytest.mark.parametrize(_ARGNAMES, _CASES, ids=_IDS)
def test_sklearn_compatible_estimator(estimator, check):
    """A-FE-2, SK-13: the full suite, no expected failures."""
    check(estimator)


@pytest.mark.parametrize(_ARGNAMES, _ROUTED, ids=_IDS)
def test_sklearn_weight_checks_with_metadata_routing(estimator, check):
    """SK-09: the checks that pass ``sample_weight`` also pass with routing on."""
    with sklearn.config_context(enable_metadata_routing=True):
        check(estimator)


@pytest.mark.parametrize(
    "estimator",
    [e for e in FLAT_ESTIMATORS if is_classifier(e) or is_regressor(e)],
    ids=lambda e: type(e).__name__,
)
def test_meta_estimator_routes_sample_weight_to_a_requesting_estimator(estimator):
    """SK-09: with routing on, ``cross_validate`` passes ``sample_weight`` to an
    estimator that requests it, which fits as when given the weights directly,
    and refuses weights the estimator did not request."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    # Noisy labels, so the weights change the fitted model.
    y = (X[:, 0] + rng.normal(size=60) > 0).astype(int)
    weights = rng.integers(1, 4, size=60).astype(float)
    with sklearn.config_context(enable_metadata_routing=True):
        requested = sklearn.clone(estimator)
        # A meta-estimator routes metadata: the estimator inside it requests.
        consumer = getattr(requested, "estimator", requested)
        consumer.set_fit_request(sample_weight=True).set_score_request(
            sample_weight=False
        )
        routed = cross_validate(
            requested,
            X,
            y,
            cv=KFold(2),
            params={"sample_weight": weights},
            return_estimator=True,
        )
        with pytest.raises(ValueError, match="sample_weight"):
            cross_validate(
                sklearn.clone(estimator),
                X,
                y,
                cv=KFold(2),
                params={"sample_weight": weights},
            )
    train = np.arange(30, 60)  # the first of the two folds trains on the second half
    direct = sklearn.clone(estimator).fit(
        X[train], y[train], sample_weight=weights[train]
    )
    np.testing.assert_array_equal(routed["estimator"][0].predict(X), direct.predict(X))
    unweighted = sklearn.clone(estimator).fit(X[train], y[train])
    # Probabilities, when there are any: the labels of a few short trees can
    # agree although the weights changed the model.
    output = "predict_proba" if hasattr(direct, "predict_proba") else "predict"
    assert not np.array_equal(
        getattr(direct, output)(X), getattr(unweighted, output)(X)
    )


def test_every_public_estimator_is_registered():
    """TEST-01: the contract suites cover every public estimator."""
    registered = {type(e) for e in FLAT_ESTIMATORS}
    missing = sorted(c.__name__ for c in set(public_estimators()) - registered)
    assert not missing, f"Add to FLAT_ESTIMATORS: {missing}"


@pytest.mark.parametrize(
    "forest", [RelationalRandomForestClassifier, RelationalRandomForestRegressor]
)
def test_forest_without_bootstrap_treats_weights_as_repeated_rows(forest):
    """SK-08, ENS-03: the expected failure above is due to the bootstrap draws
    alone; without them, integer weights are repeated rows."""
    estimator = forest(n_estimators=5, bootstrap=False, random_state=0)
    check_sample_weight_equivalence_on_dense_data(forest.__name__, estimator)
