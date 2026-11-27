"""scikit-learn's estimator checks on every public estimator in flat mode.

A-FE-2, A-TREE-3, A-ENS-2 (first half) and SK-13: with ``database=None`` an
estimator is a plain tabular estimator and passes the whole ``check_estimator``
suite, with metadata routing enabled and disabled (SK-09). A new estimator is
added to ``FLAT_ESTIMATORS``; ``test_every_public_estimator_is_registered``
fails until it is.
"""

import pytest
import sklearn
from sklearn.utils.estimator_checks import (
    check_sample_weight_equivalence_on_dense_data,
    parametrize_with_checks,
)

from sklink.ensemble import (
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
    RelationalRandomForestClassifier: {
        "check_sample_weight_equivalence_on_dense_data": _BOOTSTRAP,
    },
    RelationalRandomForestRegressor: {
        "check_sample_weight_equivalence_on_dense_data": _BOOTSTRAP,
    },
}


@pytest.mark.parametrize("routing", [False, True], ids=["routing-off", "routing-on"])
@parametrize_with_checks(
    FLAT_ESTIMATORS,
    expected_failed_checks=lambda est: EXPECTED_FAILED_CHECKS.get(type(est), {}),
)
def test_sklearn_compatible_estimator(estimator, check, routing):
    """A-FE-2, SK-13, SK-09: the full suite, no expected failures."""
    with sklearn.config_context(enable_metadata_routing=routing):
        check(estimator)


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
