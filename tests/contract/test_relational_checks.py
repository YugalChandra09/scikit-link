"""The relational checks of ``sklink.utils.estimator_checks``.

A-UT-1: every public estimator passes them, configured on the shop databases of
``sklink.utils._testing`` (static and temporal, by position and by name).
A-FE-2 (second half): the featurizer in relational mode.
A-UT-2: deliberately broken estimators fail exactly the check written for
their defect, so the checks cannot pass vacuously.

A new estimator is added to ``RELATIONAL_ESTIMATORS``.
"""

import numpy as np
import pytest

from sklink import Database
from sklink.engine import Population, Visibility
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.utils._testing import (  # noqa: PLC2701
    entity_keys,
    make_shop_db,
    make_temporal_db,
    public_estimators,
)
from sklink.utils.estimator_checks import (
    check_relational_estimator,
    parametrize_with_relational_checks,
    relational_checks,
)

SHOP = make_shop_db()
TEMPORAL = make_temporal_db()

RELATIONAL_ESTIMATORS = [
    RelationalFeaturizer(SHOP, entity="customers", key=0),
    RelationalFeaturizer(SHOP, entity="customers", conditional=True),
    RelationalFeaturizer(TEMPORAL, entity="customers", key=1, time=0, windows=["30d"]),
    RelationalDecisionTreeClassifier(
        SHOP, entity="customers", key=0, max_depth=3, random_state=0
    ),
    RelationalDecisionTreeRegressor(
        SHOP, entity="customers", key=0, max_depth=3, random_state=0
    ),
    RelationalDecisionTreeClassifier(
        TEMPORAL, entity="customers", key=0, time=1, max_depth=3, random_state=0
    ),
    RelationalRandomForestClassifier(
        SHOP, entity="customers", key=0, n_estimators=3, random_state=0
    ),
    RelationalRandomForestRegressor(
        SHOP, entity="customers", key=0, n_estimators=3, max_depth=3, random_state=0
    ),
]


@parametrize_with_relational_checks(RELATIONAL_ESTIMATORS)
def test_relational_estimator(estimator, check):
    """A-UT-1, A-FE-2: each relational check on each public estimator."""
    check(estimator)


def test_every_public_estimator_is_registered():
    """TEST-01: the relational suite covers every public estimator."""
    registered = {type(e) for e in RELATIONAL_ESTIMATORS}
    missing = sorted(c.__name__ for c in set(public_estimators()) - registered)
    assert not missing, f"Add to RELATIONAL_ESTIMATORS: {missing}"


# --------------------------------------------------------- broken estimators
class DeduplicatingFeaturizer(RelationalFeaturizer):
    """Returns one row per distinct row of X: breaks DATA-04."""

    def transform(self, X):
        out = super().transform(X)
        first = {}
        for i, row in enumerate(np.asarray(X, dtype=object)):
            first.setdefault(tuple(map(str, row)), i)
        return out[sorted(first.values())]


class FullTableVocabularyFeaturizer(RelationalFeaturizer):
    """Learns category vocabularies from every entity, not the training ones:
    breaks LEAK-01."""

    def _build_catalog(self, session, database, resolved, **kwargs):
        keys = entity_keys(database, self.entity)
        everyone = Population(keys, np.zeros(len(keys[0]), dtype=bool))
        resolved = session.resolve_population(self.entity, everyone, self._visibility())
        return super()._build_catalog(session, database, resolved, **kwargs)


class CutoffIgnoringFeaturizer(RelationalFeaturizer):
    """Accepts ``time`` but reads every row: breaks VIS-03."""

    def _visibility(self):
        return Visibility(allow_reverse_paths=bool(self.allow_reverse_paths))


class DatabaseCopyingFeaturizer(RelationalFeaturizer):
    """Copies its tables when cloned: breaks DB-14."""

    def __sklearn_clone__(self):
        params = self.get_params(deep=False)
        if isinstance(params["database"], Database):
            params["database"] = params["database"].with_tables()
        return type(self)(**params)


BROKEN = [
    (
        DeduplicatingFeaturizer(SHOP, entity="customers", key=0),
        "check_one_prediction_per_row",
    ),
    (
        FullTableVocabularyFeaturizer(SHOP, entity="customers", key=0),
        "check_unreachable_rows_ignored",
    ),
    (
        CutoffIgnoringFeaturizer(TEMPORAL, entity="customers", key=0, time=1),
        "check_future_rows_ignored",
    ),
    (
        DatabaseCopyingFeaturizer(SHOP, entity="customers", key=0),
        "check_clone_shares_database",
    ),
]


@pytest.mark.parametrize(
    ("estimator", "expected"), BROKEN, ids=[type(e).__name__ for e, _ in BROKEN]
)
def test_broken_estimator_fails_exactly_its_check(estimator, expected):
    """A-UT-2: the defect is caught by its check and by no other one."""
    failed = []
    for check in relational_checks(estimator):
        try:
            check(estimator)
        except AssertionError:
            failed.append(check.__name__)
    assert failed == [expected]

    with pytest.raises(AssertionError) as info:
        check_relational_estimator(estimator)
    assert any(expected in note for note in info.value.__notes__)
    check_relational_estimator(
        estimator, expected_failed_checks={expected: "known defect"}
    )


def test_unknown_check_names_are_refused():
    """UT-06: ``expected_failed_checks`` refers to checks by their stable names."""
    with pytest.raises(ValueError, match="check_typo"):
        check_relational_estimator(
            RELATIONAL_ESTIMATORS[0], expected_failed_checks={"check_typo": "no"}
        )


def test_checks_need_a_configured_relational_estimator():
    """UT-04: the checks explain what configuration they need."""
    with pytest.raises(ValueError, match=r"configured with a sklink\.Database"):
        check_relational_estimator(RelationalFeaturizer())


def test_static_estimators_skip_the_future_rows_check():
    """UT-05: ``check_future_rows_ignored`` only applies with ``time``."""
    names = [c.__name__ for c in relational_checks()]
    assert len(names) == len(set(names)) == 14
    static = [c.__name__ for c in relational_checks(RELATIONAL_ESTIMATORS[0])]
    assert "check_future_rows_ignored" not in static
    temporal = [c.__name__ for c in relational_checks(RELATIONAL_ESTIMATORS[2])]
    assert temporal == names
