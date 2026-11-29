"""The relational checks of ``sklink.utils.estimator_checks``.

A-UT-1: every public estimator passes them, configured on the shop databases of
``sklink.utils._testing`` (static and temporal, by position and by name).
A-FE-2, A-TREE-3 and A-ENS-2 (second half): the featurizer, the trees and the
forests in relational mode. For the trees and forests the checks are also
A-TREE-6 (``check_unreachable_rows_ignored``, ``check_future_rows_ignored``),
A-TREE-7 (``check_row_order_invariance``, ``check_pickle_detach_rebind``) and
A-TREE-9 / A-ENS-9 (``check_pickle_detach_rebind``).
A-UT-2: deliberately broken estimators fail exactly the check written for
their defect, so the checks cannot pass vacuously.
A-UT-3: an estimator written with public API only, as a third party would,
passes them.

A new estimator is added to ``RELATIONAL_ESTIMATORS``.
"""

import importlib.util
import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import sklink
from sklink import Database
from sklink.cluster import RelationalClusteringTree, RelationalKMeans
from sklink.compose import TransformedTablesEstimator
from sklink.engine import Population, Visibility, get_backend
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalGradientBoostingRegressor,
    RelationalIsolationForest,
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.exceptions import InconsistentVersionWarning, UnknownEntityError
from sklink.expressions import Aggregate, enumerate_paths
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
    _setup,  # noqa: PLC2701
    check_relational_estimator,
    parametrize_with_relational_checks,
    relational_checks,
)
from sklink.utils.validation import check_database, check_relational_X

SHOP = make_shop_db()
TEMPORAL = make_temporal_db()

# Key and time columns by position: X is a NumPy array, so these run without
# pandas or Polars too. The four tree and forest entries are a half fraction of
# tree/forest x classifier/regressor x static/temporal: every pair of those
# dimensions appears once, and the temporal ones put ``time`` before and after
# ``key``. A static configuration of a temporal entry adds nothing beyond that,
# since ``check_static_database`` refits each temporal entry in static mode.
RELATIONAL_ESTIMATORS = [
    RelationalFeaturizer(SHOP, entity="customers", key=0),
    RelationalFeaturizer(TEMPORAL, entity="customers", key=1, time=0, windows=["30d"]),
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
        TEMPORAL,
        entity="customers",
        key=1,
        time=0,
        n_estimators=3,
        max_depth=3,
        random_state=0,
    ),
    # Boosting and clustering: the same half fraction over static/temporal,
    # with time before and after key.
    RelationalGradientBoostingClassifier(
        TEMPORAL,
        entity="customers",
        key=0,
        time=1,
        n_estimators=3,
        max_conditions=2,
        random_state=0,
    ),
    RelationalGradientBoostingRegressor(
        SHOP, entity="customers", key=0, n_estimators=3, subsample=0.8, random_state=0
    ),
    RelationalKMeans(
        TEMPORAL, entity="customers", key=1, time=0, n_clusters=2, random_state=0
    ),
    RelationalClusteringTree(
        TEMPORAL, entity="customers", key=1, time=0, n_clusters=3, random_state=0
    ),
    # Temporal, so that check_future_rows_ignored runs; check_static_database
    # covers the static mode.
    RelationalIsolationForest(
        TEMPORAL, entity="customers", key=0, time=1, n_estimators=10, random_state=0
    ),
    # The scaler learns from the order lines that the samples reach before
    # their cutoffs: unreachable and future rows change nothing.
    TransformedTablesEstimator(
        RelationalDecisionTreeClassifier(
            TEMPORAL, entity="customers", key=1, time=0, max_depth=3, random_state=0
        ),
        transformers=[("order_items", StandardScaler())],
    ),
]
# Key and time columns by name: the checks build X as a DataFrame, which needs
# pandas or Polars.
FRAMES = any(importlib.util.find_spec(m) for m in ("pandas", "polars"))
NEEDS_FRAMES = pytest.mark.skipif(
    not FRAMES, reason="Named key columns need X as a pandas or Polars DataFrame."
)
NAMED_ESTIMATORS = [
    RelationalFeaturizer(SHOP, entity="customers", conditional=True),
    RelationalRandomForestRegressor(
        TEMPORAL,
        entity="customers",
        key="customer_id",
        time="signup_at",
        n_estimators=3,
        max_depth=3,
        random_state=0,
    ),
]


@parametrize_with_relational_checks(RELATIONAL_ESTIMATORS)
def test_relational_estimator(estimator, check):
    """A-UT-1, A-FE-2: each relational check on each public estimator."""
    check(estimator)


@NEEDS_FRAMES
@parametrize_with_relational_checks(NAMED_ESTIMATORS)
def test_relational_estimator_with_named_columns(estimator, check):
    """A-UT-1 with ``key`` and ``time`` given by name, so ``X`` is a DataFrame."""
    check(estimator)


def test_every_public_estimator_is_registered():
    """TEST-01: the relational suite covers every public estimator."""
    # The positional list alone covers every class, so a session without pandas
    # still runs every estimator through the checks.
    registered = {type(e) for e in RELATIONAL_ESTIMATORS}
    missing = sorted(c.__name__ for c in set(public_estimators()) - registered)
    assert not missing, f"Add to RELATIONAL_ESTIMATORS: {missing}"


@pytest.mark.parametrize(
    "estimator",
    list({type(e): e for e in RELATIONAL_ESTIMATORS}.values()),
    ids=lambda e: type(e).__name__,
)
def test_saved_estimators_carry_the_version_that_saved_them(estimator, monkeypatch):
    """A model loaded by another version of the package says so, once.

    scikit-learn stamps its version on its own estimators only, so each
    estimator of this package keeps the package version in its pickled state.
    """
    fitted = _setup(estimator).fitted()
    state = fitted.__getstate__()
    assert state["_sklink_version"] == sklink.__version__
    saved = pickle.dumps(sklink.detach(fitted))
    # Warnings are errors in this suite: the same version loads silently.
    loaded = pickle.loads(saved)
    assert "_sklink_version" not in vars(loaded)
    # A state without the version, as before it was kept, loads silently too.
    del state["_sklink_version"]
    type(fitted).__new__(type(fitted)).__setstate__(state)

    monkeypatch.setattr("sklink._base.__version__", "0.0.0")
    with pytest.warns(InconsistentVersionWarning) as caught:
        pickle.loads(saved)
    # A forest and its trees warn with the same text, shown once by default.
    assert len({str(w.message) for w in caught}) == 1
    warning = caught[0].message
    assert warning.original_version == sklink.__version__
    assert warning.current_version == "0.0.0"
    assert sklink.__version__ in str(warning)
    assert caught[0].filename == __file__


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
    temporal = [c.__name__ for c in relational_checks(RELATIONAL_ESTIMATORS[1])]
    assert temporal == names


# ------------------------------------------------------ third-party estimator
class RowCounter(TransformerMixin, BaseEstimator):
    """Number of rows reached through each one-to-many relationship of the
    entity, and the columns of ``X`` as they are in flat mode.

    Written as a third party would: only ``sklink.utils.validation``,
    ``sklink.engine`` and ``sklink.expressions``, no private module.
    """

    def __init__(
        self,
        database=None,
        *,
        entity=None,
        key=None,
        time=None,
        handle_unknown_entity="error",
    ):
        self.database = database
        self.entity = entity
        self.key = key
        self.time = time
        self.handle_unknown_entity = handle_unknown_entity

    def _validate(self, X, *, reset):
        database = None
        if self.database is not None:
            database = check_database(self.database, entity=self.entity)
        validated = check_relational_X(
            self,
            X,
            reset=reset,
            database=database,
            entity=self.entity,
            key=self.key,
            time=self.time,
        )
        return validated, database

    def fit(self, X, y=None):
        validated, database = self._validate(X, reset=True)
        if database is None:
            self.expressions_ = ()
            self.schema_ = None
        else:
            paths = enumerate_paths(
                database.schema, entity=self.entity, max_relationship_depth=1
            )
            self.expressions_ = tuple(
                Aggregate("count", p) for p in paths if not p.is_to_one
            )
            self.schema_ = database.schema
        self._evaluate(validated, database)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return self._evaluate(*self._validate(X, reset=False))

    def _evaluate(self, validated, database):
        if database is None:
            return np.column_stack(
                [np.asarray(c.values, dtype=float) for c in validated.features]
            )
        population = Population(validated.keys, validated.key_missing, validated.cutoff)
        visibility = Visibility(time=self.time is not None)
        with get_backend().open(database) as session:
            resolved = session.resolve_population(self.entity, population, visibility)
            unknown = int(resolved.unknown[resolved.sample_to_group].sum())
            if unknown and self.handle_unknown_entity == "error":
                raise UnknownEntityError(
                    f"{unknown} rows of X have keys missing from {self.entity!r}."
                )
            block = session.evaluate(self.expressions_, resolved, visibility)
        return np.column_stack([block.values[e.name] for e in self.expressions_])


@pytest.mark.parametrize(
    "estimator",
    [
        RowCounter(SHOP, entity="customers", key=0),
        RowCounter(TEMPORAL, entity="customers", key=1, time=0),
        pytest.param(
            RowCounter(
                TEMPORAL, entity="customers", key="customer_id", time="signup_at"
            ),
            marks=NEEDS_FRAMES,
        ),
    ],
    ids=["static", "temporal", "named"],
)
def test_third_party_estimator_passes_the_checks(estimator):
    """A-UT-3, UT-04: public API is enough to write a compatible estimator."""
    check_relational_estimator(estimator)
