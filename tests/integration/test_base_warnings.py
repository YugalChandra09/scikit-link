"""Warnings emitted by every relational estimator in ``fit``.

EXC-05: a warning points at the caller's code, whatever the internal call depth
of the estimator. TIME-02 / TIME-05: in temporal mode, the warning about tables
without a time column names only tables whose rows the cutoff does not filter.
"""

import warnings

import numpy as np
import pytest

from sklink import Database
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.exceptions import LeakageWarning, SklinkWarning
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import RelationalDecisionTreeClassifier
from sklink.utils._testing import (  # noqa: PLC2701
    SHOP_OPTIONS,
    make_shop_db,
    make_shop_tables,
)

ESTIMATORS = [
    RelationalFeaturizer,
    RelationalDecisionTreeClassifier,
    RelationalRandomForestClassifier,
]
KEYS = np.arange(1, 9)
Y = np.arange(8) % 2


def fit(estimator, X):
    if isinstance(estimator, RelationalFeaturizer):
        return estimator.fit(X)
    return estimator.fit(X, Y)


def model(cls, database, **params):
    if cls is RelationalRandomForestClassifier:
        params.setdefault("n_estimators", 2)
    if cls is not RelationalFeaturizer:
        params.setdefault("random_state", 0)
    return cls(database, entity="customers", key=0, **params)


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_warnings_point_at_the_caller(cls):
    """EXC-05: the LeakageWarning of fit is attributed to this file."""
    estimator = model(cls, make_shop_db(), allow_reverse_paths=True)
    with pytest.warns(LeakageWarning, match="allow_reverse_paths") as record:
        fit(estimator, KEYS.reshape(-1, 1))
    assert [w.filename for w in record] == [__file__]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"oob_score": True, "n_estimators": 1}, "OOB scores"),
        ({"max_samples": 0.1}, "bootstrap samples"),
    ],
    ids=["oob", "max-samples"],
)
def test_forest_warnings_point_at_the_caller(params, match):
    """EXC-05: warnings raised deep inside the forest's fit land in this file."""
    estimator = model(RelationalRandomForestClassifier, make_shop_db(), **params)
    with pytest.warns(UserWarning, match=match) as record:
        fit(estimator, KEYS.reshape(-1, 1))
    assert {w.filename for w in record if match in str(w.message)} == {__file__}


def temporal_population():
    X = np.empty((8, 2), dtype=object)
    X[:, 0] = KEYS
    X[:, 1] = np.datetime64("2020-06-01")
    return X


UNTIMED = {
    # order_items hang from timed orders: the items of an order placed after
    # the cutoff are invisible too.
    "timed-parent": ({"orders": "ordered_at"}, None),
    # orders have no time column and are reached directly.
    "untimed-parent": ({"order_items": "added_at"}, "['orders']"),
    "entity-only": ({"customers": "signup_at"}, "['order_items', 'orders']"),
}


# Which tables are reported is decided by code shared by every estimator, so
# all the cases run on the forest (the deepest fit) and one on the others.
@pytest.mark.parametrize(
    ("cls", "case"),
    [(RelationalRandomForestClassifier, case) for case in UNTIMED]
    + [
        (cls, "untimed-parent")
        for cls in ESTIMATORS
        if cls is not RelationalRandomForestClassifier
    ],
    ids=lambda v: v if isinstance(v, str) else v.__name__,
)
def test_untimed_tables_warning_names_unfiltered_tables_only(cls, case):
    """TIME-05: only tables that the cutoff does not filter are reported, once,
    and attributed to the caller."""
    time_columns, untimed = UNTIMED[case]
    database = Database(
        make_shop_tables(with_time=True), **SHOP_OPTIONS, time_columns=time_columns
    )
    estimator = model(cls, database, time=1, max_relationship_depth=2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fit(estimator, temporal_population())
    messages = [str(w.message) for w in record if w.category is SklinkWarning]
    if untimed is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert messages[0].startswith(f"Temporal mode: tables {untimed} ")
        assert [w.filename for w in record] == [__file__]
