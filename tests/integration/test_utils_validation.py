"""Errors of ``sklink.utils.validation`` reached through ``fit`` (spec 10 §5).

Validation of ``X``, ``database``, ``entity``, ``key``, ``time`` and the shared
relational parameters is common to every estimator (``RelationalMixin``), so the
whole table runs on the tree, whose ``fit`` the forest also goes through (it
validates with a tree built from its own parameters). The featurizer and the
forest run the cases that reach each entry point and each parameter they pass
on: the shared checks, the database check and their own
``max_relationship_depth`` check. Errors of a single estimator live with its
other tests.

U-UT-1 asked for a unit table of the error branches of ``check_relational_X``.
Every branch is reachable in a few milliseconds through ``fit`` on the small
shop database, so they are covered here at integration level instead. The
tabular branches (1-D, 3-D, sparse, complex, empty or infinite ``X``) are
exercised by scikit-learn's ``check_estimator`` in flat mode.
"""

import importlib.util

import numpy as np
import pytest
from sklearn.base import clone

from sklink import detach
from sklink.ensemble import RelationalRandomForestRegressor
from sklink.exceptions import DetachedDatabaseError, SchemaError
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree import RelationalDecisionTreeClassifier
from sklink.utils._testing import make_shop_db  # noqa: PLC2701

SHOP = make_shop_db()
KEYS = np.arange(1, 9).reshape(-1, 1)
Y = np.arange(8) % 2
PANDAS = importlib.util.find_spec("pandas") is not None


def frame():
    import pandas as pd

    return pd.DataFrame({"customer_id": KEYS[:, 0]})


CASES = {
    "name with an array": (
        {"key": "customer_id"},
        lambda: KEYS,
        ValueError,
        "key='customer_id' is a column name but X has no column names",
    ),
    "name not in X": (
        {"key": "client"},
        frame,
        ValueError,
        r"key column 'client' not found in X\. Available columns: \['customer_id'\]",
    ),
    "key of another type": (
        {"key": True},
        lambda: KEYS,
        TypeError,
        "key must be column names or integer positions",
    ),
    "too many key columns": (
        {"key": [0, 1]},
        lambda: np.column_stack([KEYS, KEYS]),
        ValueError,
        "key names 2 columns but the primary key of 'customers' has 1",
    ),
    "time is the key": (
        {"time": 0},
        lambda: KEYS,
        ValueError,
        "time and key cannot be the same column",
    ),
    "database of another type": (
        {"database": {"customers": {}}},
        lambda: KEYS,
        TypeError,
        "database must be a sklink.Database or None, got dict",
    ),
    "entity of another type": (
        {"entity": 3},
        lambda: KEYS,
        TypeError,
        "entity must be a table name, got int",
    ),
    "entity missing": (
        {"entity": None},
        lambda: KEYS,
        ValueError,
        "entity is required when a database is given",
    ),
    "entity not in the database": (
        {"entity": "ghosts"},
        lambda: KEYS,
        SchemaError,
        "Unknown table 'ghosts'",
    ),
    "key position out of range": (
        {"key": 5},
        lambda: KEYS,
        ValueError,
        "key position 5 is out of range",
    ),
    "key with missing values": (
        {},
        lambda: np.array([[1], [None], [None]], dtype=object),
        ValueError,
        "key columns of X have 2 rows with missing values",
    ),
    "time that is not a date": (
        {"time": 1},
        lambda: np.array([[1, 3.5], [2, 1.0]], dtype=object),
        ValueError,
        "time column at position 1 of X must hold dates",
    ),
    "time with missing values": (
        {"time": 1},
        lambda: np.array([[1, np.datetime64("NaT", "ns")]], dtype=object),
        ValueError,
        "time column at position 1 of X has 1 missing values",
    ),
    "relational parameters without a database": (
        {"database": None},
        lambda: KEYS,
        ValueError,
        "entity, key and time need a database",
    ),
    "bad max_relationship_depth": (
        {"max_relationship_depth": -1},
        lambda: KEYS,
        ValueError,
        "max_relationship_depth must be an integer >= 0",
    ),
    "bad handle_unknown_entity": (
        {"handle_unknown_entity": "skip"},
        lambda: KEYS,
        ValueError,
        "handle_unknown_entity must be 'error' or 'empty'",
    ),
    "detached database": (
        {"database": detach(RelationalFeaturizer(SHOP)).database},
        lambda: KEYS,
        DetachedDatabaseError,
        r"sklink\.rebind",
    ),
}


# One case per entry point and per parameter the forest passes to its trees.
WIRING = (
    "key position out of range",
    "time is the key",
    "entity not in the database",
    "detached database",
    "bad max_relationship_depth",
    "bad handle_unknown_entity",
)
ESTIMATORS = {
    "featurizer": RelationalFeaturizer(SHOP, entity="customers", key=0),
    "tree": RelationalDecisionTreeClassifier(SHOP, entity="customers", key=0),
    "forest": RelationalRandomForestRegressor(
        SHOP, entity="customers", key=0, n_estimators=2
    ),
}


@pytest.mark.parametrize(
    ("estimator", "case"),
    [
        pytest.param(
            estimator,
            name,
            id=f"{estimator}-{name}",
            marks=pytest.mark.skipif(
                name == "name not in X" and not PANDAS, reason="Needs a DataFrame."
            ),
        )
        for estimator in ESTIMATORS
        for name in CASES
        if estimator == "tree" or name in WIRING
    ],
)
def test_invalid_population_or_database_names_the_problem(estimator, case):
    """Spec 10 §5 (A-EXC-1): type, standard base class and a message that names
    the parameter, table or column, for every estimator alike."""
    params, make_X, error, message = CASES[case]
    X = make_X()
    estimator = clone(ESTIMATORS[estimator]).set_params(**params)
    with pytest.raises(error, match=message) as info:
        estimator.fit(X, Y[: len(X)])
    assert isinstance(info.value, ValueError | TypeError | RuntimeError)
