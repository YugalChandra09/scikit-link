"""A-DB-3: fit, ``detach``, pickle, load, ``rebind`` and predict again.

Covers DB-17 to DB-20: the detached model holds no table, refuses to work,
and gives the same output once bound to a new database with the same schema;
``rebind`` lists what a smaller database lacks.
"""

import pickle

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

import sklink
from sklink import Database
from sklink.exceptions import DetachedDatabaseError, PerformanceWarning, SchemaError
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import (  # noqa: PLC2701
    SHOP_OPTIONS,
    add_future_rows,
    assert_features_equal,
    export_tables,
    make_shop_tables,
    rebuild,
    time_values,
)

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 3]).reshape(-1, 1)


def fresh_copy(database):
    """A separately built database with the same data and declarations."""
    return rebuild(database, export_tables(database))


def test_detach_pickle_rebind_gives_the_same_matrix(shop_db):
    """A-DB-3: the whole persistence cycle on the featurizer."""
    featurizer = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(X)
    expected = featurizer.transform(X)

    detached = sklink.detach(featurizer)
    assert featurizer.database is shop_db
    assert not isinstance(detached.database, Database)
    with pytest.raises(DetachedDatabaseError, match="rebind"):
        detached.transform(X)
    blob = pickle.dumps(detached)
    assert len(blob) < len(pickle.dumps(featurizer))

    other = fresh_copy(shop_db)
    assert other.fingerprint != shop_db.fingerprint
    rebound = sklink.rebind(pickle.loads(blob), other)
    assert rebound.database is other
    assert_features_equal(rebound.transform(X), expected)


def test_rebind_a_pipeline_and_extra_columns_are_allowed(shop_db):
    """A-DB-3, DB-19, DB-20: nested estimators are rebound; extra columns and
    tables are fine."""
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1])
    pipeline = make_pipeline(
        RelationalFeaturizer(shop_db, entity="customers", key=0),
        SimpleImputer(keep_empty_features=True),
        DecisionTreeClassifier(random_state=0),
    ).fit(X, y)
    expected = pipeline.predict_proba(X)
    tables = export_tables(shop_db)
    tables["orders"]["note"] = np.array(["n"] * shop_db.n_rows("orders"), dtype=object)
    tables["stores"] = {"store_id": np.array([1, 2])}
    wider = Database(
        tables,
        **{
            **SHOP_OPTIONS,
            "primary_keys": {**SHOP_OPTIONS["primary_keys"], "stores": "store_id"},
        },
    )
    loaded = pickle.loads(pickle.dumps(sklink.detach(pipeline)))
    rebound = sklink.rebind(loaded, wider)
    assert rebound[0].database is wider
    np.testing.assert_array_equal(rebound.predict_proba(X), expected)


def test_rebind_to_a_database_missing_used_columns_lists_them(shop_db):
    """A-DB-3, DB-19: ``SchemaError`` names every missing table and column."""
    # Three hops reach the products table through the order items.
    featurizer = RelationalFeaturizer(
        shop_db, entity="customers", key=0, max_relationship_depth=3
    ).fit(X)
    tables = make_shop_tables()
    del tables["orders"]["amount"]
    del tables["products"]
    options = {
        "primary_keys": {
            k: v for k, v in SHOP_OPTIONS["primary_keys"].items() if k != "products"
        },
        "relationships": SHOP_OPTIONS["relationships"][:2],
    }
    smaller = Database({**tables, "order_items": {**tables["order_items"]}}, **options)
    with pytest.raises(SchemaError) as info:
        sklink.rebind(sklink.detach(featurizer), smaller)
    message = str(info.value)
    assert "column orders.amount" in message
    assert "table 'products'" in message
    assert "relationship 'order_items.product_id->products'" in message


def test_rebind_only_needs_what_the_model_reads(shop_db):
    """DB-19: ``schema_`` is the part of the schema the model uses."""
    featurizer = RelationalFeaturizer(
        shop_db, entity="customers", key=0, include=["mean(orders.amount)"]
    ).fit(X)
    assert set(featurizer.schema_.table_names) == {"customers", "orders"}
    tables = make_shop_tables()
    orders_only = Database(
        {"customers": tables["customers"], "orders": tables["orders"]},
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=SHOP_OPTIONS["relationships"][:1],
    )
    rebound = sklink.rebind(featurizer, orders_only)
    assert_features_equal(rebound.transform(X), featurizer.transform(X))


def test_rebind_with_future_rows_keeps_temporal_outputs(temporal_db):
    """A-DB-3 temporal variant (T16): rebinding to a database that gained rows
    after every cutoff gives the same features."""
    cutoffs = np.array(["2020-07-01"] * len(X), dtype="datetime64[ns]")
    X_t = np.empty((len(X), 2), dtype=object)
    X_t[:, 0], X_t[:, 1] = X[:, 0].tolist(), list(cutoffs)
    featurizer = RelationalFeaturizer(
        temporal_db, entity="customers", key=0, time=1, windows=["30d"]
    ).fit(X_t)
    after = time_values(temporal_db).max() + np.timedelta64(1, "D")
    grown = add_future_rows(temporal_db, "customers", after=after)
    rebound = sklink.rebind(
        pickle.loads(pickle.dumps(sklink.detach(featurizer))), grown
    )
    assert_features_equal(rebound.transform(X_t), featurizer.transform(X_t))


def test_large_in_memory_database_warns_once_when_pickled(shop_db):
    """DB-17: pickling an in-memory database above the threshold warns once."""
    database = fresh_copy(shop_db)
    with sklink.config_context(warn_pickle_bytes=10):
        with pytest.warns(PerformanceWarning, match="detach") as record:
            pickle.dumps(database)
        assert [w.filename for w in record] == [__file__]
        pickle.dumps(database)  # no second warning: filterwarnings=error


def test_parquet_backed_database_pickles_as_a_reference(tmp_path, shop_db):
    """DB-17: a database read from files pickles as references to them, without
    data and without the size warning, and loads with the same fingerprint."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    for name, columns in make_shop_tables().items():
        arrow = {
            c: pa.array(v.tolist() if v.dtype.kind == "O" else v)
            for c, v in columns.items()
        }
        pq.write_table(pa.table(arrow), tmp_path / f"{name}.parquet")
    database = Database.from_parquet_dir(tmp_path, schema=shop_db.schema)
    with sklink.config_context(warn_pickle_bytes=10):
        blob = pickle.dumps(database)  # no warning: filterwarnings=error
    assert len(blob) < len(pickle.dumps(fresh_copy(shop_db)))
    loaded = pickle.loads(blob)
    assert loaded.fingerprint == database.fingerprint
    assert loaded.schema == database.schema
    featurizer = RelationalFeaturizer(database, entity="customers", key=0).fit(X)
    assert_features_equal(
        sklink.rebind(featurizer, loaded).transform(X), featurizer.transform(X)
    )
