"""The Database: equivalent inputs, no copies, complex schemas, integrity errors.

A-DB-1 (input formats), A-DB-2 (no table copies in ``GridSearchCV``), A-DB-4
(composite keys, self-relationship, two relationships to one table, N:M
bridge) and A-DB-5 (each integrity violation, no data in messages).
"""

import warnings

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from sklink import Database, Relationship
from sklink.exceptions import IntegrityError, SchemaError, SklinkWarning
from sklink.expressions import parse
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import (  # noqa: PLC2701
    SHOP_OPTIONS,
    SHOP_TIME_COLUMNS,
    assert_features_equal,
    assert_no_table_copies,
    export_tables,
    make_shop_tables,
)

OPTIONS = {**SHOP_OPTIONS, "time_columns": SHOP_TIME_COLUMNS}
KEYS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 3])
CUTOFFS = np.array(
    ["2020-07-01", "2020-04-01", "2020-09-10"] * 3, dtype="datetime64[ns]"
)


# ------------------------------------------------------------------- A-DB-1
def _as_pandas(tables, tmp_path):
    pd = pytest.importorskip("pandas")
    return {name: pd.DataFrame(columns) for name, columns in tables.items()}


def _as_polars(tables, tmp_path):
    pl = pytest.importorskip("polars")
    return {
        name: pl.DataFrame(
            {c: v.tolist() if v.dtype.kind == "O" else v for c, v in columns.items()}
        )
        for name, columns in tables.items()
    }


def _as_pyarrow(tables, tmp_path):
    pa = pytest.importorskip("pyarrow")
    return {
        name: pa.table(
            {
                c: pa.array(v.tolist() if v.dtype.kind == "O" else v)
                for c, v in columns.items()
            }
        )
        for name, columns in tables.items()
    }


def _as_parquet(tables, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    arrow = _as_pyarrow(tables, tmp_path)
    for name, table in arrow.items():
        pq.write_table(table, tmp_path / f"{name}.parquet")
    return None


@pytest.mark.parametrize(
    "convert",
    [_as_pandas, _as_polars, _as_pyarrow, _as_parquet],
    ids=["pandas", "polars", "pyarrow", "parquet"],
)
def test_every_input_format_gives_the_same_schema_and_features(convert, tmp_path):
    """A-DB-1: pandas, Polars, PyArrow and Parquet equal plain NumPy columns.

    The shop holds integers, floats with missing values, nullable booleans,
    strings with missing values and datetimes with a missing value.
    """
    tables = make_shop_tables(with_time=True)
    reference = Database(tables, **OPTIONS)
    converted = convert(tables, tmp_path)
    if converted is None:
        other = Database.from_parquet_dir(tmp_path, schema=reference.schema.to_json())
    else:
        other = Database(converted, **OPTIONS)
    assert other.schema == reference.schema
    for name in reference.table_names:
        assert other.n_rows(name) == reference.n_rows(name)

    X_static = KEYS.reshape(-1, 1)
    X_temporal = np.empty((len(KEYS), 2), dtype=object)
    X_temporal[:, 0], X_temporal[:, 1] = list(KEYS), list(CUTOFFS)
    for params, X in (({}, X_static), ({"time": 1, "windows": ["90d"]}, X_temporal)):
        expected = RelationalFeaturizer(
            reference, entity="customers", key=0, **params
        ).fit(X)
        actual = RelationalFeaturizer(other, entity="customers", key=0, **params).fit(X)
        np.testing.assert_array_equal(
            actual.get_feature_names_out(), expected.get_feature_names_out()
        )
        assert_features_equal(actual.transform(X), expected.transform(X))


def test_parquet_backed_fingerprint_depends_on_the_files(tmp_path):
    """DB-13: a Parquet-backed database is identified by its files."""
    pytest.importorskip("pyarrow.parquet")
    tables = make_shop_tables()
    _as_parquet(tables, tmp_path)
    schema = Database(tables, **SHOP_OPTIONS).schema
    first = Database.from_parquet_dir(tmp_path, schema=schema)
    second = Database.from_parquet_dir(tmp_path, schema=schema)
    assert first.fingerprint == second.fingerprint
    assert first is not second
    in_memory = Database(tables, **SHOP_OPTIONS)
    assert in_memory.fingerprint != Database(tables, **SHOP_OPTIONS).fingerprint


# ------------------------------------------------------------------- A-DB-2
def test_grid_search_with_two_jobs_never_copies_tables(shop_db):
    """A-DB-2, DB-14: ``GridSearchCV(n_jobs=2)`` clones without copying tables.

    joblib's default process backend (loky) must pickle the database to send
    it to the workers: there a copy per worker is expected and unavoidable.
    The threading backend shares memory, so any copy would come from
    ``clone``; the counter wraps ``Database`` construction and unpickling.
    """
    X = np.tile(np.arange(1, 9), 3).reshape(-1, 1)
    y = np.tile([0, 1, 1, 0, 1, 0, 0, 1], 3)
    pipeline = make_pipeline(
        RelationalFeaturizer(shop_db, entity="customers", key=0),
        SimpleImputer(keep_empty_features=True),
        DecisionTreeClassifier(max_depth=2, random_state=0),
    )
    search = GridSearchCV(
        pipeline,
        {"relationalfeaturizer__max_relationship_depth": [1, 2]},
        cv=3,
        n_jobs=2,
    )
    with joblib.parallel_config(backend="threading"), assert_no_table_copies():
        search.fit(X, y)
        best = clone(search.best_estimator_)
    assert search.best_estimator_[0].database is shop_db
    assert best[0].database is shop_db
    assert search.predict(X).shape == (len(X),)


def test_database_survives_params_and_reprs(shop_db):
    """DB-15, DB-16: hashable by identity, one-line repr without data."""
    featurizer = RelationalFeaturizer(shop_db, entity="customers")
    assert featurizer.get_params()["database"] is shop_db
    assert clone(featurizer).set_params(database=shop_db).database is shop_db
    text = repr(shop_db)
    assert "\n" not in text
    assert text.startswith("Database(4 tables: customers=8, orders=12")
    assert "retail" not in text
    assert "Database(4 tables" in repr(featurizer)
    assert "Database(4 tables" in featurizer._repr_html_()
    assert {shop_db: 1}[shop_db] == 1
    assert shop_db != Database(make_shop_tables(), **SHOP_OPTIONS)


# ------------------------------------------------------------------- A-DB-4
def complex_tables():
    return {
        "customers": {
            "region": np.array(["N", "N", "S", "S"], dtype=object),
            "customer_no": np.array([1, 2, 1, 2]),
            "tier": np.array(["gold", "basic", "gold", None], dtype=object),
        },
        "orders": {
            "order_id": np.arange(1, 8),
            "bill_region": np.array(["N", "N", "S", "N", "S", None, "S"], dtype=object),
            "bill_no": np.array([1, 1, 1, 2, 2, 1, 1]),
            "ship_region": np.array(["N", "S", "S", "N", "N", "N", "S"], dtype=object),
            "ship_no": np.array([1, 1, 1, 1, 2, 2, 1]),
            "parent_order_id": np.array([None, 1, None, None, 3, 3, 5], dtype=object),
            "amount": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        },
        "order_tags": {
            "order_id": np.array([1, 1, 2, 3, 5, 5, 7]),
            "tag_id": np.array([1, 2, 1, 3, 2, 3, 1]),
        },
        "tags": {
            "tag_id": np.array([1, 2, 3]),
            "label": np.array(["gift", "rush", "fragile"], dtype=object),
        },
    }


BILLING = "orders.bill_region+bill_no->customers"


def complex_db():
    return Database(
        complex_tables(),
        primary_keys={
            "customers": ["region", "customer_no"],
            "orders": "order_id",
            "order_tags": ["order_id", "tag_id"],
            "tags": "tag_id",
        },
        relationships=[
            (
                ("orders.bill_region", "orders.bill_no"),
                ("customers.region", "customers.customer_no"),
            ),
            Relationship(
                ("orders.ship_region", "orders.ship_no"),
                ("customers.region", "customers.customer_no"),
                name="shipping",
            ),
            ("orders.parent_order_id", "orders.order_id"),
            ("order_tags.order_id", "orders.order_id"),
            ("order_tags.tag_id", "tags.tag_id"),
        ],
    )


def test_complex_schema_builds_and_featurizes_without_ambiguity(oracle, expected):
    """A-DB-4: composite key, self-relationship, two relationships between the
    same tables and an N:M bridge with a composite key of foreign keys."""
    db = complex_db()
    assert [r.key for r in db.schema.relationships] == [
        BILLING,
        "shipping",
        "orders.parent_order_id->orders",
        "order_tags.order_id->orders",
        "order_tags.tag_id->tags",
    ]
    keys = [("N", 1), ("N", 2), ("S", 1), ("S", 2), ("N", 1)]
    X = np.empty((len(keys), 2), dtype=object)
    X[:, 0], X[:, 1] = [k[0] for k in keys], [k[1] for k in keys]
    featurizer = RelationalFeaturizer(
        db, entity="customers", key=[0, 1], max_relationship_depth=3
    ).fit(X)
    names = featurizer.get_feature_names_out().tolist()
    assert len(set(names)) == len(names)
    for name in (
        f"count(<{BILLING}>)",
        "count(<shipping>)",
        f"sum(<{BILLING}>.<orders.parent_order_id->orders:to_many>.amount)",
        "mean(<shipping>.<orders.parent_order_id->orders:to_one>.amount)",
        f"mode(<{BILLING}>.order_tags.tags.label)",
        "count(<shipping>.order_tags.tags[label == 'gift'])",
    ):
        assert name in names
    for expression, name in zip(featurizer.expressions_, names, strict=True):
        assert parse(name, db.schema, entity="customers") == expression

    out = featurizer.transform(X)
    naive = oracle(export_tables(db), db.schema)
    for j, expression in enumerate(featurizer.expressions_):
        categories = (
            featurizer.categories_[expression.name]
            if featurizer.categorical_features_[j]
            else None
        )
        np.testing.assert_allclose(
            out[:, j],
            expected(naive.evaluate(expression, "customers", keys), categories),
            rtol=1e-9,
            equal_nan=True,
            err_msg=expression.name,
        )


def test_with_tables_keeps_the_timezone_of_unchanged_tables():
    """DB-07: replacing one table of a timezone-aware database keeps the other
    tables aware instead of mixing aware and naive time columns."""
    pd = pytest.importorskip("pandas")
    dates = pd.to_datetime(["2020-01-01", "2020-02-01"])
    customers = pd.DataFrame(
        {"cid": [1, 2], "joined": dates.tz_localize("Europe/Madrid")}
    )
    orders = pd.DataFrame(
        {"oid": [1, 2], "cid": [1, 2], "at": dates.tz_localize("UTC")}
    )
    db = Database(
        {"c": customers, "o": orders},
        primary_keys={"c": "cid", "o": "oid"},
        relationships=[("o.cid", "c.cid")],
        time_columns={"c": "joined", "o": "at"},
    )
    replaced = db.with_tables(o=orders.assign(oid=[3, 4]))
    assert replaced.schema == db.schema
    assert replaced.fingerprint != db.fingerprint


def test_wide_composite_keys_match_every_row():
    """DB-03: a composite key whose vocabularies multiply beyond 64 bits (600
    values in each of 7 columns) still links every child row to its parent."""
    n = 600
    key = {f"k{i}": np.roll(np.arange(n), i) for i in range(7)}
    db = Database(
        {"p": dict(key), "c": {"cid": np.arange(n), **key}},
        primary_keys={"p": list(key), "c": "cid"},
        relationships=[([f"c.{k}" for k in key], [f"p.{k}" for k in key])],
    )
    count = parse("count(c)", db.schema, entity="p")
    featurizer = RelationalFeaturizer(
        db, entity="p", key=list(range(7)), include=["count(c)"], passthrough=False
    )
    X = np.column_stack(list(key.values()))
    out = featurizer.fit_transform(X)
    assert featurizer.expressions_ == (count,)
    np.testing.assert_array_equal(out[:, 0], np.ones(n))


def test_ambiguous_segment_must_name_the_relationship():
    """A-DB-4, EXP-10: a table name alone is refused when two paths lead there."""
    db = complex_db()
    with pytest.raises(SchemaError, match="write the segment as <relationship>"):
        parse("count(orders)", db.schema, entity="customers")


# ------------------------------------------------------------------- A-DB-5
SECRET_INT = 734_591
SECRET_TEXT = "SECRET-VALUE-42"


def _base():
    return {
        "parents": {
            "pid": np.array([SECRET_INT, 2, 3]),
            "label": np.array([SECRET_TEXT, "b", "c"], dtype=object),
        },
        "children": {
            "cid": np.array([10, 11, 12]),
            "pid": np.array([SECRET_INT, 2, 2]),
            "when": np.array(["2020-01-01"] * 3, dtype="datetime64[ns]"),
        },
    }


KEYS_OK = {"parents": "pid", "children": "cid"}
REL_OK = [("children.pid", "parents.pid")]


def _with(table, column, values):
    tables = _base()
    tables[table][column] = values
    return tables


def _mixed_timezones():
    pd = pytest.importorskip("pandas")
    tables = _base()
    aware = pd.DataFrame(tables["children"])
    aware["when"] = aware["when"].dt.tz_localize("UTC")
    parents = dict(tables["parents"])
    parents["joined"] = np.array(["2020-01-01"] * 3, dtype="datetime64[ns]")
    return (
        {"parents": parents, "children": aware},
        {"time_columns": {"children": "when", "parents": "joined"}},
    )


BROKEN = {
    "duplicate primary key": (
        lambda: (_with("parents", "pid", np.array([SECRET_INT, SECRET_INT, 3])), {}),
        IntegrityError,
        ["parents", "pid", "duplicated"],
    ),
    "null primary key": (
        lambda: (
            _with("parents", "pid", np.array([SECRET_INT, None, 3], dtype=object)),
            {},
        ),
        IntegrityError,
        ["parents", "pid", "null"],
    ),
    "incompatible key types": (
        lambda: (
            _with(
                "children",
                "pid",
                np.array([SECRET_TEXT, "2", "2"], dtype=object),
            ),
            {},
        ),
        IntegrityError,
        ["children.pid->parents", "incompatible"],
    ),
    "orphan rows": (
        lambda: (_with("children", "pid", np.array([SECRET_INT, 2, 999_999])), {}),
        IntegrityError,
        ["children.pid->parents", "1 rows", "orphans='ignore'"],
    ),
    "orphan string key extending a parent key": (
        lambda: (
            {
                "parents": {"pid": np.array(["ab", "cd"])},
                "children": {
                    "cid": np.array([10, 11]),
                    "pid": np.array(["ab" + SECRET_TEXT, "cd"]),
                },
            },
            {},
        ),
        IntegrityError,
        ["children.pid->parents", "1 rows"],
    ),
    "unknown table in a relationship": (
        lambda: (_base(), {"relationships": [("ghosts.pid", "parents.pid")]}),
        SchemaError,
        ["ghosts"],
    ),
    "unknown column in a relationship": (
        lambda: (_base(), {"relationships": [("children.ghost", "parents.pid")]}),
        SchemaError,
        ["children", "ghost"],
    ),
    "relationship to a column that is not the key": (
        lambda: (_base(), {"relationships": [("children.pid", "parents.label")]}),
        SchemaError,
        ["parents", "primary key"],
    ),
    "relationship to a table without key": (
        lambda: (
            _base(),
            {"primary_keys": {"parents": None, "children": "cid"}},
        ),
        SchemaError,
        ["parents", "no primary key"],
    ),
    "table without primary_keys entry": (
        lambda: (_base(), {"primary_keys": {"children": "cid"}}),
        SchemaError,
        ["parents", "primary_keys"],
    ),
    "unknown primary key column": (
        lambda: (_base(), {"primary_keys": {"parents": "ghost", "children": "cid"}}),
        SchemaError,
        ["parents", "ghost"],
    ),
    "time column that is not a date": (
        lambda: (_base(), {"time_columns": {"parents": "label"}}),
        SchemaError,
        ["label", "datetime"],
    ),
    "unknown time column": (
        lambda: (_base(), {"time_columns": {"children": "ghost"}}),
        SchemaError,
        ["children.ghost"],
    ),
    "mixed timezones": (_mixed_timezones, SchemaError, ["timezone"]),
    "names differing only in case": (
        lambda: (_with("children", "PID", np.array([1, 2, 3])), {}),
        SchemaError,
        ["children", "pid", "PID", "case"],
    ),
    "column of mixed types": (
        lambda: (
            _with("children", "extra", np.array([1, SECRET_TEXT, 3.5], dtype=object)),
            {},
        ),
        SchemaError,
        ["extra", "mixes"],
    ),
    "columns of different lengths": (
        lambda: (_with("children", "extra", np.array([1.0, 2.0])), {}),
        SchemaError,
        ["children", "lengths"],
    ),
    "unknown semantic type": (
        lambda: (_base(), {"column_types": {"parents": {"label": "colour"}}}),
        SchemaError,
        ["parents.label", "colour"],
    ),
}


@pytest.mark.parametrize("case", list(BROKEN), ids=list(BROKEN))
def test_each_integrity_violation_raises_without_data_values(case):
    """A-DB-5: exception type, standard base class, named objects, no values."""
    build, error, mentions = BROKEN[case]
    tables, overrides = build()
    options = {"primary_keys": KEYS_OK, "relationships": REL_OK, **overrides}
    with pytest.raises(error) as info:
        Database(tables, **options)
    assert isinstance(info.value, ValueError)
    message = str(info.value)
    for mention in mentions:
        assert mention in message
    assert str(SECRET_INT) not in message
    assert SECRET_TEXT not in message


def test_orphans_can_warn_or_be_ignored_without_data_values():
    """A-DB-5, DB-10: ``orphans="warn"`` warns once with counts, never values;
    null foreign keys are not orphans."""
    tables = _with(
        "children", "pid", np.array([SECRET_INT, 999_999, None], dtype=object)
    )
    with pytest.warns(SklinkWarning, match=r"children\.pid->parents.*1 rows") as record:
        Database(tables, primary_keys=KEYS_OK, relationships=REL_OK, orphans="warn")
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "999999" not in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Database(tables, primary_keys=KEYS_OK, relationships=REL_OK, orphans="ignore")
        Database(
            _with("children", "pid", np.array([SECRET_INT, None, 2], dtype=object)),
            primary_keys=KEYS_OK,
            relationships=REL_OK,
        )
