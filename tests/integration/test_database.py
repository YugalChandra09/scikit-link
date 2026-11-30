"""The Database: equivalent inputs, no copies, complex schemas, integrity errors.

A-DB-1 (input formats), A-DB-2 (no table copies in ``GridSearchCV``), A-DB-4
(composite keys, self-relationship, two relationships to one table, N:M
bridge), A-DB-5 (each integrity violation, no data in messages) and the read
API: ``Database.table`` and ``Database.describe(statistics=True)``.
"""

import pickle
import tracemalloc
import warnings
from collections import Counter

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

import sklink.database._columns
from sklink import Database, Relationship
from sklink.engine import Population, Visibility, get_backend
from sklink.exceptions import (
    IntegrityError,
    SchemaError,
    SklinkWarning,
    UnknownEntityError,
)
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


def test_a_parquet_table_is_read_one_column_at_a_time(tmp_path, monkeypatch):
    """A database read from Parquet holds the raw copy of one column (here;
    of a small group of columns by default) at a time and sorts its tables
    one column at a time, so that building it takes little more memory than
    it keeps. Reading whole tables, then sorting them all, took more than
    three times as much."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(0)
    n = 200_000
    columns = {f"x{i}": rng.normal(size=n) for i in range(8)}
    columns["id"] = rng.permutation(n)
    pq.write_table(pa.table(columns), tmp_path / "t.parquet")
    monkeypatch.setattr(sklink.database._columns, "_PARQUET_GROUP_BYTES", 8 * n)
    tracemalloc.start()
    try:
        database = Database({"t": tmp_path / "t.parquet"}, primary_keys={"t": "id"})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    stored = 9 * n * (8 + 1)  # float64 or int64 values and a missing mask
    assert peak < 2 * stored
    # Rows sorted by the key, every column with its own row.
    order = np.argsort(columns["id"])
    np.testing.assert_array_equal(
        database.table("t", output="numpy")["x0"], columns["x0"][order]
    )


def test_parquet_columns_stay_aligned_whatever_duckdb_is_set_to(tmp_path, monkeypatch):
    """The columns of a Parquet file are read by separate scans; they keep
    the file's row order even where the process told DuckDB not to keep it
    (as DuckDB advises for large loads), which scrambled them otherwise."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    duckdb = pytest.importorskip("duckdb")
    n = 400_000
    x = np.arange(n)
    table = pa.table({"x": x, "y": 2 * x, "z": x.astype(float)})
    pq.write_table(table, tmp_path / "t.parquet", row_group_size=4_000)
    # One column per scan, as on files larger than a group of columns.
    monkeypatch.setattr(sklink.database._columns, "_PARQUET_GROUP_BYTES", 8 * n)
    duckdb.execute("SET threads = 4")
    duckdb.execute("SET preserve_insertion_order = false")
    try:
        database = Database({"t": tmp_path / "t.parquet"}, primary_keys={"t": "x"})
    finally:
        duckdb.execute("RESET threads")
        duckdb.execute("RESET preserve_insertion_order")
    out = database.table("t", output="numpy")
    np.testing.assert_array_equal(out["y"], 2 * out["x"])
    np.testing.assert_array_equal(out["z"], out["x"])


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


def complex_db(tables=None, **options):
    return Database(
        complex_tables() if tables is None else tables,
        **options,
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


@pytest.mark.parametrize("repeat_parent_key", [False, True])
def test_simple_keys_preserve_row_positions_with_relaxed_validation(repeat_parent_key):
    """Shuffled, prefix-sharing keys and duplicates still find the first parent."""
    parents = {"key": ["b", "aa", "a"], "value": [3.0, 2.0, 1.0]}
    if repeat_parent_key:
        parents["key"].append("aa")
        parents["value"].append(22.0)
    db = Database(
        {"p": parents, "events": {"id": [3, 2, 1], "owner": ["a", "aa", "a"]}},
        primary_keys={"p": "key", "events": "id"},
        relationships=[("events.owner", "p.key")],
        validate="schema",
    )
    query = np.array(["aa", "a", "aaa", "aa", "b"])[:, None]
    feature = RelationalFeaturizer(
        db,
        entity="p",
        key=0,
        handle_unknown_entity="empty",
        include=["value", "count(events)"],
        passthrough=False,
    )
    result = feature.fit_transform(query)
    by_name = dict(zip(feature.get_feature_names_out(), result.T, strict=True))
    np.testing.assert_array_equal(by_name["value"], [2.0, 1.0, np.nan, 2.0, 3.0])
    np.testing.assert_array_equal(by_name["count(events)"], [1, 2, 0, 1, 0])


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
    "datetime outside the nanosecond range": (
        lambda: (
            _with(
                "children",
                "when",
                np.array(["2020-01-01", "9999-12-31", "2020-01-02"], "datetime64[D]"),
            ),
            {},
        ),
        SchemaError,
        ["'when'", "nanosecond range", "missing values"],
    ),
    "integers beyond float64 precision": (
        lambda: (_with("children", "extra", np.array([1, 2**53 + 1, 3])), {}),
        SchemaError,
        ["children.extra", "2**53", "'id' or 'categorical'", "'numeric'"],
    ),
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


# ------------------------------------------------------------- read API
def _round_trip_numpy():
    table = {
        "id": np.array([3, 1, 2, 4]),
        "amount": np.array([1.5, np.nan, 2.0, 0.5], dtype=np.float32),
        "qty": np.array([7, 8, 9, 10], dtype=np.int16),
        "flag": np.array([True, None, False, True], dtype=object),
        "label": np.array(["a", None, "c", "a"], dtype=object),
        "at": np.array(
            ["2020-01-01T10:00", "NaT", "2020-03-01", "2021-05-05"],
            dtype="datetime64[us]",
        ),
    }
    order = np.argsort(table["id"])
    return table, {name: values[order] for name, values in table.items()}


def _round_trip_pandas():
    pd = pytest.importorskip("pandas")
    at = pd.to_datetime(
        ["2020-01-01 10:00", None, "2020-03-01", "2021-05-05"], format="ISO8601"
    )
    frame = pd.DataFrame(
        {
            "id": [3, 1, 2, 4],
            "amount": np.array([1.5, np.nan, 2.0, 0.5], dtype=np.float32),
            "qty": np.array([7, 8, 9, 10], dtype=np.int16),
            "flag": [True, False, False, True],
            "label": ["a", None, "c", "a"],
            "at": at.as_unit("us").tz_localize("Europe/Madrid"),
        }
    )
    return frame, frame.sort_values("id").reset_index(drop=True)


def _round_trip_polars():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {
            "id": [3, 1, 2, 4],
            "amount": pl.Series([1.5, None, 2.0, 0.5], dtype=pl.Float32),
            "qty": pl.Series([7, None, 9, 10], dtype=pl.Int16),
            "flag": [True, None, False, True],
            "label": ["a", None, "c", "a"],
            "at": pl.Series(
                ["2020-01-01 10:00", None, "2020-03-01 00:00", "2021-05-05 00:00"]
            )
            .str.to_datetime(time_unit="us")
            .dt.replace_time_zone("Europe/Madrid"),
            "day": pl.Series(
                ["2020-01-01", "2020-01-02", None, "2020-01-04"]
            ).str.to_date(),
        }
    )
    return frame, frame.sort("id")


def _round_trip_pyarrow():
    pa = pytest.importorskip("pyarrow")
    at = np.array(
        ["2020-01-01T10:00", "NaT", "2020-03-01", "2021-05-05"], dtype="datetime64[us]"
    )
    missing = np.isnat(at)
    table = pa.table(
        {
            "id": pa.array([3, 1, 2, 4]),
            "amount": pa.array([1.5, None, 2.0, 0.5], type=pa.float32()),
            "qty": pa.array([7, None, 9, 10], type=pa.int16()),
            "flag": pa.array([True, None, False, True]),
            "label": pa.array(["a", None, "c", "a"]),
            "at": pa.array(
                at, mask=missing, type=pa.timestamp("us", tz="Europe/Madrid")
            ),
            "day": pa.array(
                np.array(["2020-01-01", "2020-01-02", "NaT", "2020-01-04"], "M8[D]"),
                mask=np.array([False, False, True, False]),
            ),
        }
    )
    return table, table.sort_by("id")


def _assert_numpy_equal(actual, expected):
    assert list(actual) == list(expected)
    for name, values in expected.items():
        assert actual[name].dtype == values.dtype, name
        np.testing.assert_array_equal(actual[name], values, err_msg=name)


def _assert_pandas_equal(actual, expected):
    import pandas.testing

    pandas.testing.assert_frame_equal(actual, expected)


def _assert_polars_equal(actual, expected):
    import polars.testing

    polars.testing.assert_frame_equal(actual, expected)


def _assert_pyarrow_equal(actual, expected):
    assert actual.schema == expected.schema
    assert actual.equals(expected)


@pytest.mark.parametrize(
    ("output", "make", "check"),
    [
        ("numpy", _round_trip_numpy, _assert_numpy_equal),
        ("pandas", _round_trip_pandas, _assert_pandas_equal),
        ("polars", _round_trip_polars, _assert_polars_equal),
        ("pyarrow", _round_trip_pyarrow, _assert_pyarrow_equal),
    ],
    ids=["numpy", "pandas", "polars", "pyarrow"],
)
def test_table_gives_back_the_input_in_canonical_order(output, make, check):
    """``table`` returns the columns in order with their types, missing values
    and timezone, the rows sorted by primary key, in the requested format."""
    given, expected = make()
    db = Database(
        {"t": given, "c": {"cid": np.array([1, 2]), "tid": np.array([1, 3])}},
        primary_keys={"t": "id", "c": "cid"},
        relationships=[("c.tid", "t.id")],
    )
    check(db.table("t", output=output), expected)


@pytest.mark.parametrize("output", ["numpy", "polars", "pyarrow"])
def test_numeric_categoricals_keep_their_labels_in_every_output(output):
    """DB-05: a pandas ``Categorical`` of numbers stays categorical in the schema
    and comes back as numbers, with its missing value, in every format."""
    pd = pytest.importorskip("pandas")
    if output != "numpy":
        pytest.importorskip(output)
    frame = pd.DataFrame({"id": [3, 1, 2], "size": pd.Categorical([20, 10, None])})
    db = Database({"t": frame}, primary_keys={"t": "id"})
    assert db.schema.table("t").column("size").semantic_type == "categorical"
    table = db.table("t", output=output)
    column = table["size"]
    to_list = {"numpy": "tolist", "polars": "to_list", "pyarrow": "to_pylist"}
    values = getattr(column, to_list[output])()
    assert values == [10, None, 20]
    assert all(isinstance(v, int) for v in values if v is not None)


@pytest.mark.parametrize("integer_parent", [True, False])
@pytest.mark.parametrize("composite", [False, True])
def test_mixed_numeric_keys_only_join_mathematically_equal_values(
    integer_parent, composite
):
    """Queries and foreign keys must not resolve to a neighboring entity by rounding."""
    integer = np.array([-(2**63), -(2**53) - 1, 7, 8, 2**53 + 1, 2**53 + 4, 2**63 - 1])
    floating = np.array(
        [
            -float(2**63),
            -float(2**53),
            7.0,
            8.75,
            float(2**53),
            float(2**53 + 4),
            float(2**63),
        ]
    )
    keys, probes = (integer, floating) if integer_parent else (floating, integer)
    # An independent oracle uses Python scalars, whose mixed numeric equality
    # does not promote both operands to float64.
    owners = {key: i for i, key in enumerate(keys.tolist())}
    positions = [owners.get(key) for key in probes.tolist()]
    parents = {
        "key": keys,
        "site": np.ones(len(keys), dtype=int),
        "value": np.arange(len(keys), dtype=float),
    }
    children = {
        "id": np.arange(len(probes)),
        "fk": probes,
        "site": np.ones(len(probes), dtype=int),
    }
    pkey = ["site", "key"] if composite else ["key"]
    foreign = ["site", "fk"] if composite else ["fk"]
    options = dict(
        primary_keys={"p": pkey, "c": "id"},
        relationships=[([f"c.{k}" for k in foreign], [f"p.{k}" for k in pkey])],
    )
    tables = {"p": parents, "c": children}
    with pytest.raises(IntegrityError, match="4 rows"):
        Database(tables, **options)
    db = Database(tables, **options, orphans="ignore")
    pd = pytest.importorskip("pandas")
    query = pd.DataFrame({"key": probes, "site": np.ones(len(probes), dtype=int)})[pkey]
    feature = RelationalFeaturizer(
        db, entity="p", key=pkey, include=["value", "count(c)"], passthrough=False
    )
    with pytest.raises(UnknownEntityError, match="4 rows"):
        feature.fit(query)
    feature.set_params(handle_unknown_entity="empty")
    matrix = feature.fit_transform(query)
    by_name = dict(zip(feature.get_feature_names_out(), matrix.T, strict=True))
    np.testing.assert_array_equal(
        by_name["value"], [np.nan if i is None else i for i in positions]
    )
    np.testing.assert_array_equal(
        by_name["count(c)"], [0 if i is None else 1 for i in positions]
    )
    # Query the parent storage itself to catch a misplaced child even when
    # looking up the mixed-type query above would return an empty entity.
    native = query.assign(key=keys)
    np.testing.assert_array_equal(
        feature.transform(native)[
            :, list(feature.get_feature_names_out()).index("count(c)")
        ],
        [positions.count(i) for i in range(len(keys))],
    )


def test_large_integers_need_a_declared_type():
    """DB-05, API-08: an integer column beyond 2**53 is refused when inferred
    numeric (float64 would round it); declared "id" or "categorical" it stays
    exact, declared "numeric" it is rounded as documented."""
    big = np.array([2**60 + 1, 3, -(2**53) - 1])
    tables = {"t": {"id": np.array([1, 2, 3]), "big": big}}
    with pytest.raises(SchemaError, match=r"t\.big") as info:
        Database(tables, primary_keys={"t": "id"})
    assert str(2**60 + 1) not in str(info.value)
    for exact in ("id", "categorical"):
        db = Database(
            tables, primary_keys={"t": "id"}, column_types={"t": {"big": exact}}
        )
        assert db.table("t", output="numpy")["big"].tolist() == big.tolist()
    rounded = Database(
        tables, primary_keys={"t": "id"}, column_types={"t": {"big": "numeric"}}
    )
    values = rounded.table("t", output="numpy")["big"]
    assert values.dtype == np.int64
    assert values.tolist() == big.astype(np.float64).astype(np.int64).tolist()


@pytest.mark.parametrize("output", ["numpy", "pandas"])
def test_changing_a_returned_table_leaves_the_database_unchanged(output):
    """DB-12: ``table`` never returns a view into the storage."""
    if output == "pandas":
        pytest.importorskip("pandas")
    db = complex_db()
    fingerprint = db.fingerprint
    before = {
        name: {c: v.copy() for c, v in db.table(name, output="numpy").items()}
        for name in db.table_names
    }
    features = RelationalFeaturizer(db, entity="tags", key=0).fit_transform(
        np.array([[1], [2], [3]])
    )
    for name in db.table_names:
        returned = db.table(name, output=output)
        for column in list(returned):
            if output == "numpy":
                returned[column][:] = returned[column][::-1].copy()
            else:
                returned.loc[:, column] = returned[column].iloc[::-1].to_numpy()
    for name in db.table_names:
        _assert_numpy_equal(db.table(name, output="numpy"), before[name])
    assert db.fingerprint == fingerprint
    assert_features_equal(
        RelationalFeaturizer(db, entity="tags", key=0).fit_transform(
            np.array([[1], [2], [3]])
        ),
        features,
    )


def test_table_rejects_unknown_names_and_outputs():
    db = complex_db()
    with pytest.raises(SchemaError, match="missing"):
        db.table("missing")
    with pytest.raises(ValueError, match="output must be one of"):
        db.table("orders", output="excel")


def _brute_force_fan_out(tables, rel):
    """Fan-out of a relationship counted row by row from the input tables."""

    def key(table, columns, i):
        return tuple(tables[table][c][i] for c in columns)

    n_parents = len(tables[rel.parent_table][rel.parent_columns[0]])
    n_children = len(tables[rel.child_table][rel.child_columns[0]])
    parents = [key(rel.parent_table, rel.parent_columns, i) for i in range(n_parents)]
    counts = dict.fromkeys(parents, 0)
    orphans = 0
    for i in range(n_children):
        fk = key(rel.child_table, rel.child_columns, i)
        if any(v is None for v in fk):
            continue
        if fk in counts:
            counts[fk] += 1
        else:
            orphans += 1
    per_parent = list(counts.values())
    histogram = sorted(Counter(per_parent).items())
    return {
        "min": min(per_parent),
        "max": max(per_parent),
        "mean": sum(per_parent) / len(per_parent),
        "n_parents_without_children": per_parent.count(0),
        "n_orphans": orphans,
        "children_per_parent": [list(pair) for pair in histogram],
    }


def _shuffled(tables, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, columns in tables.items():
        order = rng.permutation(len(next(iter(columns.values()))))
        out[name] = {c: v[order] for c, v in columns.items()}
    return out


def test_describe_statistics_match_a_brute_force_count():
    """``describe(statistics=True)`` counts children per parent from the key
    indexes, with composite keys, null components, orphans and a
    self-relationship, whatever the physical row order."""
    tables = complex_tables()
    # An orphan on a composite key and one on the self-relationship.
    tables["orders"]["ship_no"] = np.array([1, 1, 1, 9, 2, 2, 1])
    tables["orders"]["parent_order_id"] = np.array(
        [None, 1, None, 42, 3, 3, 5], dtype=object
    )
    db = complex_db(tables, orphans="ignore")
    description = db.describe(statistics=True)
    assert all("statistics" not in r for r in db.describe()["relationships"])
    assert [
        {k: v for k, v in r.items() if k != "statistics"}
        for r in description["relationships"]
    ] == db.describe()["relationships"]
    for rel, entry in zip(
        db.schema.relationships, description["relationships"], strict=True
    ):
        assert entry["statistics"] == _brute_force_fan_out(tables, rel), rel.key
    orphans = {
        r["name"]: r["statistics"]["n_orphans"] for r in description["relationships"]
    }
    assert orphans["shipping"] == 1
    assert orphans["orders.parent_order_id->orders"] == 1

    shuffled = complex_db(_shuffled(tables, seed=0), orphans="ignore")
    assert shuffled.describe(statistics=True) == description
    for name in db.table_names:
        _assert_numpy_equal(
            shuffled.table(name, output="numpy"), db.table(name, output="numpy")
        )


def test_describe_statistics_cap_the_histogram_of_heavy_tails():
    """Parent ``i`` has ``i`` children: 40 distinct counts are folded into 31
    exact pairs and a last ``>= 31`` pair."""
    n = 40
    db = Database(
        {
            "p": {"pid": np.arange(n)},
            "c": {
                "cid": np.arange(n * (n - 1) // 2),
                "pid": np.repeat(np.arange(n), np.arange(n)),
            },
        },
        primary_keys={"p": "pid", "c": "cid"},
        relationships=[("c.pid", "p.pid")],
    )
    stats = db.describe(statistics=True)["relationships"][0]["statistics"]
    histogram = stats["children_per_parent"]
    assert len(histogram) == 32
    assert histogram[:31] == [[k, 1] for k in range(31)]
    assert histogram[-1] == [31, n - 31]
    assert histogram[-1][0] < stats["max"] == n - 1
    assert stats["mean"] == pytest.approx((n - 1) / 2)


def test_stored_arrays_are_read_only_and_inputs_stay_writable():
    """The arrays a database stores are shared with every model, session and
    cache entry, so they are read-only, before and after pickling; the caller's
    arrays and the tables read back stay writable."""
    tables = make_shop_tables()
    database = Database(tables, **SHOP_OPTIONS)
    # No public API reaches the stored arrays: ``table`` returns copies.
    columns = [c for t in database._storage.values() for c in t.values()]
    # Pickling is checked per column: a pickled database loads as the live one.
    for column in columns + pickle.loads(pickle.dumps(columns)):
        arrays = [column.values, column.missing, column.categories]  # noqa: PD011
        assert not any(a.flags.writeable for a in arrays if a is not None)
    assert all(v.flags.writeable for v in tables["orders"].values())
    assert all(
        v.flags.writeable for v in database.table("orders", output="numpy").values()
    )


@pytest.mark.parametrize("backend", ["numpy", "pandas", "polars"])
def test_imported_integer_keys_preserve_neighbors_and_reject_overflow(backend):
    """Check storage, mixed object scalars, relaxed validation and public queries."""
    big = 2**53 + 1

    def table(keys, kind):
        values = list(range(len(keys)))
        if backend == "pandas":
            pd = pytest.importorskip("pandas")
            return pd.DataFrame({"id": pd.Series(keys, dtype=kind), "value": values})
        if backend == "polars":
            pl = pytest.importorskip("polars")
            return pl.DataFrame(
                {
                    "id": pl.Series(
                        keys, dtype=pl.Object if kind == "object" else pl.UInt64
                    ),
                    "value": values,
                }
            )
        return {"id": np.array(keys, dtype=kind), "value": values}

    for keys in ([big, big + 1, 1], [big, big + 1, 1.0]):
        db = Database({"p": table(keys, "object")}, primary_keys={"p": "id"})
        assert db.table("p", output="numpy")["id"].tolist() == [1, big, big + 1]
        feature = RelationalFeaturizer(
            db,
            entity="p",
            key=0,
            include=["value"],
            handle_unknown_entity="empty",
            passthrough=False,
        )
        # This lookup needs both exact object import and exact int/float
        # matching: the representable neighbor must stay unknown.
        np.testing.assert_array_equal(
            feature.fit_transform(np.array([[float(big - 1)], [float(big + 1)]]))[:, 0],
            [np.nan, 1],
        )
        query = np.array([big + 1, big - 1, big], dtype=object)[:, None]
        np.testing.assert_array_equal(
            feature.fit_transform(query)[:, 0], [1, np.nan, 0]
        )
        with pytest.raises(SchemaError, match="key column") as info:
            feature.transform(np.array([[2**64 - 1]], dtype=np.uint64))
        assert str(2**64 - 1) not in str(info.value)
    for kind, keys in (
        ("uint64", [2**64 - 1]),
        ("object", [np.uint64(2**64 - 1)]),
        ("object", [-(2**63) - 1]),
        ("object", [big, 0.25]),
    ):
        with pytest.raises(SchemaError, match="id") as info:
            Database(
                {"p": table(keys, kind)}, primary_keys={"p": "id"}, validate="none"
            )
        assert str(keys[0]) not in str(info.value)


def test_python_sequences_keep_key_scalars_before_numpy_promotes_them():
    """A float in the table or a second input column cannot round a Python key."""
    big = 2**53 + 1
    db = Database(
        {"p": {"id": [big - 1, big, 1.0], "value": [3, 7, 9]}}, primary_keys={"p": "id"}
    )
    feature = RelationalFeaturizer(
        db, entity="p", key=0, include=["value"], passthrough=False
    )
    np.testing.assert_array_equal(
        feature.fit_transform([[big, 0.5], [big - 1, 1.5]])[:, 0], [7, 3]
    )


def test_free_text_feeds_no_feature_unless_declared_categorical(tmp_path):
    """Long, nearly all distinct strings (reviews) are inferred as text and feed
    no feature, with missing values that conditions can read; repeated long
    labels, the few long labels of a small table and declared categories, also
    through Parquet and ``with_tables``, stay categorical."""
    pd = pytest.importorskip("pandas")
    n = 200
    rng = np.random.default_rng(0)
    words = np.array(["good", "bad", "fast", "slow", "broken", "lovely", "again"])
    body = np.array(
        [" ".join(rng.choice(words, 8)) + f" order {i}" for i in range(n)],
        dtype=object,
    )
    product = np.array(
        [f"Waterproof hiking boots, model {i % 4} for long trails" for i in range(n)],
        dtype=object,
    )
    tables = {
        "customers": {"customer_id": np.arange(10)},
        "reviews": pd.DataFrame(
            {
                "review_id": np.arange(n),
                "customer_id": np.arange(n) % 10,
                "body": body,
                "product": product,
                "note": pd.Categorical(body),
            }
        ),
    }
    options = {
        "primary_keys": {"customers": "customer_id", "reviews": "review_id"},
        "relationships": [("reviews.customer_id", "customers.customer_id")],
    }

    def types(db):
        table = db.schema.table("reviews")
        return {c: table.column(c).semantic_type for c in ("body", "product", "note")}

    db = Database(tables, **options)
    assert types(db) == {
        "body": "text",
        "product": "categorical",
        "note": "categorical",
    }
    names = RelationalFeaturizer(db, entity="customers", key=0)
    names = names.fit(np.arange(10)[:, None])
    names = names.get_feature_names_out().tolist()
    assert any("product" in name for name in names)
    assert not any("body" in name for name in names)
    assert db.table("reviews", output="numpy")["body"].tolist() == body.tolist()

    declared = Database(
        tables, **options, column_types={"reviews": {"body": "categorical"}}
    )
    assert types(declared)["body"] == "categorical"
    assert types(declared.with_tables(customers=tables["customers"]))["body"] == (
        "categorical"
    )
    assert types(db.with_tables(customers=tables["customers"])) == types(db)

    # Fewer than 100 distinct values stay labels, such as the long names of a
    # few shipping methods that many orders reach.
    short = {**tables, "reviews": tables["reviews"].head(20)}
    assert types(Database(short, **options))["body"] == "categorical"

    with_missing = tables["reviews"].assign(
        body=pd.array([None, *body[1:]], dtype="string")
    )
    db_missing = Database({**tables, "reviews": with_missing}, **options)
    assert types(db_missing)["body"] == "text"
    count = parse(f"count(reviews[body == {body[1]!r}])", db.schema, entity="customers")
    population = Population([np.arange(10)], np.zeros(10, dtype=bool))
    with get_backend().open(db_missing) as session:
        resolved = session.resolve_population("customers", population, Visibility())
        block = session.evaluate([count], resolved, Visibility())
    (values,) = block.values.values()  # noqa: PD011
    assert values.tolist() == [0, 1] + [0] * 8

    pytest.importorskip("pyarrow")
    path = tmp_path / "reviews.parquet"
    tables["reviews"].to_parquet(path)
    assert types(Database({**tables, "reviews": path}, **options)) == types(db)
