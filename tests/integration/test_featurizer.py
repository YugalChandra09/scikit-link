"""RelationalFeaturizer: leakage, equivalent inputs, optional time, duplicates.

A-FE-4 to A-FE-7, the column order of FE-05, flat mode (FE-13) and the error
table of spec 04.
"""

import warnings

import numpy as np
import pytest

from sklink import Database
from sklink.exceptions import SchemaError, UnknownEntityError
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import (  # noqa: PLC2701
    add_future_rows,
    add_unreachable_entities,
    assert_features_equal,
    export_tables,
    rebuild,
    time_values,
)

TRAIN = np.array([1, 2, 3, 5]).reshape(-1, 1)
TEST = np.array([4, 6, 7, 8]).reshape(-1, 1)


def temporal_X(keys, cutoff="2020-07-01"):
    X = np.empty((len(keys), 2), dtype=object)
    X[:, 0] = list(keys)
    X[:, 1] = list(np.array([cutoff] * len(keys), dtype="datetime64[ns]"))
    return X


def test_fit_on_train_ignores_rows_that_only_belong_to_test(shop_db):
    """A-FE-4: vocabularies come from training rows only (FE-02, FE-04)."""
    reference = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(TRAIN)
    expected = reference.transform(TEST)

    # Test entity 7 gets orders with a channel never seen in training, and new
    # entities with their own rows are added.
    tables = export_tables(shop_db)
    orders = tables["orders"]
    extra = {
        "order_id": [900, 901, 902],
        "customer_id": [7, 7, 8],
        "channel": ["fax", "fax", "fax"],
        "amount": [1.0, 2.0, 3.0],
        "express": [True, False, True],
        "discount": [np.nan] * 3,
    }
    for column, values in extra.items():
        orders[column] = np.concatenate([orders[column].astype(object), values])
    for column in ("amount", "discount", "order_id", "customer_id"):
        orders[column] = orders[column].astype(np.float64)
    grown, _ = add_unreachable_entities(rebuild(shop_db, tables), "customers")

    other = RelationalFeaturizer(grown, entity="customers", key=0).fit(TRAIN)
    assert other.categories_.keys() == reference.categories_.keys()
    for name, labels in reference.categories_.items():
        np.testing.assert_array_equal(other.categories_[name], labels)
    np.testing.assert_array_equal(
        other.get_feature_names_out(), reference.get_feature_names_out()
    )
    assert not any("fax" in n for n in other.get_feature_names_out())
    changed = other.transform(TEST)
    names = list(reference.get_feature_names_out())
    unchanged = [j for j, n in enumerate(names) if "orders" not in n]
    assert_features_equal(changed[:, unchanged], expected[:, unchanged])
    # The test rows themselves are evaluated, with the vocabulary of fit.
    count = names.index("count(orders)")
    assert changed[2, count] == expected[2, count] + 2


def test_pandas_polars_and_positional_ndarray_give_the_same_matrix(shop_db):
    """A-FE-5, DATA-08: same matrix for every input type; after a fit on a
    DataFrame, an ndarray with the same columns is resolved by position."""
    keys = np.array([1, 2, 3, 4, 5, 6, 7, 8, 2])
    reference = RelationalFeaturizer(shop_db, entity="customers", key=0)
    expected = reference.fit_transform(keys.reshape(-1, 1))
    frames = []
    for library in ("pandas", "polars"):
        module = pytest.importorskip(library)
        frames.append(module.DataFrame({"customer_id": keys}))
    for frame in frames:
        by_name = RelationalFeaturizer(shop_db, entity="customers")
        assert_features_equal(by_name.fit_transform(frame), expected)
        np.testing.assert_array_equal(by_name.feature_names_in_, ["customer_id"])
        with pytest.warns(UserWarning, match="X does not have valid feature names"):
            assert_features_equal(by_name.transform(keys.reshape(-1, 1)), expected)
        by_position = RelationalFeaturizer(shop_db, entity="customers", key=0)
        assert_features_equal(by_position.fit_transform(frame), expected)


def test_named_key_with_an_ndarray_explains_how_to_fix_it(shop_db):
    """A-FE-5, DATA-08: names need a DataFrame or integer positions."""
    featurizer = RelationalFeaturizer(shop_db, entity="customers", key="customer_id")
    with pytest.raises(ValueError, match="give the column position as an integer"):
        featurizer.fit(TRAIN)


def test_time_is_optional_and_only_filters_when_requested(temporal_db):
    """A-FE-6: static and temporal matrices differ; the temporal one ignores
    future rows; the static one warns nothing (TIME-02, TIME-05)."""
    keys = np.arange(1, 9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        static = RelationalFeaturizer(temporal_db, entity="customers", key=0)
        static_out = static.fit_transform(keys.reshape(-1, 1))
    assert not any("time_since" in n for n in static.get_feature_names_out())

    X = temporal_X(keys)
    temporal = RelationalFeaturizer(temporal_db, entity="customers", key=0, time=1)
    temporal_out = temporal.fit_transform(X)
    assert any("time_since" in n for n in temporal.get_feature_names_out())
    names_static = list(static.get_feature_names_out())
    names_temporal = list(temporal.get_feature_names_out())
    j_static = names_static.index("count(orders)")
    j_temporal = names_temporal.index("count(orders)")
    assert (temporal_out[:, j_temporal] < static_out[:, j_static]).any()

    after = time_values(temporal_db).max() + np.timedelta64(1, "D")
    future = add_future_rows(temporal_db, "customers", after=after)
    again = RelationalFeaturizer(future, entity="customers", key=0, time=1).fit(X)
    np.testing.assert_array_equal(again.get_feature_names_out(), names_temporal)
    assert_features_equal(again.transform(X), temporal_out)


def test_duplicates_are_kept_and_unknown_keys_follow_the_policy(shop_db):
    """A-FE-7, DATA-04, ENG-03: repeated rows stay repeated and in order;
    unknown keys give zero counts and missing means with ``"empty"``."""
    X = np.array([3, 1, 3, 3, 99, 1, 98]).reshape(-1, 1)
    featurizer = RelationalFeaturizer(
        shop_db, entity="customers", key=0, handle_unknown_entity="empty"
    ).fit(X)
    out = featurizer.transform(X)
    assert out.shape[0] == len(X)
    assert_features_equal(out[[0, 2, 3]], np.repeat(out[[0]], 3, axis=0))
    assert_features_equal(out[1], out[5])
    names = list(featurizer.get_feature_names_out())
    for unknown in (4, 6):
        assert out[unknown, names.index("count(orders)")] == 0
        assert out[unknown, names.index("exists(orders)")] == 0
        assert np.isnan(out[unknown, names.index("mean(orders.amount)")])
        assert np.isnan(out[unknown, names.index("segment")])
    single = featurizer.transform(np.array([[3], [99]]))
    assert_features_equal(single, out[[0, 4]])

    strict = RelationalFeaturizer(shop_db, entity="customers", key=0)
    with pytest.raises(UnknownEntityError, match="2 rows of X") as info:
        strict.fit(X)
    assert "99" not in str(info.value)
    strict.fit(TRAIN)
    with pytest.raises(UnknownEntityError, match="1 rows of X"):
        strict.transform(np.array([[1], [99]]))


def test_string_keys_longer_than_every_entity_key_are_unknown():
    """ENG-03: a key of X is never truncated to the width of the entity keys, so
    ``"abZZ"`` does not match the entity ``"ab"``."""
    db = Database(
        {
            "c": {"id": np.array(["ab", "cd"])},
            "o": {"oid": np.array([1, 2]), "cid": np.array(["ab", "cd"])},
        },
        primary_keys={"c": "id", "o": "oid"},
        relationships=[("o.cid", "c.id")],
    )
    X = np.array([["abZZ"], ["cd"]], dtype=object)
    with pytest.raises(UnknownEntityError, match="1 rows of X"):
        RelationalFeaturizer(db, entity="c", key=0, passthrough=False).fit(X)


def test_output_columns_follow_the_documented_order(shop_db):
    """FE-05, FE-03: X columns, entity attributes, then aggregates by depth and
    canonical name; two fits give the same catalog."""
    X = np.empty((8, 2), dtype=object)
    X[:, 0] = list(range(1, 9))
    X[:, 1] = list(np.linspace(0, 1, 8))
    featurizer = RelationalFeaturizer(
        shop_db, entity="customers", key=0, conditional=True
    ).fit(X)
    expressions = featurizer.expressions_
    names = [e.name for e in expressions]
    assert names[0] == "x1"
    assert names[1:4] == ["age", "segment", "vip"]
    depths = [e.path.depth for e in expressions[1:]]
    assert depths == sorted(depths)
    for depth in set(depths):
        group = [e.name for e in expressions[1:] if e.path.depth == depth]
        assert group == sorted(group)
    again = RelationalFeaturizer(
        shop_db, entity="customers", key=0, conditional=True
    ).fit(X)
    assert again.expressions_ == expressions
    assert_features_equal(featurizer.transform(X)[:, 0], X[:, 1].astype(float))


def test_flat_mode_returns_X_unchanged():
    """FE-13: with ``database=None`` the transformer is the identity on numbers."""
    X = np.random.default_rng(0).normal(size=(6, 3))
    X[0, 1] = np.nan
    featurizer = RelationalFeaturizer()
    assert_features_equal(featurizer.fit_transform(X), X)
    np.testing.assert_array_equal(
        featurizer.get_feature_names_out(), ["x0", "x1", "x2"]
    )


def test_feature_names_out_follow_input_features(shop_db):
    """SK-10: ``input_features`` name the passed-through columns of an unnamed
    ``X`` (as a Pipeline passes them) and must match ``feature_names_in_``."""
    flat = RelationalFeaturizer().fit(np.zeros((3, 2)))
    names = flat.get_feature_names_out(["a", "b"])
    np.testing.assert_array_equal(names, ["a", "b"])
    assert names.dtype == object
    X = np.array([[1, 0.5], [2, 1.5]])
    relational = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(X)
    names = relational.get_feature_names_out(["customer", "score"])
    assert names[0] == "score"
    np.testing.assert_array_equal(names[1:], relational.get_feature_names_out()[1:])
    with pytest.raises(ValueError, match="input_features should have length"):
        relational.get_feature_names_out(["customer"])
    relational.set_params(feature_names="safe")
    np.testing.assert_array_equal(
        relational.get_feature_names_out(["customer", "score"]),
        relational.get_feature_names_out(),
    )
    pd = pytest.importorskip("pandas")
    named = RelationalFeaturizer().fit(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    np.testing.assert_array_equal(named.get_feature_names_out(["a", "b"]), ["a", "b"])
    with pytest.raises(ValueError, match="not equal to feature_names_in_"):
        named.get_feature_names_out(["b", "a"])


ERRORS = {
    "windows without time": (
        {"windows": ["30d"]},
        TRAIN,
        ValueError,
        "windows need temporal mode",
    ),
    "catalog larger than max_features": (
        {"max_features": 3},
        TRAIN,
        ValueError,
        "more than max_features=3",
    ),
    "negative max_lookup_depth": (
        {"max_lookup_depth": -1},
        TRAIN,
        ValueError,
        "max_lookup_depth must be an integer >= 0",
    ),
    "fractional max_lookup_depth": (
        {"max_lookup_depth": 1.5},
        TRAIN,
        ValueError,
        "max_lookup_depth must be an integer >= 0",
    ),
    "empty catalog": (
        {"exclude": ["*"], "max_relationship_depth": 0},
        TRAIN,
        ValueError,
        "No feature can be generated",
    ),
}


@pytest.mark.parametrize("case", list(ERRORS), ids=list(ERRORS))
def test_featurizer_errors_name_the_problem(shop_db, case):
    """Spec 04 §5 (A-EXC-1): each invalid configuration raises the documented
    exception with a message that names the parameter or object."""
    params, X, error, message = ERRORS[case]
    featurizer = RelationalFeaturizer(shop_db, entity="customers", key=0)
    with pytest.raises(error, match=message):
        featurizer.set_params(**params).fit(X)


def test_conditional_aggregates_use_the_mean_and_sum_of_a_primitive_list(shop_db):
    """``conditional`` aggregates numeric columns over the rows of each
    category with ``mean`` and ``sum`` by default, and with only those of
    them that an explicit list of ``primitives`` names."""

    def conditional_primitives(primitives):
        featurizer = RelationalFeaturizer(
            shop_db, entity="customers", key=0, primitives=primitives
        ).fit(TRAIN)
        return {
            e.primitive
            for e in featurizer.expressions_
            if getattr(e, "where", ()) and e.column is not None
        }

    assert conditional_primitives("default") == {"mean", "sum"}
    assert conditional_primitives(["count", "sum", "max"]) == {"sum"}
    assert conditional_primitives(["count", "max"]) == set()


def test_max_lookup_depth_zero_is_the_catalog_without_lookups(shop_db):
    """``max_lookup_depth=0`` gives the features of earlier versions: the
    default catalog minus its lookup conditions and the aggregates of
    looked-up columns, with the same values. The lookups continue the two-hop
    paths to the products of the order lines."""

    def fitted(depth):
        featurizer = RelationalFeaturizer(
            shop_db, entity="customers", key=0, max_lookup_depth=depth
        )
        return featurizer, featurizer.fit_transform(TRAIN)

    def follows_a_lookup(expression):
        conditions = getattr(expression, "where", ())
        # A path longer than max_relationship_depth ends with the lookup.
        return expression.path.depth > 2 or any(c.lookup.hops for c in conditions)

    plain, without = fitted(0)
    default, with_lookups = fitted(1)
    lookups = np.array([follows_a_lookup(e) for e in default.expressions_])
    assert lookups.any()
    assert not any(follows_a_lookup(e) for e in plain.expressions_)
    pairs = list(zip(default.expressions_, lookups, strict=True))
    assert [e for e, lookup in pairs if not lookup] == list(plain.expressions_)
    np.testing.assert_array_equal(with_lookups[:, ~lookups], without)
    names = default.get_feature_names_out().tolist()
    assert "count(orders.order_items[products.category == 'toys'])" in names
    assert "mean(orders.order_items.products.price)" in names
    assert {e.path.depth for e, lookup in pairs if lookup} == {2, 3}


def test_transform_with_a_database_lacking_the_schema_raises(shop_db):
    """Spec 04 §5: a database without what ``schema_`` needs is a SchemaError."""
    featurizer = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(TRAIN)
    tables = export_tables(shop_db)
    del tables["orders"]["amount"]
    featurizer.set_params(database=rebuild(shop_db, tables))
    with pytest.raises(SchemaError, match=r"column orders\.amount"):
        featurizer.transform(TEST)


def test_window_strings_follow_the_duration_grammar(temporal_db):
    """FE-12: ``windows`` read durations like ``TemporalCutoffSplit`` does:
    ``"1W"`` is ``"7D"``, ``"30min"`` is ``"1800s"``, combinations add up, and
    a bare ``"m"`` (minutes or months?) is refused with a hint."""
    X = temporal_X([1, 2, 3, 5])

    def names(windows):
        featurizer = RelationalFeaturizer(
            temporal_db, entity="customers", key=0, time=1, windows=windows
        ).fit(X)
        return featurizer.get_feature_names_out().tolist(), featurizer.transform(X)

    week, week_out = names(["1W", "30min"])
    same, same_out = names(["7D", "1800s"])
    assert week == same
    assert_features_equal(week_out, same_out)
    assert "count(orders|7d)" in week
    assert "count(orders|30min)" in week
    assert names(["1D12h"])[0] == names(["36h"])[0]
    with pytest.raises(ValueError, match="'min' for minutes"):
        names(["30m"])
    with pytest.raises(ValueError, match="unknown unit 'M'"):
        names(["1M"])
    # Past what nanoseconds hold, on every numpy (before 2.4 it wrapped them).
    for far in ("110000D", "60000D60000D", np.timedelta64(110000, "D")):
        with pytest.raises(ValueError, match="about 292 years"):
            names([far])


@pytest.mark.parametrize("passthrough", [True, False])
def test_transform_checks_fitted_numeric_sample_type(shop_db, passthrough):
    """A fitted numeric sample column must remain convertible in either output mode."""
    model = RelationalFeaturizer(
        shop_db,
        entity="customers",
        key=0,
        include=["count(orders)"],
        passthrough=passthrough,
    ).fit(np.array([[1, 4], [2, 5]]))
    with pytest.raises(ValueError, match="was numeric during fit"):
        model.transform(np.array([[1, "invalid"]], dtype=object))
