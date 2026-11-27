"""A-ENG-1 and A-EXP-2: the engine and the featurizer agree with a naive oracle.

The oracle (``tests/conftest.py``) follows relationships one row at a time in
plain Python; it shares no code with the vectorized engine. Every default
primitive, the optional ones (``median``, ``quantile``, ``entropy``,
``proportion``) and every condition operator are compared on small databases
with the edge cases of PRIM-04 to PRIM-06: entities without children,
all-missing columns, mode ties, a single row for ``std``, duplicated and unknown
keys, composite keys, a three-hop path through a dimension and temporal mode
with windows.
"""

import numpy as np
import pytest

from sklink import Database
from sklink.engine import Population, Visibility, get_backend
from sklink.expressions import parse
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import export_tables, make_shop_tables  # noqa: PLC2701

DEFAULT_PRIMITIVES = {
    "count",
    "exists",
    "sum",
    "mean",
    "min",
    "max",
    "std",
    "nunique",
    "mode",
    "proportion",
    "any",
    "all",
}
# Every customer, a duplicated one and a key that is not in the table.
KEYS = [1, 2, 3, 4, 5, 6, 7, 8, 3, 3, 99]


def object_X(*columns):
    X = np.empty((len(columns[0]), len(columns)), dtype=object)
    for j, column in enumerate(columns):
        X[:, j] = list(column)
    return X


def assert_matches_oracle(featurizer, X, keys, cutoffs, oracle, expected):
    out = featurizer.transform(X)
    assert out.shape == (len(keys), len(featurizer.expressions_))
    for j, expression in enumerate(featurizer.expressions_):
        values = oracle.evaluate(expression, featurizer.entity, keys, cutoffs)
        categories = (
            featurizer.categories_[expression.name]
            if featurizer.categorical_features_[j]
            else None
        )
        np.testing.assert_allclose(
            out[:, j],
            expected(values, categories),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
            err_msg=expression.name,
        )


def test_default_featurizer_matches_oracle_static(shop_db, oracle, expected):
    """A-ENG-1: every default expression, static mode, duplicated and unknown keys."""
    featurizer = RelationalFeaturizer(
        shop_db,
        entity="customers",
        key=0,
        max_relationship_depth=3,
        handle_unknown_entity="empty",
    )
    X = np.array(KEYS).reshape(-1, 1)
    featurizer.fit(X)

    primitives = {getattr(e, "primitive", None) for e in featurizer.expressions_}
    assert primitives >= DEFAULT_PRIMITIVES
    names = list(featurizer.get_feature_names_out())
    # Three hops, the last one through the products dimension.
    assert "mean(orders.order_items.products.price)" in names
    assert "count(orders[channel == 'web'])" in names
    assert not any("time_since" in n for n in names)
    assert_matches_oracle(
        featurizer,
        X,
        [(k,) for k in KEYS],
        None,
        oracle(export_tables(shop_db), shop_db.schema),
        expected,
    )


def test_default_featurizer_matches_oracle_temporal(temporal_db, oracle, expected):
    """A-ENG-1: temporal mode with windows, ``time_since_*`` and row visibility.

    Cutoffs differ per sample, the same customer appears with two cutoffs, one
    cutoff equals the date of an order (strictly before is visible), one
    customer signs up after most cutoffs and one order has no date.
    """
    keys = [*KEYS, 1, 8]
    cutoffs = np.array(
        [
            "2020-07-01",
            "2020-07-01",
            "2020-04-01",
            "2020-07-01",
            "2020-12-31",
            "2020-07-01",
            "2020-07-01",
            "2020-07-01",
            "2020-09-10",
            "2020-07-01",
            "2020-07-01",
            "2020-03-01",
            "2021-06-01",
        ],
        dtype="datetime64[ns]",
    )
    X = object_X(keys, cutoffs)
    featurizer = RelationalFeaturizer(
        temporal_db,
        entity="customers",
        key=0,
        time=1,
        windows=["30d", "90d"],
        max_relationship_depth=3,
        handle_unknown_entity="empty",
    ).fit(X)

    names = list(featurizer.get_feature_names_out())
    primitives = {getattr(e, "primitive", None) for e in featurizer.expressions_}
    assert primitives >= DEFAULT_PRIMITIVES | {"time_since_last", "time_since_first"}
    assert "mean(orders.amount|30d)" in names
    assert "count(orders.order_items|90d)" in names
    assert_matches_oracle(
        featurizer,
        X,
        [(k,) for k in keys],
        list(cutoffs),
        oracle(export_tables(temporal_db), temporal_db.schema),
        expected,
    )


def test_featurizer_matches_oracle_with_composite_keys(oracle, expected):
    """A-ENG-1: composite primary and foreign keys, a null key component."""
    tables = {
        "accounts": {
            "bank": np.array(["A", "A", "B", "B"], dtype=object),
            "number": np.array([1, 2, 1, 3]),
            "tier": np.array(["gold", "basic", "basic", None], dtype=object),
        },
        "transfers": {
            "transfer_id": np.arange(7),
            "bank": np.array(["A", "A", "B", "A", "B", None, "B"], dtype=object),
            "number": np.array([1, 1, 1, 2, 1, 2, 1]),
            "amount": np.array([1.0, 2.0, 4.0, 8.0, np.nan, 3.0, 5.0]),
            "kind": np.array(
                ["in", "out", "in", "in", "out", "in", None], dtype=object
            ),
        },
    }
    db = Database(
        tables,
        primary_keys={"accounts": ["bank", "number"], "transfers": "transfer_id"},
        relationships=[
            (
                ("transfers.bank", "transfers.number"),
                ("accounts.bank", "accounts.number"),
            )
        ],
    )
    keys = [("A", 1), ("B", 1), ("A", 2), ("B", 3), ("A", 1), ("B", 2)]
    X = object_X([k[0] for k in keys], [k[1] for k in keys])
    featurizer = RelationalFeaturizer(
        db, entity="accounts", key=[0, 1], handle_unknown_entity="empty"
    ).fit(X)

    assert "mean(transfers.amount)" in featurizer.get_feature_names_out()
    assert_matches_oracle(
        featurizer, X, keys, None, oracle(export_tables(db), db.schema), expected
    )


ENGINE_EXPRESSIONS = [
    "median(orders.amount)",
    "median(orders.order_items.quantity)",
    "quantile(orders.amount, q=0.9)",
    "quantile(orders.order_items.quantity, q=0.25)",
    "quantile(orders.order_items.products.price, q=1.0)",
    "entropy(orders.channel)",
    "entropy(orders.order_items.products.category)",
    "proportion(orders[channel == 'web'])",
    "proportion(orders[amount > 5.0])",
    "count(orders[channel == 'store'])",
    "count(orders[channel != 'web'])",
    "count(orders[channel in ('phone', 'store')])",
    "sum(orders.amount[amount < 7.5])",
    "sum(orders.amount[amount <= 7.5])",
    "count(orders[amount > 7.5])",
    "count(orders[amount >= 7.5])",
    "count(orders[amount == 7.5])",
    "count(orders[amount != 7.5])",
    "count(orders[amount in (3.0, 100.0)])",
    "count(orders[amount is null])",
    "count(orders[channel is not null])",
    "count(orders[express is null])",
    "mean(orders.amount[express == true])",
    "mean(orders.amount[channel == 'web' & express == false])",
    "count(orders.order_items[product_id == 3])",
    "count(orders.order_items[product_id in (1, 5)])",
    "sum(orders.order_items.quantity[quantity >= 2])",
    "mode(orders.order_items.products.category[price < 10.0])",
    "mean(orders.discount)",
    "max(orders.discount[discount is null])",
    "proportion(orders.order_items.products[category == 'books'])",
    "nunique(orders.order_items.products.category)",
]


@pytest.mark.parametrize("temporal", [False, True], ids=["static", "temporal"])
def test_engine_conditions_and_optional_primitives_match_oracle(
    temporal_db, oracle, expected, temporal
):
    """A-ENG-1: optional primitives and every condition operator, via the engine.

    The same database is evaluated in static mode (time columns are plain
    datetime attributes, VIS-05) and in temporal mode. Datetime conditions and
    windows are included.
    """
    names = [
        *ENGINE_EXPRESSIONS,
        "count(orders[ordered_at >= datetime('2020-05-01T00:00:00')])",
        "count(orders[ordered_at < datetime('2020-04-01T00:00:00')])",
    ]
    if temporal:
        names += [
            "median(orders.amount|90d)",
            "proportion(orders[channel == 'web']|90d)",
            "time_since_last(orders.order_items.added_at)",
        ]
    expressions = [parse(n, temporal_db.schema, entity="customers") for n in names]
    keys = [*KEYS, 1]
    cutoffs = None
    if temporal:
        cutoffs = np.array(
            ["2020-07-01"] * len(KEYS) + ["2020-02-15"], dtype="datetime64[ns]"
        )
    population = Population(
        [np.array(keys)],
        np.zeros(len(keys), dtype=bool),
        None if cutoffs is None else cutoffs.view(np.int64),
    )
    visibility = Visibility(time=temporal)
    with get_backend("numpy").open(temporal_db) as session:
        resolved = session.resolve_population("customers", population, visibility)
        block = session.evaluate(expressions, resolved, visibility)

    naive = oracle(export_tables(temporal_db), temporal_db.schema)
    for expression in expressions:
        values = naive.evaluate(
            expression,
            "customers",
            [(k,) for k in keys],
            None if cutoffs is None else list(cutoffs),
        )
        actual = block.values[expression.name]
        # Categorical results are codes into the database's labels.
        expect = expected(values, block.categories.get(expression.name))
        np.testing.assert_allclose(
            actual, expect, rtol=1e-9, atol=0, equal_nan=True, err_msg=expression.name
        )
        np.testing.assert_array_equal(
            block.masks[expression.name], np.isnan(expect), err_msg=expression.name
        )


def test_oracle_sees_the_documented_edge_cases(shop_db):
    """The shop fixture really contains the edge cases the oracle tests rely on."""
    tables = make_shop_tables()
    orders = tables["orders"]
    with_orders = set(orders["customer_id"].tolist())
    assert {7, 8}.isdisjoint(with_orders)
    assert np.isnan(orders["amount"][orders["customer_id"] == 4]).all()
    assert np.isnan(orders["discount"]).all()
    assert (orders["customer_id"] == 2).sum() == 1
    channels = orders["channel"][orders["customer_id"] == 3].tolist()
    assert sorted(channels) == ["store", "web"]
    assert shop_db.n_rows("customers") == 8
