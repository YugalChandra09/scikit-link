"""No leakage from the future, from other entities or into learned statistics.

A-ENG-4 (temporal), A-ENG-5 (inductive, reverse paths) and A-ENG-6
(``column_stats`` only reads rows reachable from the population).
"""

import numpy as np
import pytest

from sklink import Database
from sklink.engine import Population, Visibility, get_backend
from sklink.exceptions import LeakageWarning
from sklink.expressions import Path, enumerate_paths, make_hop, parse
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import (  # noqa: PLC2701
    add_future_rows,
    add_unreachable_entities,
    assert_features_equal,
    export_tables,
    rebuild,
    time_values,
)

KEYS = np.arange(1, 9)
RELATIONSHIP = "order_items.product_id->products"
CUTOFFS = np.array(
    ["2020-07-01", "2020-04-01", "2020-09-10", "2020-07-01"] * 2, dtype="datetime64[ns]"
)


def temporal_X(keys=KEYS, cutoffs=CUTOFFS):
    X = np.empty((len(keys), 2), dtype=object)
    X[:, 0] = list(keys)
    X[:, 1] = list(cutoffs)
    return X


def test_rows_after_every_cutoff_change_nothing_in_temporal_mode(temporal_db):
    """A-ENG-4: future rows are invisible with ``time=``, visible without it."""
    after = time_values(temporal_db).max() + np.timedelta64(1, "D")
    future = add_future_rows(temporal_db, "customers", after=after)
    X = temporal_X()

    def temporal(database):
        return RelationalFeaturizer(
            database, entity="customers", key=0, time=1, windows=["30d"]
        ).fit(X)

    reference = temporal(temporal_db)
    other = temporal(future)
    np.testing.assert_array_equal(
        other.get_feature_names_out(), reference.get_feature_names_out()
    )
    assert_features_equal(other.transform(X), reference.transform(X))

    X_static = KEYS.reshape(-1, 1)

    def static(database):
        return RelationalFeaturizer(database, entity="customers", key=0).fit(X_static)

    static_before = static(temporal_db)
    static_after = static(future)
    before = static_before.transform(X_static)
    after_rows = static_after.transform(X_static)
    assert before.shape != after_rows.shape or not np.allclose(
        before, after_rows, equal_nan=True
    )
    names = static_before.get_feature_names_out().tolist()
    j = names.index("count(orders)")
    assert (static_after.transform(X_static)[:, j] > before[:, j]).any()


def test_new_entities_do_not_change_existing_features(shop_db):
    """A-ENG-5: new entities and their rows never reach existing samples."""
    extended, new_keys = add_unreachable_entities(shop_db, "customers")
    X = KEYS.reshape(-1, 1)
    reference = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(X)
    other = RelationalFeaturizer(extended, entity="customers", key=0).fit(X)
    np.testing.assert_array_equal(
        other.get_feature_names_out(), reference.get_feature_names_out()
    )
    assert_features_equal(other.transform(X), reference.transform(X))
    # The new entities do have rows: the comparison is not vacuous.
    count = other.get_feature_names_out().tolist().index("count(orders)")
    assert other.transform(new_keys[0].reshape(-1, 1))[:, count].sum() > 0


def _reviews_db(extra_review=False):
    """Customers buy products; reviews of a product are written by customers.

    ``purchases -> products -> reviews`` leads from one customer to the reviews
    of other customers through the shared products table.
    """
    reviews = {
        "review_id": np.array([1, 2, 3]),
        "product_id": np.array([1, 2, 1]),
        "customer_id": np.array([1, 2, 2]),
        "stars": np.array([5.0, 3.0, 4.0]),
    }
    if extra_review:
        reviews = {
            "review_id": np.append(reviews["review_id"], 4),
            "product_id": np.append(reviews["product_id"], 1),
            "customer_id": np.append(reviews["customer_id"], 3),
            "stars": np.append(reviews["stars"], 1.0),
        }
    return Database(
        {
            "customers": {"customer_id": np.array([1, 2, 3])},
            "products": {"product_id": np.array([1, 2])},
            "purchases": {
                "purchase_id": np.array([1, 2, 3]),
                "customer_id": np.array([1, 1, 2]),
                "product_id": np.array([1, 2, 2]),
            },
            "reviews": reviews,
        },
        primary_keys={
            "customers": "customer_id",
            "products": "product_id",
            "purchases": "purchase_id",
            "reviews": "review_id",
        },
        relationships=[
            ("purchases.customer_id", "customers.customer_id"),
            ("purchases.product_id", "products.product_id"),
            ("reviews.product_id", "products.product_id"),
            ("reviews.customer_id", "customers.customer_id"),
        ],
    )


def test_reverse_paths_through_a_shared_table_are_blocked_by_default():
    """A-ENG-5, VIS-02: reviews written by other customers about a product a
    customer bought are invisible unless ``allow_reverse_paths=True``, which
    warns."""
    X = np.array([[1], [2]])
    before, after = _reviews_db(), _reviews_db(extra_review=True)

    # Three hops, so that the reverse path purchases.products.reviews fits.
    def default(database):
        return RelationalFeaturizer(
            database, entity="customers", key=0, max_relationship_depth=3
        ).fit(X)

    names = default(before).get_feature_names_out().tolist()
    assert "count(reviews)" in names
    assert not any("products.reviews" in n for n in names)
    assert_features_equal(default(after).transform(X), default(before).transform(X))

    def reverse(database):
        featurizer = RelationalFeaturizer(
            database,
            entity="customers",
            key=0,
            max_relationship_depth=3,
            allow_reverse_paths=True,
        )
        with pytest.warns(LeakageWarning, match="allow_reverse_paths"):
            return featurizer.fit(X)

    names = reverse(before).get_feature_names_out().tolist()
    j = names.index("count(purchases.products.reviews)")
    assert reverse(before).transform(X)[0, j] == 3
    assert reverse(after).transform(X)[0, j] == 4


def test_column_stats_only_read_rows_reachable_from_the_population(shop_db):
    """A-ENG-6: statistics of the training population ignore test-only rows."""
    tables = export_tables(shop_db)
    orders, items, products = (
        tables["orders"],
        tables["order_items"],
        tables["products"],
    )
    # Customer 7 (test only) gets an order with a new channel and a new product.
    for column, value in {
        "order_id": 500,
        "customer_id": 7,
        "channel": "fax",
        "amount": 1e9,
        "express": False,
        "discount": 1.0,
    }.items():
        orders[column] = np.append(orders[column].astype(object), value)
    for column in ("amount", "discount"):
        orders[column] = orders[column].astype(np.float64)
    for column, value in {
        "product_id": 6,
        "category": "garden",
        "price": 1e9,
    }.items():
        products[column] = np.append(products[column], value)
    for column, value in {
        "item_id": 500,
        "order_id": 500,
        "product_id": 6,
        "quantity": 1,
    }.items():
        items[column] = np.append(items[column], value)
    extended, _ = add_unreachable_entities(rebuild(shop_db, tables), "customers")

    train = np.array([1, 2, 3, 4, 5, 6])
    population = Population([train], np.zeros(len(train), dtype=bool))
    visibility = Visibility()
    paths = {
        p.last_table("customers") + str(p.depth): p
        for p in enumerate_paths(
            shop_db.schema, entity="customers", max_relationship_depth=3
        )
    }
    products = Path((make_hop(shop_db.schema, "order_items", RELATIONSHIP, "to_one"),))
    requests = [
        (paths["orders1"], "channel", "top_k", Path()),
        (paths["orders1"], "amount", "values", Path()),
        (paths["orders1"], "discount", "values", Path()),
        (paths["products3"], "category", "top_k", Path()),
        (paths["products3"], "price", "values", Path()),
        # The products the order lines look up, without a third hop.
        (paths["order_items2"], "category", "top_k", products),
        (paths["order_items2"], "price", "values", products),
    ]

    def stats(database):
        with get_backend("numpy").open(database) as session:
            resolved = session.resolve_population("customers", population, visibility)
            return [
                session.column_stats(
                    path, column, resolved, visibility, kind=kind, k=10, lookup=lookup
                )
                for path, column, kind, lookup in requests
            ]

    for before, after in zip(stats(shop_db), stats(extended), strict=True):
        np.testing.assert_array_equal(np.sort(after), np.sort(before))
    channels = stats(shop_db)[0].tolist()
    assert channels == ["web", "store", "phone"]  # by frequency, then label
    # A lookup reads what the longer path reads, as often.
    before = stats(shop_db)
    np.testing.assert_array_equal(before[5], before[3])
    np.testing.assert_array_equal(np.sort(before[6]), np.sort(before[4]))

    # The same statistics on the full population do see the new rows.
    everyone = Population([np.arange(1, 9)], np.zeros(8, dtype=bool))
    with get_backend("numpy").open(extended) as session:
        resolved = session.resolve_population("customers", everyone, visibility)
        labels = session.column_stats(
            paths["orders1"], "channel", resolved, visibility, kind="top_k", k=10
        )
    assert "fax" in labels.tolist()


def test_lookups_never_reach_other_entities_by_default():
    """VIS-02: a lookup only goes up to parent rows, never back to the entity
    table, whose other rows are other samples (the customer a gift was for),
    unless ``allow_reverse_paths=True``. Lookups start where
    ``max_relationship_depth`` stops."""
    database = Database(
        {
            "customers": {
                "customer_id": np.array([1, 2, 3]),
                "tier": np.array(["gold", "basic", "gold"], dtype=object),
            },
            "shops": {
                "shop_id": np.array([1, 2]),
                "kind": np.array(["mall", "street"], dtype=object),
            },
            "purchases": {
                "purchase_id": np.array([1, 2, 3]),
                "customer_id": np.array([1, 1, 2]),
                "gift_for": np.array([2, 3, 3]),
                "shop_id": np.array([1, 2, 2]),
            },
        },
        primary_keys={
            "customers": "customer_id",
            "shops": "shop_id",
            "purchases": "purchase_id",
        },
        relationships=[
            ("purchases.customer_id", "customers.customer_id"),
            ("purchases.gift_for", "customers.customer_id"),
            ("purchases.shop_id", "shops.shop_id"),
        ],
    )
    X = np.array([[1], [2], [3]])

    def names(**params):
        return (
            RelationalFeaturizer(database, entity="customers", key=0, **params)
            .fit(X)
            .get_feature_names_out()
            .tolist()
        )

    one_hop = names(max_relationship_depth=1)
    bought = "<purchases.customer_id->customers>"
    assert f"count({bought}[shops.kind == 'mall'])" in one_hop
    assert not any("tier ==" in n for n in one_hop)
    # Two hops reach the shops as a path, so no lookup repeats them.
    assert not any("[shops.kind" in n for n in names())
    with pytest.warns(LeakageWarning):
        reverse = names(max_relationship_depth=1, allow_reverse_paths=True)
    gift = f"count({bought}[<purchases.gift_for->customers>.tier == 'gold'])"
    assert gift in reverse


def test_cached_rows_of_one_entity_never_serve_another_entity():
    """LEAK-05, VIS-06: two entities whose samples land on the same row
    positions do not share cached rows; each is filtered by its own time column."""
    day = np.array(["2020-01-01", "2021-01-01"], dtype="datetime64[ns]")
    db = Database(
        {
            "a": {"aid": np.array([1, 2]), "t": day[[0, 0]], "x": np.array([1.0, 2])},
            "b": {"bid": np.array([1, 2]), "t": day[[1, 1]], "y": np.array([5.0, 6])},
        },
        primary_keys={"a": "aid", "b": "bid"},
        time_columns={"a": "t", "b": "t"},
    )
    X = temporal_X(keys=[1, 2], cutoffs=np.array(["2020-06-01"] * 2, "datetime64[ns]"))
    seen = RelationalFeaturizer(db, entity="a", key=0, time=1).fit_transform(X)
    assert not np.isnan(seen).any()
    future = RelationalFeaturizer(db, entity="b", key=0, time=1).fit_transform(X)
    assert np.isnan(future).all()


def test_cached_lookups_follow_each_visibility():
    """LEAK-05 for lookups: the parent rows a lookup reaches are cached and
    shared by every condition on it, but never between visibilities. A product
    launched at the cutoff is missing in temporal mode, visible with
    ``include_cutoff`` and in static mode, whatever the order of evaluation."""
    day = np.array(["2019-01-01", "2020-01-01", "2020-06-01"], dtype="datetime64[ns]")
    db = Database(
        {
            "customers": {"customer_id": np.array([1, 2]), "signup_at": day[[0, 0]]},
            "orders": {
                "order_id": np.array([1, 2, 3]),
                "customer_id": np.array([1, 1, 2]),
                "product_id": np.array([1, 2, 2]),
                "ordered_at": day[[1, 1, 1]],
            },
            "products": {
                "product_id": np.array([1, 2]),
                "category": np.array(["toys", "toys"], dtype=object),
                "launched_at": day[[0, 2]],
            },
        },
        primary_keys={
            "customers": "customer_id",
            "orders": "order_id",
            "products": "product_id",
        },
        relationships=[
            ("orders.customer_id", "customers.customer_id"),
            ("orders.product_id", "products.product_id"),
        ],
        time_columns={
            "customers": "signup_at",
            "orders": "ordered_at",
            "products": "launched_at",
        },
    )
    names = [
        "count(orders[products.category == 'toys'])",
        "count(orders[products.category is null])",
    ]
    expressions = [parse(n, db.schema, entity="customers") for n in names]
    population = Population(
        [np.array([1, 2])], np.zeros(2, dtype=bool), day[[2, 2]].view(np.int64)
    )
    expected = {
        Visibility(): [[2, 1], [0, 0]],
        Visibility(time=True): [[1, 0], [1, 1]],
        Visibility(time=True, include_cutoff=True): [[2, 1], [0, 0]],
    }
    order = [*expected, *reversed(expected)]
    with get_backend("numpy").open(db) as session:
        for visibility in order:
            resolved = session.resolve_population("customers", population, visibility)
            block = session.evaluate(expressions, resolved, visibility)
            got = [block.values[n].tolist() for n in names]
            assert got == expected[visibility], visibility


def test_window_start_is_exact_to_the_nanosecond():
    """VIS-07: ``cutoff - duration <= time`` holds at the exact boundary for
    durations whose nanoseconds a float cannot hold (999 days and 1 us)."""
    cutoff = np.datetime64("2020-07-01T00:00:00", "ns")
    window = np.timedelta64(999, "D") + np.timedelta64(1, "us")
    at_start = cutoff - window
    db = Database(
        {
            "c": {"cid": np.array([1])},
            "o": {
                "oid": np.array([1, 2]),
                "cid": np.array([1, 1]),
                "at": np.array([at_start, at_start - np.timedelta64(1, "ns")]),
            },
        },
        primary_keys={"c": "cid", "o": "oid"},
        relationships=[("o.cid", "c.cid")],
        time_columns={"o": "at"},
    )
    featurizer = RelationalFeaturizer(
        db, entity="c", key=0, time=1, windows=[window.astype(object)]
    )
    out = featurizer.fit_transform(temporal_X(keys=[1], cutoffs=[cutoff]))
    names = list(featurizer.get_feature_names_out())
    assert out[0, names.index("count(o)")] == 2
    assert out[0, names.index("count(o|86313600.000001s)")] == 1
