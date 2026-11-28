"""TransformedTablesEstimator: scikit-learn transformers on tables, without leakage.

The transformers must learn from the rows that the training samples reach and
from nothing else (LEAK-01): the statistics of a fitted ``StandardScaler`` are
compared with those computed directly from the tables, for a child table, for
a table reached only through a many-to-one lookup, through a composite key
next to orphan rows and missing keys, with and without reverse paths and, in
temporal mode, with each sample's cutoff. The scaled values are what the
estimator then reads, a text column that no relational model can use carries
the signal once it is embedded, the transformers tune in a search, and a
model rebound to new data transforms it with what it learned, without fitting
again. The tests that select columns by position also run without pandas and
Polars, where the transformers receive NumPy arrays.

The contract checks (relational and scikit-learn) run in tests/contract.
"""

import contextlib

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from sklink import Database, rebind
from sklink.compose import TransformedTablesEstimator
from sklink.datasets import make_relational_classification
from sklink.exceptions import LeakageWarning, SchemaError
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import aggregate_importances
from sklink.tree import RelationalDecisionTreeClassifier

RELATIONAL = {"entity": "customers", "key": 0}


def scaler(columns):
    return ColumnTransformer(
        [("scaled", StandardScaler(), columns)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def keys_of(X):
    return np.asarray(X)[:, 0].astype(np.int64)


def scaler_at(database, table, column):
    """Scale ``column`` of ``table``, selected by position.

    The transformer receives the columns that are not keys, ids, the time
    column or excluded, in the order of the table: a position also selects
    from the NumPy array it gets without pandas and Polars.
    """
    info = database.schema.table(table)
    inputs = [
        c.name
        for c in info.columns
        if c.semantic_type != "id"
        and c.name != info.time_column
        and c.name not in info.excluded
    ]
    return ColumnTransformer(
        [("scaled", StandardScaler(), [inputs.index(column)])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


@pytest.fixture(scope="module")
def shop():
    database, X, y = make_relational_classification(
        120, signal="child_numeric", output="numpy", random_state=0
    )
    return database, *train_test_split(X, y, test_size=0.5, random_state=0)


def test_transformers_learn_only_from_the_rows_the_training_samples_reach(shop):
    """LEAK-01: the scaler of orders sees the orders of the training customers,
    and the scaler of products the products their order lines point to, never
    those of the test customers alone; every row is then transformed."""
    pytest.importorskip("pandas")
    database, X_train, X_test, y_train, _ = shop
    # A few training customers, so that their order lines miss some products.
    X_train, y_train = X_train[:6], y_train[:6]
    model = TransformedTablesEstimator(
        RelationalFeaturizer(database, **RELATIONAL, max_relationship_depth=1),
        transformers=[("orders", scaler(["amount"])), ("products", scaler(["price"]))],
    ).fit(X_train, y_train)
    orders = database.table("orders", output="numpy")
    items = database.table("order_items", output="numpy")
    products = database.table("products", output="numpy")
    reached = np.isin(orders["customer_id"], keys_of(X_train))
    scaled = model.transformers_["orders"].named_transformers_["scaled"]
    np.testing.assert_allclose(scaled.mean_, [orders["amount"][reached].mean()])
    np.testing.assert_allclose(scaled.scale_, [orders["amount"][reached].std()])
    assert not np.isclose(scaled.mean_[0], orders["amount"].mean())
    lines = np.isin(items["order_id"], orders["order_id"][reached])
    seen = np.isin(products["product_id"], items["product_id"][lines])
    assert not seen.all()
    prices = model.transformers_["products"].named_transformers_["scaled"]
    np.testing.assert_allclose(prices.mean_, [products["price"][seen].mean()])
    # Every row is transformed, those of the test customers included, and the
    # featurizer aggregates the scaled values.
    expected = (orders["amount"] - scaled.mean_[0]) / scaled.scale_[0]
    derived = model.estimator_.database.table("orders", output="numpy")
    # The tables without a transformer, and the keys, are shared, not copied.
    shared = model.estimator_.database._storage
    original = database._storage
    for table, column in [("customers", "customer_id"), ("order_items", "quantity")]:
        assert shared[table][column] is original[table][column]
    assert shared["orders"]["order_id"] is original["orders"]["order_id"]
    np.testing.assert_allclose(derived["amount"], expected)
    out = model.transform(X_test)
    names = list(model.get_feature_names_out())
    column = out[:, names.index("max(orders.amount)")]
    test_orders = np.isin(orders["customer_id"], keys_of(X_test))
    assert np.nanmax(column) == pytest.approx(expected[test_orders].max())


def visits_database(n=40, seed=0):
    """Customers, their visits keyed by (store, visit_no), and purchases.

    A purchase points to its visit through the composite key and to a
    product shared by every customer. Some purchases point to no visit: an
    unknown key (an orphan) or a missing store.
    """
    rng = np.random.default_rng(seed)
    n_visits = 3 * n
    visit_customer = rng.integers(0, n, n_visits)
    store = rng.integers(0, 3, n_visits)
    visit_no = np.arange(n_visits)
    n_purchases = 4 * n_visits
    visit = rng.integers(0, n_visits, n_purchases)
    purchase_store = store[visit].astype(float)
    purchase_visit = visit_no[visit].copy()
    purchase_visit[:5] = n_visits + np.arange(5)  # orphans
    purchase_store[5:10] = np.nan  # missing keys
    database = Database(
        {
            "customers": {"customer_id": np.arange(n)},
            "visits": {
                "store": store,
                "visit_no": visit_no,
                "customer_id": visit_customer,
            },
            "purchases": {
                "purchase_id": np.arange(n_purchases),
                "store": purchase_store,
                "visit_no": purchase_visit,
                "product_id": rng.integers(0, 30, n_purchases),
                "amount": rng.gamma(2.0, 10.0, n_purchases) + visit_customer[visit],
            },
            "products": {
                "product_id": np.arange(30),
                "price": rng.gamma(2.0, 5.0, 30),
            },
        },
        primary_keys={
            "customers": "customer_id",
            "visits": ["store", "visit_no"],
            "purchases": "purchase_id",
            "products": "product_id",
        },
        relationships=[
            ("visits.customer_id", "customers.customer_id"),
            (
                ("purchases.store", "purchases.visit_no"),
                ("visits.store", "visits.visit_no"),
            ),
            ("purchases.product_id", "products.product_id"),
        ],
        orphans="ignore",
    )
    return database, np.arange(n).reshape(-1, 1)


@pytest.mark.parametrize("allow_reverse_paths", [False, True])
def test_composite_keys_orphans_and_reverse_paths(allow_reverse_paths):
    """LEAK-01 through a composite key: a purchase counts only if it belongs
    to a visit of a training customer, never when its key is unknown or
    missing. Reverse paths change nothing here: the only way from a product
    to the purchases of other customers walks straight back along the
    relationship just followed, which no relational estimator does."""
    database, X = visits_database()
    X_train = X[: len(X) // 2]
    model = TransformedTablesEstimator(
        RelationalFeaturizer(
            database,
            **RELATIONAL,
            max_relationship_depth=2,
            allow_reverse_paths=allow_reverse_paths,
        ),
        transformers=[("purchases", StandardScaler()), ("products", StandardScaler())],
    )
    with (
        pytest.warns(LeakageWarning)
        if allow_reverse_paths
        else contextlib.nullcontext()
    ):
        model.fit(X_train)
    visits = database.table("visits", output="numpy")
    purchases = database.table("purchases", output="numpy")
    products = database.table("products", output="numpy")
    trained = visits["customer_id"] < len(X_train)
    pairs = set(zip(visits["store"][trained], visits["visit_no"][trained], strict=True))
    reached = np.array(
        [
            (s, v) in pairs
            for s, v in zip(purchases["store"], purchases["visit_no"], strict=True)
        ]
    )
    # Key columns with a missing value come back as objects, None missing.
    known = np.array([store is not None for store in purchases["store"]])
    linked = np.isin(purchases["visit_no"], visits["visit_no"]) & known
    assert reached.sum() < linked.sum() < len(reached)
    fitted = model.transformers_["purchases"]
    assert fitted.n_samples_seen_ == reached.sum()
    np.testing.assert_allclose(fitted.mean_, [purchases["amount"][reached].mean()])
    assert not np.isclose(fitted.mean_[0], purchases["amount"][linked].mean())
    seen = np.isin(products["product_id"], purchases["product_id"][reached])
    np.testing.assert_allclose(
        model.transformers_["products"].mean_, [products["price"][seen].mean()]
    )
    # Every purchase is transformed, orphans and missing keys included.
    derived = model.estimator_.database.table("purchases", output="numpy")
    np.testing.assert_allclose(
        derived["amount"], (purchases["amount"] - fitted.mean_[0]) / fitted.scale_[0]
    )


def test_temporal_transformers_skip_rows_after_the_cutoffs():
    """LEAK-01 with time: an order counts for the scaler only if some training
    sample sees it, that is, it happened before that sample's cutoff."""
    pytest.importorskip("pandas")
    database, X, y = make_relational_classification(
        120, with_time=True, n_cutoffs=2, output="pandas", random_state=0
    )
    model = TransformedTablesEstimator(
        RelationalDecisionTreeClassifier(
            database,
            entity="customers",
            key="customer_id",
            time="cutoff",
            max_depth=2,
            random_state=0,
        ),
        transformers=[("orders", scaler(["amount"]))],
    ).fit(X, y)
    orders = database.table("orders", output="numpy")
    latest = X.groupby("customer_id")["cutoff"].max()
    cutoff = latest.reindex(orders["customer_id"]).to_numpy()
    visible = orders["created_at"] < cutoff
    assert 0 < visible.sum() < len(visible)
    fitted = model.transformers_["orders"].named_transformers_["scaled"]
    np.testing.assert_allclose(fitted.mean_, [orders["amount"][visible].mean()])


def text_database(n=240, seed=0):
    """Customers whose label shows only in the words of their reviews.

    The comments are free text (declared ``"text"``), which no relational
    model reads as a feature: only an embedding makes the words usable.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    customer = np.repeat(np.arange(n), 6)
    filler = np.array(["order", "box", "item", "week", "store", "price", "size"])
    words = np.where(y[customer][:, None] == 1, "broken", "great")
    comments = [
        " ".join([*rng.choice(filler, 4), w if rng.random() < 0.7 else "fine"])
        for w in words[:, 0]
    ]
    database = Database(
        {
            "customers": {"customer_id": np.arange(n)},
            "reviews": {
                "review_id": np.arange(len(customer)),
                "customer_id": customer,
                "comment": np.asarray(comments, dtype=object),
            },
        },
        primary_keys={"customers": "customer_id", "reviews": "review_id"},
        relationships=[("reviews.customer_id", "customers.customer_id")],
        column_types={"reviews": {"comment": "text"}},
    )
    return database, np.arange(n).reshape(-1, 1), y


def test_an_embedded_text_column_carries_the_signal():
    """E2E: TF-IDF on a text column, which relational models ignore, gives the
    tree the words; the transformer's parameters tune in a grid search."""
    pytest.importorskip("pandas")
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    database, X, y = text_database()
    tree = RelationalDecisionTreeClassifier(
        database, **RELATIONAL, max_depth=3, random_state=0
    )
    embed = ColumnTransformer(
        [
            (
                "comment",
                make_pipeline(TfidfVectorizer(), TruncatedSVD(2, random_state=0)),
                "comment",
            )
        ],
        verbose_feature_names_out=False,
    )
    model = TransformedTablesEstimator(tree, transformers=[("reviews", embed)])
    # The comments are the only signal, and the tree cannot read them.
    assert cross_val_score(tree, X, y, cv=3).mean() < 0.7
    assert cross_val_score(model, X, y, cv=3).mean() > 0.9
    search = GridSearchCV(
        model,
        {"reviews__comment__truncatedsvd__n_components": [1, 2]},
        cv=2,
    ).fit(X, y)
    assert search.best_score_ > 0.9
    shares = aggregate_importances(search, by="table")
    assert next(iter(shares)) == "reviews"


def test_rebind_transforms_new_data_with_what_was_learned(shop):
    """A model rebound to a database with new values scales them with the
    statistics learned in fit, not new ones, as transform does for X. The
    transformer receives the columns it was fitted on, in the same order,
    when the new table adds a column and orders them differently."""
    database, X_train, X_test, y_train, _ = shop
    model = TransformedTablesEstimator(
        RelationalDecisionTreeClassifier(database, **RELATIONAL, max_depth=3),
        transformers=[("orders", scaler_at(database, "orders", "amount"))],
    ).fit(X_train, y_train)
    orders = database.table("orders", output="numpy")
    changed_orders = {"extra": np.arange(len(orders["amount"]), dtype=float)}
    changed_orders |= {c: orders[c] for c in reversed(list(orders))}
    changed_orders["amount"] = orders["amount"] * 2
    changed = database.with_tables(orders=changed_orders)
    rebound = rebind(model, changed)
    scaled = model.transformers_["orders"].named_transformers_["scaled"]
    expected = changed.with_tables(
        orders=changed_orders
        | {"amount": (orders["amount"] * 2 - scaled.mean_[0]) / scaled.scale_[0]}
    )
    np.testing.assert_array_equal(
        rebound.predict_proba(X_test),
        rebind(model.estimator_, expected).predict_proba(X_test),
    )


def test_set_output_reaches_a_rebound_model(shop):
    """set_output changes what transform returns, also for a model that
    already transformed the tables of a database it was rebound to."""
    pd = pytest.importorskip("pandas")
    database, X_train, X_test, y_train, _ = shop
    model = TransformedTablesEstimator(
        RelationalFeaturizer(database, **RELATIONAL),
        transformers=[("orders", scaler_at(database, "orders", "amount"))],
    ).fit(X_train, y_train)
    rebound = rebind(model, database.with_tables())
    assert isinstance(rebound.transform(X_test), np.ndarray)
    out = rebound.set_output(transform="pandas").transform(X_test)
    assert isinstance(out, pd.DataFrame)
    expected = model.set_output(transform="pandas").transform(X_test)
    pd.testing.assert_frame_equal(out, expected)


def test_fit_predict_of_an_estimator_without_predict(shop):
    """fit_predict delegates to the estimator's own, so a clusterer that has
    no predict, such as agglomerative clustering, labels the samples."""
    database, X_train, _, _, _ = shop
    pipeline = make_pipeline(
        RelationalFeaturizer(database, **RELATIONAL),
        SimpleImputer(),
        AgglomerativeClustering(2),
    )
    model = TransformedTablesEstimator(
        pipeline, transformers=[("orders", scaler_at(database, "orders", "amount"))]
    )
    assert not hasattr(model, "predict")
    labels = model.fit_predict(X_train)
    expected = clone(pipeline).set_params(
        relationalfeaturizer__database=model.estimator_[0].database
    )
    np.testing.assert_array_equal(labels, expected.fit_predict(X_train))


def test_errors_name_the_table_and_the_fix(shop):
    """Spec 00 section 8: what cannot work is refused with a reason."""
    pytest.importorskip("pandas")
    database, X_train, _, y_train, _ = shop
    tree = RelationalDecisionTreeClassifier(database, **RELATIONAL, max_depth=2)

    def fit(transformers, estimator=tree):
        TransformedTablesEstimator(estimator, transformers=transformers).fit(
            X_train, y_train
        )

    with pytest.raises(TypeError, match="sparse matrix"):
        fit([("orders", ColumnTransformer([("type", OneHotEncoder(), ["type"])]))])
    with pytest.raises(ValueError, match="'orders' returned no columns"):
        fit([("orders", ColumnTransformer([("amount", "drop", ["amount"])]))])
    with pytest.raises(ValueError, match="more than one transformer"):
        fit([("orders", scaler(["amount"])), ("orders", scaler(["amount"]))])
    with pytest.raises(ValueError, match="cannot be named"):
        fit([("estimator", scaler(["amount"]))])
    # Column names follow the rules of a new Database.
    recase = FunctionTransformer(lambda frame: frame.assign(Amount=frame["amount"]))
    with pytest.raises(SchemaError, match="'amount' and 'Amount' differ only in case"):
        fit([("orders", recase)])
    other = make_relational_classification(30, random_state=1)[0]
    stack = make_pipeline(
        RelationalFeaturizer(database, **RELATIONAL),
        RelationalDecisionTreeClassifier(other, **RELATIONAL),
    )
    with pytest.raises(ValueError, match="same Database"):
        fit([("orders", scaler(["amount"]))], stack)
    behind = make_pipeline(StandardScaler(), clone(tree))
    with pytest.raises(ValueError, match="first step of a pipeline"):
        fit([("orders", scaler(["amount"]))], behind)
    model = TransformedTablesEstimator(
        tree, transformers=[("orders", scaler(["amount"]))]
    )
    with pytest.raises(ValueError, match="table 'products' has no transformer"):
        model.set_params(products__with_mean=False)
    # Cutoffs before the first order: the scaler would have nothing to learn.
    timed, X_timed, y_timed = make_relational_classification(
        60, with_time=True, output="pandas", random_state=0
    )
    early = X_timed.assign(
        cutoff=timed.table("orders", output="pandas")["created_at"].min()
    )
    before = TransformedTablesEstimator(
        RelationalDecisionTreeClassifier(
            timed, entity="customers", key="customer_id", time="cutoff"
        ),
        transformers=[("orders", scaler(["amount"]))],
    )
    with pytest.raises(
        ValueError, match=r"'orders' is reachable from the training samples before"
    ):
        before.fit(early, y_timed)
    text, X, y = text_database(30)
    only_keys = TransformedTablesEstimator(
        RelationalDecisionTreeClassifier(text, **RELATIONAL),
        transformers=[("customers", StandardScaler())],
    )
    with pytest.raises(SchemaError, match="no columns to transform"):
        only_keys.fit(X, y)
