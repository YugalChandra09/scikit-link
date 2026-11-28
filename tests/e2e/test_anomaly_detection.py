"""Finding unusual entities from their related rows.

A few customers of the database below place orders twenty times larger than
the others; their own column is noise. The relational isolation forest must
rank them first, on the customers it was fitted on and on new ones, while
an isolation forest on the customers' own column cannot. Margins are fixed
and every component is seeded.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from sklink import Database
from sklink.ensemble import RelationalIsolationForest


def shop_with_big_spenders(n_customers=300, n_unusual=6, seed=0):
    rng = np.random.default_rng(seed)
    n_orders = rng.integers(1, 6, n_customers)
    owner = np.repeat(np.arange(n_customers), n_orders)
    unusual = np.zeros(n_customers, dtype=bool)
    unusual[rng.choice(n_customers, n_unusual, replace=False)] = True
    amount = rng.normal(50, 10, owner.size) * np.where(unusual[owner], 20, 1)
    database = Database(
        {
            "customers": {
                "customer_id": np.arange(n_customers),
                "age": rng.integers(18, 80, n_customers),
            },
            "orders": {
                "order_id": np.arange(owner.size),
                "customer_id": owner,
                "amount": amount,
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    X = np.column_stack((np.arange(n_customers), rng.integers(18, 80, n_customers)))
    return database, X, unusual


def test_isolation_forest_ranks_customers_with_unusual_orders_first():
    """Fitted on half of the customers, the forest flags exactly the unusual
    ones among them with ``contamination`` set to their share, and ranks the
    unusual customers of the other half first; the customers' own column
    alone ranks them no better than chance."""
    database, X, unusual = shop_with_big_spenders()
    train = np.arange(len(X)) % 2 == 0
    share = unusual[train].mean()
    model = RelationalIsolationForest(
        database, entity="customers", key=0, contamination=share, random_state=0
    ).fit(X[train])
    np.testing.assert_array_equal(model.predict(X[train]) == -1, unusual[train])
    np.testing.assert_array_equal(model.fit_predict(X[train]) == -1, unusual[train])
    scores = model.score_samples(X[~train])
    assert roc_auc_score(unusual[~train], -scores) == 1.0
    np.testing.assert_allclose(
        model.decision_function(X[~train]), scores - model.offset_
    )
    flat = IsolationForest(random_state=0).fit(X[train][:, 1:])
    assert roc_auc_score(unusual[~train], -flat.score_samples(X[~train][:, 1:])) < 0.75
    assert any("orders.amount" in name for name in model.embedding_feature_names_)
