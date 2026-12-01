"""Clustering entities by what their related rows say.

The customers of the database below form three segments that only their
orders reveal: many small orders, a few large express orders, and no orders.
Their own column is noise. Both clustering models must recover the segments,
on the training customers and on customers they never saw, and the clustering
tree must define them with questions about the orders. Margins are fixed and
every component is seeded.
"""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from sklink import Database
from sklink.cluster import RelationalClusteringTree, RelationalKMeans
from sklink.expressions import Aggregate
from sklink.inspection import explain, export_text
from sklink.plotting import ExplanationDisplay, LeafSupportDisplay, TreeDisplay

ENTITY = {"entity": "customers", "key": 0}


def segmented_shop(n_customers=300, seed=0):
    rng = np.random.default_rng(seed)
    segment = rng.integers(0, 3, n_customers)
    n_orders = np.select(
        [segment == 0, segment == 1],
        [rng.integers(8, 13, n_customers), rng.integers(1, 4, n_customers)],
        0,
    )
    owner = np.repeat(np.arange(n_customers), n_orders)
    big = segment[owner] == 1
    amount = np.where(
        big, rng.normal(300, 30, owner.size), rng.normal(20, 5, owner.size)
    )
    express = np.where(big, rng.random(owner.size) < 0.9, rng.random(owner.size) < 0.1)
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
                "type": np.where(express, "express", "standard"),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
    return database, np.arange(n_customers)[:, None], segment


@pytest.mark.parametrize(
    "model",
    [
        RelationalKMeans(n_clusters=3, n_init=5, random_state=0, **ENTITY),
        RelationalKMeans(
            n_clusters=3, n_init=5, n_components=0.9, random_state=0, **ENTITY
        ),
        RelationalClusteringTree(n_clusters=3, min_samples_leaf=10, **ENTITY),
    ],
    ids=["kmeans", "kmeans-pca", "tree"],
)
def test_clusters_recover_segments_seen_only_in_related_rows(model):
    """Fitted on two thirds of the customers, each model finds the segments
    and assigns the other customers to the cluster of their segment."""
    database, X, segment = segmented_shop()
    train = np.arange(len(X)) % 3 != 0
    model.set_params(database=database).fit(X[train])
    assert model.labels_.shape == (int(train.sum()),)
    assert adjusted_rand_score(segment[train], model.labels_) > 0.95
    np.testing.assert_array_equal(model.predict(X[train]), model.labels_)
    assert adjusted_rand_score(segment[~train], model.predict(X[~train])) > 0.95
    if isinstance(model, RelationalKMeans):
        # transform gives the distances that predict and score use, also for
        # customers the model never saw.
        distances = model.transform(X[~train])
        assert distances.shape == (int((~train).sum()), 3)
        np.testing.assert_array_equal(
            distances.argmin(axis=1), model.predict(X[~train])
        )
        assert model.score(X[~train]) == pytest.approx(
            -np.sum(distances.min(axis=1) ** 2)
        )


def test_clustering_tree_defines_clusters_with_questions_about_orders():
    """Each cluster of the tree reads as a short rule on the related rows, and
    the exported definitions list the clusters in the order of their numbers."""
    database, X, segment = segmented_shop()
    tree = RelationalClusteringTree(
        database, n_clusters=3, min_samples_leaf=10, **ENTITY
    ).fit(X)
    assert tree.n_clusters_ == 3
    # Every question aggregates the orders; the noise column is never asked.
    assert all(
        isinstance(e, Aggregate) and e.path.last_table("customers") == "orders"
        for e in tree.expressions_
    )
    text = export_text(tree)
    positions = [text.index(f"cluster: {k}\n") for k in range(3)]
    assert positions == sorted(positions)
    # The customers without orders are the cluster of the leaf that says so.
    no_orders = tree.labels_[segment == 2]
    assert np.all(no_orders == no_orders[0])
    # explain and the figures name the cluster of each sample and leaf.
    paths = explain(tree, X[:5])
    assert [p["cluster"] for p in paths] == tree.labels_[:5].tolist()
    drawn = TreeDisplay.from_estimator(tree).to_text()
    assert [
        line.split("cluster: ")[1] for line in drawn.splitlines() if "cluster: " in line
    ] == ["0", "1", "2"]
    figure = ExplanationDisplay.from_estimator(tree, X, sample=0)
    assert figure.to_text().startswith(f"sample 0: cluster {tree.labels_[0]}")
    leaves = LeafSupportDisplay.from_estimator(tree, X[:5]).to_dict()["data"]["leaves"]
    for leaf in leaves:
        cluster = tree.leaf_to_cluster_[leaf["id"]]
        assert leaf["label"] == f"cluster {cluster}"
        assert leaf["sample_count"] == np.count_nonzero(tree.labels_[:5] == cluster)
    # The inertia is the k-means objective of the clusters in the embedding.
    assert tree.cluster_centers_.shape[0] == 3
    assert (
        tree.inertia_
        < RelationalClusteringTree(
            database, n_clusters=2, min_samples_leaf=10, **ENTITY
        )
        .fit(X)
        .inertia_
    )
    # The samples are described as by a k-means with the same parameters,
    # without conditional aggregates, so that the two inertias compare.
    kmeans = RelationalKMeans(
        database, n_clusters=3, max_categories=32, random_state=0, **ENTITY
    ).fit(X)
    np.testing.assert_array_equal(
        tree.embedding_feature_names_, kmeans.embedding_feature_names_
    )


def test_clustering_tree_weights_are_repeated_rows_with_categories():
    """Integer weights give the tree of the repeated rows, also when the splits
    order categories by the first principal axis of the samples."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(33)
    X = pd.DataFrame(
        {
            "segment": pd.Categorical(rng.choice(list("abcdefgh"), 40)),
            "noise": rng.normal(0, 0.1, 40),
        }
    )
    weight = rng.integers(1, 6, 40)
    weighted = RelationalClusteringTree(n_clusters=3).fit(X, sample_weight=weight)
    repeated = RelationalClusteringTree(n_clusters=3).fit(
        X.iloc[np.repeat(np.arange(40), weight)]
    )
    np.testing.assert_array_equal(weighted.predict(X), repeated.predict(X))
    assert weighted.inertia_ == pytest.approx(repeated.inertia_)


@pytest.mark.parametrize("model", [RelationalKMeans, RelationalClusteringTree])
def test_more_principal_components_than_features_is_an_error(model):
    """An int n_components above the number of standardized features or of
    samples of positive weight is not silently lowered: the explained
    variance would not have that length."""
    database, X, _ = segmented_shop(n_customers=60)
    n_features = len(
        model(database, n_clusters=2, **ENTITY).fit(X).embedding_feature_names_
    )
    with pytest.raises(ValueError, match=f"standardized features \\({n_features}\\)"):
        model(database, n_clusters=2, n_components=n_features + 1, **ENTITY).fit(X)
    # Nor above the number of samples of positive weight.
    weight = np.r_[np.ones(2), np.zeros(len(X) - 2)]
    with pytest.raises(ValueError, match="samples of positive weight \\(2\\)"):
        model(database, n_clusters=2, n_components=3, **ENTITY).fit(
            X, sample_weight=weight
        )
    fitted = model(database, n_clusters=2, n_components=n_features, **ENTITY).fit(X)
    assert fitted.cluster_centers_.shape == (2, n_features)
