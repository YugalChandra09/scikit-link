---
title: "Quickstart: machine learning on related tables in 5 minutes"
description: Train your first scikit-learn model on several related tables with scikit-link in five minutes, from loading the data to reading the learned rules.
---

# Quickstart

**This page trains two models on a small shop database with four related
tables: a scikit-learn pipeline fed with relational features, and a decision
tree that reads the related tables itself.** It takes about five minutes and
needs pandas: see [installation](./installation).

To run a similar example in the browser without installing anything, open the
[quickstart notebook in Colab](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/main/examples/quickstart.ipynb).

## 1. Load a relational database

`load_shop` returns a tiny database of invented data: customers, their orders,
the items of each order and the products.

```python
from sklink.datasets import load_shop

shop = load_shop()
for table in shop.database.table_names:
    print(table, shop.database.n_rows(table))
print(shop.X.head(3))
print(shop.y[:3])
```

<!-- output -->
```text
customers 24
orders 56
order_items 119
products 12
   customer_id
0            1
1            2
2            3
[1 1 1]
```

Three objects describe the problem:

- `shop.database` holds the tables and how their keys link them.
- `shop.X` has **one row per sample**, here one row per customer, with the key
  `customer_id`. It is the table you would pass to any scikit-learn model.
- `shop.y` is the target: 1 for a customer with at least three orders.

## 2. Turn the related tables into features

`RelationalFeaturizer` is a scikit-learn transformer. Given the database, the
entity table and the key column of `X`, it computes aggregates of the related
rows for every sample.

```python
from sklink.feature_extraction import RelationalFeaturizer

featurizer = RelationalFeaturizer(shop.database, entity="customers", key="customer_id")
features = featurizer.fit_transform(shop.X)
print(features.shape)
print(featurizer.get_feature_names_out()[:6])
```

<!-- output -->
```text
(24, 25)
['region' 'segment' 'count(orders)' "count(orders[type == 'express'])"
 "count(orders[type == 'pickup'])" "count(orders[type == 'standard'])"]
```

Each column has a readable name that says how it was computed:
`count(orders[type == 'express'])` is the number of express orders of the
customer.

## 3. Use it in a pipeline

Because it is a transformer, the featurizer goes in front of any estimator.
Cross-validation refits it on each training fold.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(
    RelationalFeaturizer(shop.database, entity="customers", key="customer_id"),
    HistGradientBoostingClassifier(max_iter=50, min_samples_leaf=3),
)
scores = cross_val_score(pipe, shop.X, shop.y, cv=3)
print(f"accuracy: {scores.mean():.2f}")
```

<!-- output -->
```text
accuracy: 0.96
```

## 4. Let a decision tree read the tables

A relational decision tree does not need a fixed list of features. At each node
it searches aggregates of the related tables, and the conditions inside them,
for the best question.

```python
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    shop.database, entity="customers", key="customer_id", max_depth=2
)
tree.fit(shop.X, shop.y)
print(export_text(tree))
```

<!-- output -->
```text
|--- count(orders) <= 2.500
|   |--- class: 0
|--- count(orders) >  2.500
|   |--- class: 1
```

The tree found the rule that defines the target: a customer with more than two
orders is loyal.

## Next steps

- [Core concepts](./concepts) explains the database, the entity, the key and
  canonical names.
- [Describe your own database](../tutorials/describe-your-database) starts the
  tutorials with your tables.
- The [cookbook](../cookbook/) has short recipes for common tasks.
