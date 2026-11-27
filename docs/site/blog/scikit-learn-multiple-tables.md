---
title: "How to train a scikit-learn model on multiple tables"
description: A step-by-step Python tutorial for machine learning on related tables, such as customers and orders - from the usual groupby and merge to relational features and decision trees with scikit-link, with cross-validation that does not leak.
date: 2026-11-27
---

# How to train a scikit-learn model on multiple tables

**scikit-learn expects one row per sample, so data spread over several tables
has to become one table first. You can write the `groupby` and `merge` code by
hand, or let scikit-link compute aggregates of the related tables inside a
scikit-learn `Pipeline`, where cross-validation refits them on every fold.**
This post does both on the same data and compares the results.

## The problem: customers and their orders

We want to predict which customers will upgrade to a premium plan. Customers
live in one table and their orders in another: a customer has zero, one or
many orders.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n_customers = 1000
customers = pd.DataFrame(
    {
        "customer_id": np.arange(n_customers),
        "country": rng.choice(["CO", "PE", "MX", "CL"], n_customers),
    }
)
n_orders = 9000
orders = pd.DataFrame(
    {
        "order_id": np.arange(n_orders),
        "customer_id": rng.integers(0, n_customers, n_orders),
        "type": rng.choice(
            ["express", "standard", "pickup"], n_orders, p=[0.15, 0.6, 0.25]
        ),
        "amount": rng.gamma(2.0, 40.0, n_orders).round(2),
    }
)
# Customers upgrade when they place at least one large express order.
large_express = orders[(orders["type"] == "express") & (orders["amount"] > 100)]
y = (
    customers["customer_id"]
    .isin(large_express.groupby("customer_id").size().loc[lambda s: s >= 1].index)
    .astype(int)
    .to_numpy()
)
print(customers.shape, orders.shape, f"positive rate {y.mean():.2f}")
```

<!-- output -->
```text
(1000, 2) (9000, 4) positive rate 0.32
```

In real data you would not know the rule. Here we do, so we can check which
approach finds it.

## The usual way: groupby, merge, then fit

Aggregate the orders per customer, merge the result into the customer table,
and fit a model.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

features = orders.groupby("customer_id").agg(
    n_orders=("order_id", "count"),
    mean_amount=("amount", "mean"),
    max_amount=("amount", "max"),
    n_express=("type", lambda t: (t == "express").sum()),
)
flat = customers.merge(features, on="customer_id", how="left").fillna(
    {"n_orders": 0, "n_express": 0}
)
X_flat = flat[["n_orders", "mean_amount", "max_amount", "n_express"]]
score = cross_val_score(
    HistGradientBoostingClassifier(random_state=0), X_flat, y, cv=5, scoring="roc_auc"
).mean()
print(f"hand-written features, ROC AUC: {score:.3f}")
```

<!-- output -->
```text
hand-written features, ROC AUC: 0.797
```

It works, but every feature had to be imagined and written, and the one that
matters, whether the customer has an express order above 100, is missing. You
would need to guess both the category and the threshold.

## The scikit-link way: describe the tables once

Instead of flattening, describe the tables and how their keys link them. `X`
keeps one row per customer with the key.

```python
from sklink import Database

db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
)
X = customers[["customer_id"]]
```

## Relational features in a pipeline

`RelationalFeaturizer` lists aggregates from the schema: counts, sums, means,
extremes and shares of each category. With `conditional=True` it also
aggregates amounts per order type.

```python
from sklearn.pipeline import make_pipeline
from sklink.feature_extraction import RelationalFeaturizer

pipe = make_pipeline(
    RelationalFeaturizer(db, entity="customers", key="customer_id", conditional=True),
    HistGradientBoostingClassifier(random_state=0),
)
print(
    f"relational features, ROC AUC: {cross_val_score(pipe, X, y, cv=5, scoring='roc_auc').mean():.3f}"
)
```

<!-- output -->
```text
relational features, ROC AUC: 0.988
```

The featurizer is refitted on each training fold, so category vocabularies
never come from the test fold.

## A tree that learns the condition

A relational decision tree does not need the feature to exist in advance. It
searches the category, the threshold and the aggregate while it grows.

```python
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=2,
    max_conditions=2,
    random_state=0,
)
print(
    f"relational tree, ROC AUC: {cross_val_score(tree, X, y, cv=5, scoring='roc_auc').mean():.3f}"
)
print(export_text(tree.fit(X, y)))
```

<!-- output -->
```text
relational tree, ROC AUC: 0.999
|--- exists(orders[amount > 99.97 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 99.97 & type == 'express']) >  0.500
|   |--- class: 1
```

The first split is the rule we used to build the labels, written in the names
of your tables and columns.

## What changes in practice

| | Hand-written `groupby` | scikit-link |
| --- | --- | --- |
| Features | The ones you think of | A catalog from the schema, or searched by the tree |
| Conditions such as `amount > 100 & type == 'express'` | Guessed by hand | Learned during `fit` |
| Cross-validation | Leaks if aggregates use test rows | Refitted on each fold |
| Names | Whatever you called the columns | Canonical names, such as `count(orders[...])` |
| Works with `Pipeline`, `GridSearchCV` | After flattening | Directly, `X` has one row per sample |

## Try it

```bash
pip install "scikit-link[pandas] @ git+https://github.com/rodrigo-arenas/scikit-link"
```

The [quickstart](https://scikit-link.rodrigo-arenas.com/dev/getting-started/quickstart)
takes five minutes, and the
[tutorials](https://scikit-link.rodrigo-arenas.com/dev/tutorials/) cover every
option. scikit-link has no release yet: tell us about your tables in
[GitHub Discussions](https://github.com/rodrigo-arenas/scikit-link/discussions).
