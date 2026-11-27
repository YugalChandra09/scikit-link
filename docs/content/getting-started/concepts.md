---
title: Core concepts
description: The ideas behind scikit-link in one page - the Database, the entity table, X with one row per sample, the key, expressions with canonical names, and static versus temporal mode.
---

# Core concepts

**scikit-link keeps your tables apart and links them by keys. A `Database`
holds the tables, `X` holds one row per sample with the key of its entity, and
every feature or split is an expression over the related rows with a readable
name.** This page explains those pieces once, so the tutorials can use them
freely.

## The database

A `Database` is an immutable set of tables with their primary keys and the
relationships between them. A relationship is a foreign key, written child
first: `("orders.customer_id", "customers.customer_id")` says that each order
points at one customer, and a customer can have many orders.

```python
import pandas as pd
from sklink import Database

customers = pd.DataFrame({"customer_id": [1, 2, 3], "country": ["CO", "PE", "MX"]})
orders = pd.DataFrame(
    {
        "order_id": [10, 11, 12, 13],
        "customer_id": [1, 1, 2, 3],
        "type": ["express", "standard", "express", "pickup"],
        "amount": [120.0, 35.5, 80.0, 15.0],
    }
)
db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
)
print(db.schema)
```

<!-- output -->
```text
Schema(tables=['customers', 'orders'], relationships=1)
```

The database is a **hyperparameter** of every scikit-link estimator, like
`max_depth`. It is never copied: `clone`, `copy.copy` and `copy.deepcopy`
return the same object, so grid searches and cross-validation do not duplicate
your data.

Each column gets a semantic type, inferred from its values: `numeric`,
`categorical`, `boolean`, `datetime`, `text` or `id`. Keys are `id` and are
never aggregated as numbers.

```python
print(db.describe()["tables"]["orders"]["columns"])
```

<!-- output -->
```text
{'order_id': 'id', 'customer_id': 'id', 'type': 'categorical', 'amount': 'numeric'}
```

## The entity and the population table `X`

The **entity** is the table whose rows you predict for, here `customers`.
`X` is the **population table**: one row per sample, with the key of the entity
in a column. It is what you pass to `fit`, `predict` and `cross_val_score`, so
every scikit-learn splitter, search and meta-estimator works unchanged.

```python
X = pd.DataFrame({"customer_id": [1, 2, 3]})
y = [1, 0, 0]
```

`X` can hold more columns than the key. With `passthrough=True` (the default)
the featurizer keeps them as features, and the trees use them as ordinary
columns.

## Expressions and canonical names

Every relational feature, and every question a relational tree asks, is an
**expression**: a value per sample computed by following relationships from
the entity. Its **canonical name** says how it is computed, and it reads back
to the same expression.

| Canonical name | Meaning |
| --- | --- |
| `count(orders)` | Number of orders of the customer |
| `mean(orders.amount)` | Mean amount of those orders |
| `count(orders[type == 'express'])` | Number of express orders |
| `mean(orders.amount[type == 'express'])` | Mean amount of the express orders |
| `count(orders[amount > 137.5 & type == 'express'])` | Express orders above 137.5 |
| `mode(orders.order_items.products.category)` | Most frequent category of the products bought, three relationships away |
| `country` | A column of the entity table itself, written without a path |

A path such as `orders.order_items.products` names the tables reached, one
relationship at a time. The part in brackets is a condition on the rows that
are aggregated. The function in front is a **primitive**: `count`, `mean`,
`sum`, `min`, `max`, `std`, `median`, `quantile`, `mode`, `nunique`,
`entropy`, `proportion`, `exists`, `any`, `all`, and `time_since_first` and
`time_since_last` for temporal data.

Names are stable: they do not depend on the order of columns or on the
training data, so you can store them, compare them between models and show
them to the people who know the data.

## Two ways to learn from related tables

| | `RelationalFeaturizer` | Relational trees and forests |
| --- | --- | --- |
| What it is | A transformer | Classifiers and regressors |
| Expressions | A catalog listed from the schema before training | Searched at every node while growing the tree |
| Conditions inside aggregates | One category at a time, with `conditional=True` | Learned, with thresholds on numbers, up to `max_conditions` |
| Pair it with | Any scikit-learn estimator | Nothing: it is the model |
| Best for | Strong gradient boosting models, existing pipelines | Readable rules, interactions between columns of related rows |

Both read the same database and use the same canonical names, so you can start
with one and compare it with the other.

## Leakage and what `fit` sees

Aggregating child tables is where leakage usually enters a multi-table
project. scikit-link prevents the common cases:

- **Learned state comes from the training samples only.** Category vocabularies
  of the featurizer, and the bins and conditions of the trees, are computed in
  `fit` from the rows reachable from the samples of `X` passed to `fit`. In
  cross-validation, the test fold never shapes the features.
- **A sample only reads its own related rows.** Paths go from the entity to its
  children, and up to parents such as `products`. Paths that come back down to
  the rows of other entities through a shared table are off unless you set
  `allow_reverse_paths=True`.
- **Time is optional.** In static mode every related row is visible, which is
  right when the tables describe the state at prediction time. In temporal
  mode, each sample has a cutoff and only rows that happened before it count.

## Static and temporal mode

Most examples in these pages are static: no dates, every order of a customer
counts. When rows arrive over time and you predict at a moment, declare a time
column per table and pass the cutoff of each sample in a column of `X`:

```python
db_t = Database(
    tables={
        "customers": customers,
        "orders": orders.assign(
            created_at=pd.to_datetime(
                ["2024-01-05", "2024-03-01", "2024-02-10", "2024-04-20"]
            )
        ),
    },
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
    time_columns={"orders": "created_at"},
)
X_t = pd.DataFrame(
    {"customer_id": [1, 2, 3], "cutoff": pd.to_datetime(["2024-02-01"] * 3)}
)
```

Then build the estimator with `time="cutoff"`. The
[time and cutoffs tutorial](../tutorials/time-and-cutoffs) covers windows,
`time_since_last` and `TemporalCutoffSplit`.

## Next steps

- [Describe your own database](../tutorials/describe-your-database): keys,
  types, exclusions and orphan rows.
- [Relational features](../tutorials/relational-features): every parameter of
  the featurizer.
- [API reference](../api/): every public class and function.
