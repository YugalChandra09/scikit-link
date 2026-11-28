---
title: "Migrate from Featuretools to scikit-link"
description: "Move Featuretools code to scikit-link: EntitySet to Database, dfs to RelationalFeaturizer, where primitives, cutoff times, windows and saved features."
---

# Migrate from Featuretools to scikit-link

**Most Featuretools code maps to two scikit-link objects: an `EntitySet`
becomes a `Database`, and `ft.dfs` becomes a `RelationalFeaturizer`, a
scikit-learn transformer that you fit inside a pipeline.** This page shows each
step side by side on the same data, then the differences that change results.

The Featuretools snippets were run with featuretools 1.31.0, pandas 2.3 and
setuptools 80. In that test, featuretools 1.31.0 did not import with setuptools
81 or later, and `add_dataframe` failed with pandas 3.1. The scikit-link
snippets run as part of this documentation.

## At a glance

| Featuretools | scikit-link |
| --- | --- |
| `ft.EntitySet`, `add_dataframe`, `add_relationship` | `sklink.Database(tables=..., primary_keys=..., relationships=...)` |
| `time_index=` on a dataframe | `time_columns={"orders": "created_at"}` on the `Database` |
| `ft.dfs(target_dataframe_name=...)` | `RelationalFeaturizer(db, entity=..., key=...)` |
| `agg_primitives=[...]` | `primitives=[...]` |
| `max_depth` | `max_relationship_depth` |
| `where_primitives` and `add_interesting_values` | `conditional=True` and `max_categories` |
| `cutoff_time` data frame | a cutoff column in `X` and `time="cutoff"` |
| `training_window="30 days"` | `windows=["30D"]` |
| `ft.calculate_feature_matrix(features, ...)` | `featurizer.transform(X)` |
| `ft.save_features` / `ft.load_features` | pickle or joblib the fitted featurizer, after `sklink.detach` |
| custom `AggregationPrimitive` | `sklink.primitives.register_primitive` |
| `MEAN(orders.amount WHERE type = express)` | `mean(orders.amount[type == 'express'])` |

## The data

Both libraries start from the same pandas data frames: one row per customer,
and one row per order with a date, a type and an amount.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
customers = pd.DataFrame(
    {"customer_id": np.arange(200), "region": rng.choice(["north", "south"], 200)}
)
orders = pd.DataFrame(
    {
        "order_id": np.arange(1500),
        "customer_id": rng.integers(0, 200, 1500),
        "created_at": pd.Timestamp("2024-01-01")
        + pd.to_timedelta(rng.integers(0, 365, 1500), unit="D"),
        "type": rng.choice(["express", "standard", "pickup"], 1500),
        "amount": rng.gamma(2.0, 40.0, 1500).round(2),
    }
)
```

## Describe the tables

In Featuretools, the tables, their indexes and their relationships go into an
`EntitySet`:

<!-- skip -->
```python
import featuretools as ft

es = ft.EntitySet(id="shop")
es = es.add_dataframe(
    dataframe_name="customers", dataframe=customers, index="customer_id"
)
es = es.add_dataframe(
    dataframe_name="orders", dataframe=orders, index="order_id", time_index="created_at"
)
es = es.add_relationship("customers", "customer_id", "orders", "customer_id")
```

In scikit-link, the same description is one immutable `Database`. A
relationship is written as `"child.column", "parent.column"`. The time column
is optional: leave it out when the data is static.

```python
from sklink import Database

db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
    time_columns={"orders": "created_at"},
)
```

## Generate features

`ft.dfs` builds the feature matrix for every row of the target dataframe:

<!-- skip -->
```python
feature_matrix, feature_defs = ft.dfs(
    entityset=es,
    target_dataframe_name="customers",
    agg_primitives=["count", "sum", "mean", "max"],
    trans_primitives=[],
    max_depth=2,
)
print(list(feature_matrix.columns)[:5])
# ['region', 'COUNT(orders)', 'MAX(orders.amount)', 'MEAN(orders.amount)', 'SUM(orders.amount)']
```

scikit-link separates the samples from the data. `X` holds one row per sample
with its key, like any scikit-learn input, and the featurizer is fitted on it:

```python
from sklink.feature_extraction import RelationalFeaturizer

X = customers[["customer_id"]]
featurizer = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    primitives=["count", "sum", "mean", "max"],
)
features = featurizer.fit_transform(X)
print(features.shape)
print(list(featurizer.get_feature_names_out())[:5])
```

<!-- output -->
```text
(200, 11)
['region', 'count(orders)', "count(orders[type == 'express'])", "count(orders[type == 'pickup'])", "count(orders[type == 'standard'])"]
```

Counts per category come without asking: the featurizer counts the rows of each
frequent value of every categorical column. To keep only some features, use
`include` and `exclude` with glob patterns, as in the
[relational features tutorial](../tutorials/relational-features).

## Where primitives and interesting values

Featuretools aggregates per category with `where_primitives`, for the values
you mark as interesting:

<!-- skip -->
```python
es.add_interesting_values(
    dataframe_name="orders", values={"type": ["express", "pickup"]}
)
feature_matrix, feature_defs = ft.dfs(
    entityset=es,
    target_dataframe_name="customers",
    agg_primitives=["count", "mean"],
    where_primitives=["count", "mean"],
    trans_primitives=[],
    max_depth=1,
)
# COUNT(orders WHERE type = express), MEAN(orders.amount WHERE type = express), ...
```

In scikit-link, `conditional=True` aggregates every numeric column per
frequent category. The categories are learned in `fit`, from the training rows
only, and `max_categories` caps how many per column.

```python
conditional = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    primitives=["count", "mean"],
    conditional=True,
    max_relationship_depth=1,
).fit(X)
print([name for name in conditional.get_feature_names_out() if name.startswith("mean")])
```

<!-- output -->
```text
['mean(orders.amount)', "mean(orders.amount[type == 'express'])", "mean(orders.amount[type == 'pickup'])", "mean(orders.amount[type == 'standard'])"]
```

Conditions that combine a category and a threshold, such as express orders
above 100, are not listed in advance: a
[relational decision tree](../tutorials/relational-decision-trees) learns them
while it grows.

## Cutoff times and training windows

Featuretools takes a `cutoff_time` data frame and an optional
`training_window`:

<!-- skip -->
```python
cutoff_times = pd.DataFrame(
    {"customer_id": customers["customer_id"], "time": pd.Timestamp("2024-07-01")}
)
feature_matrix = ft.calculate_feature_matrix(
    feature_defs, entityset=es, cutoff_time=cutoff_times, training_window="30 days"
)
```

In scikit-link, the cutoff is a column of `X`, named with `time=`. Windows are
extra aggregates over the last part of the history, and the full history
before the cutoff is kept too.

```python
X_at = customers[["customer_id"]].assign(cutoff=pd.Timestamp("2024-07-01"))
at_cutoff = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    time="cutoff",
    primitives=["count", "sum"],
    max_relationship_depth=1,
    windows=["30D"],
).fit(X_at)
print(
    [name for name in at_cutoff.get_feature_names_out() if name.endswith("|30d)")][:3]
)
```

<!-- output -->
```text
["count(orders[type == 'express']|30d)", "count(orders[type == 'pickup']|30d)", "count(orders[type == 'standard']|30d)"]
```

Each row of `X` can have its own cutoff, and the same customer can appear at
several cutoffs. [Time and cutoffs](../tutorials/time-and-cutoffs) covers
temporal cross-validation with `TemporalCutoffSplit`.

## Saving feature definitions

`ft.save_features` stores the feature definitions, and
`ft.calculate_feature_matrix` recomputes them on new data. In scikit-link the
fitted featurizer is the definition: pickle it, or the pipeline that contains
it, after `sklink.detach` removes the tables, and attach new data with
`sklink.rebind`. See [save and deploy](../tutorials/save-and-deploy).

## Differences that change results

- **Fitted inside cross-validation.** `RelationalFeaturizer` is a transformer.
  In a `Pipeline`, every fold learns its own categories and catalog from its
  training samples. Features computed once with `ft.dfs` on the whole
  `EntitySet` use vocabularies seen in the test folds.
- **`X` decides the samples.** scikit-link computes one row per row of `X`, in
  order, so duplicate keys, subsets and the folds of a splitter work as in
  scikit-learn.
- **Static by default.** No time column is required. Time-based primitives and
  the cutoff filter appear only when the estimator receives `time=`.
- **Models that read the tables.**
  [Relational trees](../tutorials/relational-decision-trees) and
  [forests](../tutorials/relational-random-forests) search aggregates and
  conditions while they fit, instead of choosing from a fixed feature matrix.

## Not covered yet

- **Transform primitives**, such as `month` or `is_weekend`. Add them as
  columns of the tables before building the `Database`.
- **Feature selection helpers**, such as `remove_highly_null_features`. Use
  scikit-learn selectors, such as `VarianceThreshold` or `SelectFromModel`, in
  the same pipeline.
