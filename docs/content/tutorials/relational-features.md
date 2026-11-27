---
title: Relational features for any scikit-learn model
description: Use RelationalFeaturizer to turn related tables into readable aggregate features inside a scikit-learn Pipeline, and control depth, primitives, conditional aggregates, categories, feature selection and unknown keys.
---

# Relational features for any scikit-learn model

**`RelationalFeaturizer` is a scikit-learn transformer that computes
aggregates of the related tables for every row of `X`, such as
`mean(orders.amount)` or `count(orders[type == 'express'])`. Put it in a
`Pipeline` in front of any estimator.** This tutorial uses a synthetic problem
with a known answer and walks through every parameter.

## A problem with a known rule

`make_relational_classification` generates customers, orders, order items and
products, and a label that depends on the related rows through a rule it can
return.

```python
from sklink.datasets import make_relational_classification

db, X, y, rule = make_relational_classification(
    n_entities=1000, signal="conditional", return_rule=True, random_state=0
)
print(rule)
print(db.table_names)
```

<!-- output -->
```text
count(orders[amount > 100.0 & type == 'express']) >= 1
('customers', 'orders', 'order_items', 'products')
```

A customer is in class 1 when they have at least one express order above 100.
Neither the number of express orders nor the number of large orders tells the
classes apart on their own: only the combination does.

## Default features

With only the database, the entity and the key, the featurizer lists a catalog
of expressions from the schema: counts, means, extremes, modes and the share of
each frequent category, along every relationship path.

```python
from sklink.feature_extraction import RelationalFeaturizer

featurizer = RelationalFeaturizer(
    db, entity="customers", key="customer_id", max_relationship_depth=2
)
featurizer.fit(X)
names = featurizer.get_feature_names_out()
print(featurizer.n_features_out_)
print(names[[2, 7, 20, 40]])
```

<!-- output -->
```text
47
['count(orders)' "count(orders[type == 'economy'])"
 'min(orders.noise_child_2)' 'exists(orders.order_items)']
```

The output is a NumPy array of floats, one column per name. Categorical
expressions, such as `mode(orders.type)`, are integer codes;
`categorical_features_` marks them and `categories_` holds their labels.

```python
print(names[featurizer.categorical_features_])
print(featurizer.categories_["mode(orders.type)"])
```

<!-- output -->
```text
['mode(orders.noise_child_1)' 'mode(orders.type)']
['economy' 'express' 'pickup' 'standard']
```

## In a pipeline

Inside a pipeline, cross-validation refits the featurizer on each training
fold. Category vocabularies are learned only from rows reachable from the
training samples.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(
    RelationalFeaturizer(
        db, entity="customers", key="customer_id", max_relationship_depth=2
    ),
    HistGradientBoostingClassifier(random_state=0),
)
print(f"{cross_val_score(pipe, X, y, cv=5).mean():.3f}")
```

<!-- output -->
```text
0.623
```

Not much better than chance: no default feature combines the type and the
amount of the same order.

## Conditional aggregates

`conditional=True` also aggregates every numeric column over the rows of each
frequent category, such as `sum(orders.amount[type == 'express'])`. That gives
the model the amount of express orders, and it finds the rule.

```python
pipe = make_pipeline(
    RelationalFeaturizer(
        db,
        entity="customers",
        key="customer_id",
        max_relationship_depth=2,
        conditional=True,
    ),
    HistGradientBoostingClassifier(random_state=0),
)
print(f"{cross_val_score(pipe, X, y, cv=5).mean():.3f}")
```

<!-- output -->
```text
0.962
```

Conditional aggregates multiply the number of features by the number of
categories. `max_categories` (default 10) limits how many of the most frequent
categories of each column get their own features. A
[relational tree](./relational-decision-trees) learns such conditions instead
of listing them, including thresholds on numbers.

## Control the catalog

Four parameters decide which expressions are listed:

- **`max_relationship_depth`**: how many relationships a path may follow.
  Depth 1 reads `orders`, depth 2 also reaches `order_items` through `orders`,
  and depth 3 reaches `products`.
- **`primitives`**: `"default"` picks aggregations from each column's type.
  A list keeps only those, as in `["count", "mean", "sum"]`.
- **`include`** and **`exclude`**: glob patterns over canonical names, table
  names or relationship names.
- **`max_features`**: a safety limit. Fitting fails with a clear message when
  the catalog is larger, instead of computing thousands of columns.

```python
for params in [
    {"max_relationship_depth": 1},
    {"max_relationship_depth": 2, "primitives": ["count", "mean"]},
    {"max_relationship_depth": 2, "include": ["*orders.amount*"]},
    {"max_relationship_depth": 2, "exclude": ["*noise*"]},
]:
    small = RelationalFeaturizer(
        db, entity="customers", key="customer_id", **params
    ).fit(X)
    print(params, small.n_features_out_)
```

<!-- output -->
```text
{'max_relationship_depth': 1} 39
{'max_relationship_depth': 2, 'primitives': ['count', 'mean']} 24
{'max_relationship_depth': 2, 'include': ['*orders.amount*']} 5
{'max_relationship_depth': 2, 'exclude': ['*noise*']} 25
```

```python
try:
    RelationalFeaturizer(
        db,
        entity="customers",
        key="customer_id",
        max_relationship_depth=2,
        max_features=20,
    ).fit(X)
except ValueError as error:
    print(error)
```

<!-- output -->
```text
The catalog has 47 expressions, more than max_features=20. Reduce max_relationship_depth or max_categories, or narrow it with include/exclude.
```

## Feature names

Canonical names are long by design: they say exactly how a value was
computed. When a downstream tool needs short identifiers, use
`feature_names="safe"` for stable aliases. `describe_expressions` from
`sklink.inspection` maps each column back to its expression.

```python
safe = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    max_relationship_depth=1,
    feature_names="safe",
).fit(X)
print(safe.get_feature_names_out()[:3])
```

<!-- output -->
```text
['f0_2eb6a5da' 'f1_1442954b' 'f2_c8e48c60']
```

## pandas output

Like any scikit-learn transformer, the featurizer supports `set_output`.

```python
featurizer.set_output(transform="pandas")
frame = featurizer.transform(X)
print(frame[["count(orders)", "mean(orders.amount)"]].head(3))
```

<!-- output -->
```text
   count(orders)  mean(orders.amount)
0           20.0             103.4575
1            1.0             341.7300
2            4.0             189.8775
```

## Keys that are not in the entity table

At prediction time, `X` can hold a new customer that is not yet in the
database. By default that is an error. With `handle_unknown_entity="empty"`,
unknown keys are treated as entities without related rows: counts are 0 and
means are missing.

```python
import pandas as pd

new_customers = pd.DataFrame({"customer_id": [0, 123456]})
lenient = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    max_relationship_depth=1,
    handle_unknown_entity="empty",
).fit(X)
print(lenient.transform(new_customers)[:, :4])
```

<!-- output -->
```text
[[ 0.34620441 -0.04217825 20.          5.        ]
 [        nan         nan  0.          0.        ]]
```

## Extra columns of `X`

Columns of `X` other than the key, and the time column in temporal mode, are
kept as features when `passthrough=True` (the default). Use them for values
that are not in the database, such as the result of a previous model. Set
`passthrough=False` to drop them.

## Parameters at a glance

| Parameter | Default | What it does |
| --- | --- | --- |
| `database` | `None` | The relational data. `None` returns `X` unchanged |
| `entity` | `None` | Table the samples belong to |
| `key` | `None` | Column(s) of `X` with the entity key, by name or position. `None` uses the columns named like the primary key |
| `time` | `None` | Column of `X` with each sample's cutoff. See [time and cutoffs](./time-and-cutoffs) |
| `max_relationship_depth` | `2` | Relationships a path may follow |
| `primitives` | `"default"` | Aggregations to apply |
| `conditional` | `False` | Aggregate numeric columns per frequent category |
| `max_categories` | `10` | Frequent categories per column that get their own features |
| `max_features` | `None` | Fail if the catalog is larger |
| `windows` | `None` | Temporal mode: also aggregate over these windows before the cutoff |
| `include`, `exclude` | `None` | Glob patterns that keep or drop expressions |
| `allow_reverse_paths` | `False` | Allow paths that read other entities' rows through a shared table |
| `passthrough` | `True` | Keep the other columns of `X` |
| `handle_unknown_entity` | `"error"` | `"error"` or `"empty"` for keys missing from the entity table |
| `feature_names` | `"canonical"` | `"canonical"` names or short `"safe"` aliases |
| `n_jobs` | `None` | Reserved for parallel evaluation; results never depend on it |

Next: [relational decision trees](./relational-decision-trees), which learn the
conditions themselves.
