---
title: Time, cutoffs and temporal cross-validation
description: Predict at a point in time with scikit-link - declare time columns, pass a cutoff per sample, aggregate over windows such as the last 30 days, and validate with TemporalCutoffSplit without looking into the future.
---

# Time, cutoffs and temporal cross-validation

**When rows arrive over time and you predict at a given moment, each sample
needs a cutoff: only related rows that happened before it may be used. Declare
a time column per table, put the cutoff of each sample in `X` and pass
`time="cutoff"` to the estimator.** Static data needs none of this, and most
other pages of the documentation are static.

## Temporal data with several cutoffs

With `with_time=True`, the synthetic generator adds `orders.created_at` and a
`cutoff` column to `X`. With `n_cutoffs=4`, every customer appears four times,
90 days apart, and the label at each cutoff depends only on the orders created
before it. After each cutoff, the generator adds orders that follow the
pattern of the opposite class, so a model that reads the future is misled.

```python
from sklink.datasets import make_relational_classification

db, X, y, rule = make_relational_classification(
    n_entities=600,
    signal="child_categorical",
    with_time=True,
    n_cutoffs=4,
    return_rule=True,
    random_state=0,
)
print(rule)
print(X.shape)
print(X.head(3))
print(db.describe()["tables"]["orders"]["time_column"])
```

<!-- output -->
```text
proportion(orders[type == 'express']) >= 0.21
(2400, 2)
   customer_id     cutoff
0            0 2024-03-31
1            1 2024-03-31
2            2 2024-03-31
created_at
```

In your own data, declare the time columns when you build the database:
`Database(..., time_columns={"orders": "created_at"})`. A row is visible to a
sample when its time is earlier than the sample's cutoff.

## Temporal cross-validation

`TemporalCutoffSplit` splits by cutoff **values**: every training cutoff is
earlier than every test cutoff, and all samples with the same cutoff stay on
the same side.

```python
from sklink.model_selection import TemporalCutoffSplit

cv = TemporalCutoffSplit(time="cutoff", n_splits=3)
for train, test in cv.split(X):
    print(
        len(train),
        len(test),
        X["cutoff"].iloc[train].max().date(),
        "<",
        X["cutoff"].iloc[test].min().date(),
    )
```

<!-- output -->
```text
600 600 2024-03-31 < 2024-06-29
1200 600 2024-06-29 < 2024-09-27
1800 600 2024-09-27 < 2024-12-26
```

The same customer appears in training and in test with different cutoffs.
That is expected in temporal prediction: the model learns from the past of all
customers and predicts their future.

## Respect the cutoff, or learn from the future

Fit the same tree twice on the same splits: once in temporal mode, and once in
static mode, which sees every order whatever the cutoff.

```python
import warnings

from sklearn.model_selection import cross_val_score
from sklink.tree import RelationalDecisionTreeClassifier

splits = list(cv.split(X))
temporal = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", time="cutoff", max_depth=3
)
static = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=3
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # order_items has no time column; see below
    print(f"temporal {cross_val_score(temporal, X, y, cv=splits).mean():.3f}")
print(
    f"static   {cross_val_score(static, X[['customer_id']], y, cv=splits).mean():.3f}"
)
```

<!-- output -->
```text
temporal 0.998
static   0.664
```

The static model reads orders created after each cutoff, which follow the
opposite pattern, and fails on data that would be available at prediction
time.

A table without a time column is visible at every cutoff. Here
`order_items` has none, and the estimator warns about it once per fit. That is
right for tables that describe things rather than events, such as `products`.
Give event tables a time column.

## Windows

In temporal mode, the featurizer can also aggregate over windows before the
cutoff, such as the last 30 or 90 days. Window names carry the length after a
`|`.

```python
from sklink.feature_extraction import RelationalFeaturizer

featurizer = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    time="cutoff",
    max_relationship_depth=1,
    primitives=["count", "sum"],
    windows=["30D", "90D"],
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    featurizer.fit(X)
names = featurizer.get_feature_names_out()
print(
    [
        name
        for name in names
        if name.startswith("count(orders") and "type == 'express'" in name
    ]
)
```

<!-- output -->
```text
["count(orders[type == 'express'])", "count(orders[type == 'express']|30d)", "count(orders[type == 'express']|90d)"]
```

Windows use the same durations as `TemporalCutoffSplit`: an integer and a
unit, `W`, `D`, `h`, `min`, `s`, `ms`, `us` or `ns`, combined if needed, as in
`"30D"`, `"12h"` or `"1D12h"`. A `datetime.timedelta` works too.

## Recency primitives

`time_since_first` and `time_since_last` measure how long before the cutoff
the first and the last related row happened. They exist only in temporal
mode, where the default primitives include them for every time column. With
an explicit `primitives` list, name them:

```python
recency = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    time="cutoff",
    max_relationship_depth=1,
    primitives=["count", "time_since_last"],
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    recency.fit(X)
print([name for name in recency.get_feature_names_out() if "time_since" in name])
```

<!-- output -->
```text
['time_since_last(orders.created_at)']
```

## Gaps and label horizons

Labels often look ahead: "will the customer buy in the next 60 days?". A
training sample whose label period overlaps the test period leaks information.
`label_horizon` drops those samples, and `gap` adds extra separation.

```python
cv = TemporalCutoffSplit(time="cutoff", n_splits=2, label_horizon="60D", gap="30D")
for train, test in cv.split(X):
    print(
        X["cutoff"].iloc[train].max().date(), "->", X["cutoff"].iloc[test].min().date()
    )
```

<!-- output -->
```text
2024-06-29 -> 2024-09-27
2024-09-27 -> 2024-12-26
```

Every training cutoff `c` satisfies `c + label_horizon + gap <= first test
cutoff`.

## `TemporalCutoffSplit` parameters

| Parameter | Default | What it does |
| --- | --- | --- |
| `time` | required | Column of `X` with the cutoffs, by name or position |
| `n_splits` | `5` | Number of splits, at least 2 |
| `gap` | `None` | Extra separation between training and test cutoffs |
| `label_horizon` | `None` | How far after its cutoff a label looks |
| `test_size` | `None` | Distinct cutoffs per test block, or a fraction of samples |
| `max_train_size` | `None` | Keep only the most recent cutoffs: a sliding window |

For static data, keep the scikit-learn splitters: `KFold`, `StratifiedKFold`,
or `GroupKFold` with `groups=X["customer_id"]` when an entity has several
rows.

Next: [model selection](./model-selection) searches hyperparameters of the
featurizer and the trees.
