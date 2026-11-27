---
title: "Data leakage in multi-table feature engineering, and how to avoid it"
description: Why aggregating child tables leaks future information into machine learning models, how to measure the damage with a temporal cross-validation, and how cutoffs and TemporalCutoffSplit prevent it in Python.
date: 2026-11-27
---

# Data leakage in multi-table feature engineering, and how to avoid it

**When you aggregate a child table, such as orders, without asking when each
row happened, the features of a sample can include rows created after the
moment you predict. The model then learns from the future and its validation
score is too optimistic. The fix is a cutoff per sample: only rows before it
count, in training and in validation.** This post shows the effect on data
where we control the truth.

## Where the leak hides

A typical churn or fraud dataset has an entity table and event tables:

- `customers`: one row per customer.
- `orders`: one row per order, with a date.

You want to predict, at a given date, what a customer will do next. The usual
feature code is a `groupby` over all orders. That includes orders placed after
the prediction date, which are exactly what you are trying to anticipate.
Cross-validation does not catch it, because the leak is inside every row.

## A dataset that punishes the leak

`make_relational_classification(with_time=True)` builds such a dataset. Each
customer is observed at four cutoffs, 90 days apart. The label at a cutoff
depends on the orders created before it, and after each cutoff the generator
adds orders that follow the pattern of the opposite class. A model that reads
those orders is misled.

```python
import warnings

from sklearn.model_selection import cross_val_score
from sklink.datasets import make_relational_classification
from sklink.model_selection import TemporalCutoffSplit
from sklink.tree import RelationalDecisionTreeClassifier

warnings.simplefilter("ignore")  # order_items has no time column in this dataset
db, X, y = make_relational_classification(
    n_entities=600,
    signal="child_categorical",
    with_time=True,
    n_cutoffs=4,
    random_state=0,
)
print(X.head(3))
splits = list(TemporalCutoffSplit(time="cutoff", n_splits=3).split(X))
```

<!-- output -->
```text
   customer_id     cutoff
0            0 2024-03-31
1            1 2024-03-31
2            2 2024-03-31
```

## Measure the damage

Fit the same tree twice on the same temporal splits. The first ignores the
cutoff, like a `groupby` over all orders. The second only reads orders created
before each sample's cutoff.

```python
leaky = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=3
)
safe = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", time="cutoff", max_depth=3
)
print(
    f"ignores the cutoff:  {cross_val_score(leaky, X[['customer_id']], y, cv=splits).mean():.3f}"
)
print(f"respects the cutoff: {cross_val_score(safe, X, y, cv=splits).mean():.3f}")
```

<!-- output -->
```text
ignores the cutoff:  0.664
respects the cutoff: 0.998
```

In this dataset the future contradicts the past, so the leaky model fails on
validation. In real data the future usually agrees with the past, and the same
leak makes the validation score **too good** instead. Then the model looks
great until it meets data that really is available at prediction time.

## Three rules that prevent it

1. **Give event tables a time column**, and every sample a cutoff. In
   scikit-link: `Database(..., time_columns={"orders": "created_at"})` and
   `time="cutoff"` on the estimator.
2. **Split by time.** `TemporalCutoffSplit` puts every training cutoff before
   every test cutoff. `label_horizon` drops training samples whose label
   period reaches the test period, and `gap` adds a safety margin.
3. **Fit everything learned from data inside the fold.** Category
   vocabularies, bins and thresholds come from the training samples only.
   scikit-link does this in `fit`; with hand-written code, keep the
   aggregation inside a scikit-learn `Pipeline`.

## Static data is fine

Not every dataset is temporal. When the related tables describe the state at
prediction time, such as the products in a catalog, every row may be used.
scikit-link's default is that static mode, without dates. Declare time only
when rows arrive over time.

## Learn more

- [Time, cutoffs and temporal cross-validation](https://scikit-link.rodrigo-arenas.com/dev/tutorials/time-and-cutoffs),
  with windows such as the last 30 days and recency features.
- [What is relational machine learning?](/relational-machine-learning), including
  the leakage pitfalls of multi-table data.
