---
title: "Cookbook: pipelines and meta-estimators"
description: Recipes that combine scikit-link with scikit-learn - native categorical features in HistGradientBoosting, linear models with imputation, calibration, bagging, stacking and class imbalance.
---

# Pipelines and meta-estimators

**scikit-link estimators follow the scikit-learn API, so they combine with
the rest of scikit-learn like any other estimator.** All recipes on this page
use the same data:

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer

db, X, y = make_relational_classification(
    n_entities=600, signal="mixed", missing_rate=0.1, random_state=0
)
```

## Native categorical features in HistGradientBoosting

The featurizer encodes categorical expressions, such as `mode(orders.type)`,
as integer codes and marks them in `categorical_features_`. Pass that mask to
`HistGradientBoostingClassifier` so it splits on categories instead of on the
order of the codes. The mask follows the columns of a fitted featurizer, and
the columns depend on the categories seen in training. Computing it once on
all of `X`, as below, is safe when every fold sees the same frequent
categories, as with the four order types here. Check that the refitted
featurizers produce the same columns before relying on it.

```python
from sklearn.ensemble import HistGradientBoostingClassifier


def featurizer():
    return RelationalFeaturizer(
        db, entity="customers", key="customer_id", max_relationship_depth=1
    )


mask = featurizer().fit(X).categorical_features_
pipe = make_pipeline(
    featurizer(),
    HistGradientBoostingClassifier(categorical_features=mask, random_state=0),
)
print(f"{cross_val_score(pipe, X, y, cv=5).mean():.3f}")
```

<!-- output -->
```text
0.802
```

## A linear model with missing values

Aggregates are missing for customers without related rows, for example the
mean amount of a customer without orders. Linear models need an imputer, and
usually scaling.

```python
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

pipe = make_pipeline(
    RelationalFeaturizer(
        db,
        entity="customers",
        key="customer_id",
        max_relationship_depth=1,
        conditional=True,
    ),
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
print(f"{cross_val_score(pipe, X, y, cv=5).mean():.3f}")
```

<!-- output -->
```text
0.828
```

Relational trees and forests handle missing values themselves.

## Calibrated probabilities

```python
from sklearn.calibration import CalibratedClassifierCV
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=4,
    max_conditions=2,
    random_state=0,
)
calibrated = CalibratedClassifierCV(tree, cv=3).fit(X, y)
print(calibrated.predict_proba(X.iloc[:2]).round(3))
```

<!-- output -->
```text
[[0.082 0.918]
 [0.933 0.067]]
```

## Bagging and other meta-estimators that use arrays

Some meta-estimators, such as `BaggingClassifier`, pass `X` to the inner
estimator as a NumPy array without column names. Give the key by position,
`key=0`, so the inner model finds it.

```python
from sklearn.ensemble import BaggingClassifier

bagging = BaggingClassifier(
    RelationalDecisionTreeClassifier(
        db, entity="customers", key=0, max_depth=4, max_conditions=2
    ),
    n_estimators=5,
    random_state=0,
)
print(f"{cross_val_score(bagging, X, y, cv=3).mean():.3f}")
```

<!-- output -->
```text
0.923
```

## Stacking a featurizer pipeline and a relational tree

```python
from sklearn.ensemble import StackingClassifier

stack = StackingClassifier(
    [
        (
            "boosting",
            make_pipeline(
                RelationalFeaturizer(
                    db,
                    entity="customers",
                    key="customer_id",
                    max_relationship_depth=1,
                    conditional=True,
                ),
                HistGradientBoostingClassifier(random_state=0),
            ),
        ),
        ("tree", tree),
    ],
    cv=3,
)
print(f"{cross_val_score(stack, X, y, cv=3).mean():.3f}")
```

<!-- output -->
```text
0.950
```

## Imbalanced classes

Relational trees accept `class_weight="balanced"`, and forests also
`"balanced_subsample"`, as in scikit-learn.

```python
balanced = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=4, class_weight="balanced"
)
print(
    f"{cross_val_score(balanced, X, y, cv=5, scoring='balanced_accuracy').mean():.3f}"
)
```

<!-- output -->
```text
0.901
```
