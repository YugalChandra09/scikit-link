---
title: Model selection and hyperparameter search
description: Cross-validate and tune scikit-link models with GridSearchCV, Pipeline parameters, StratifiedKFold and GroupKFold, without copying the database or leaking information between folds.
---

# Model selection and hyperparameter search

**scikit-link estimators are ordinary scikit-learn estimators: `X` has one row
per sample and the database is a hyperparameter. `cross_val_score`,
`cross_validate`, `GridSearchCV` and the other model selection tools work
without wrappers.** This tutorial tunes a pipeline and a tree, and explains
why it is safe.

## Why it is safe

- **The database is never copied.** `clone` returns an estimator that points at
  the same `Database` object, so a search with hundreds of candidates does not
  duplicate your tables.
- **Each fold learns only from its training samples.** Category vocabularies,
  bins and conditions are computed in `fit` from the rows reachable from the
  samples of that fold.

```python
from sklearn.base import clone
from sklink.datasets import make_relational_classification
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y = make_relational_classification(
    n_entities=800, signal="mixed", random_state=1
)
tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", random_state=0
)
print(clone(tree).database is db)
```

<!-- output -->
```text
True
```

## Tune a pipeline

Name the steps of the pipeline and address their parameters with `step__name`.
Featurizer parameters, such as `conditional`, are searched like any other.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklink.feature_extraction import RelationalFeaturizer

pipe = Pipeline(
    [
        (
            "features",
            RelationalFeaturizer(
                db, entity="customers", key="customer_id", max_relationship_depth=1
            ),
        ),
        ("model", HistGradientBoostingClassifier(random_state=0)),
    ]
)
search = GridSearchCV(
    pipe,
    {"features__conditional": [False, True], "model__learning_rate": [0.05, 0.1]},
    cv=StratifiedKFold(5, shuffle=True, random_state=0),
    scoring="roc_auc",
)
search.fit(X, y)
print(search.best_params_)
print(f"ROC AUC {search.best_score_:.3f}")
```

<!-- output -->
```text
{'features__conditional': True, 'model__learning_rate': 0.1}
ROC AUC 0.989
```

## Tune a relational tree

The parameters that matter most for a relational tree are `max_depth`,
`max_conditions` and `min_samples_leaf`.

```python
search = GridSearchCV(
    tree,
    {"max_depth": [2, 4, 6], "max_conditions": [1, 2], "min_samples_leaf": [1, 10]},
    cv=5,
    scoring="roc_auc",
)
search.fit(X, y)
print(search.best_params_)
print(f"ROC AUC {search.best_score_:.3f}")
```

<!-- output -->
```text
{'max_conditions': 2, 'max_depth': 4, 'min_samples_leaf': 10}
ROC AUC 0.969
```

For forests, add `max_features` to the grid. `RandomizedSearchCV` and the
successive halving searches work the same way.

## Several metrics at once

```python
from sklearn.model_selection import cross_validate

scores = cross_validate(
    search.best_estimator_, X, y, cv=5, scoring=["accuracy", "roc_auc"]
)
for name in ["test_accuracy", "test_roc_auc"]:
    print(f"{name}: {scores[name].mean():.3f}")
```

<!-- output -->
```text
test_accuracy: 0.932
test_roc_auc: 0.969
```

## Choosing the splitter

| Your data | Splitter |
| --- | --- |
| One row per entity, no time | `KFold` or `StratifiedKFold` |
| Several rows per entity, no time | `GroupKFold(n_splits)` with `groups=X["customer_id"]` |
| Samples with cutoffs | `TemporalCutoffSplit`, see [time and cutoffs](./time-and-cutoffs) |

With several rows per entity, keep all the rows of an entity in the same fold.
Otherwise the model sees the same customer in training and in test, and the
score is too optimistic.

## Meta-estimators

Because the relational estimators follow the scikit-learn API, they also work
inside `BaggingClassifier`, `CalibratedClassifierCV`, `StackingClassifier`,
`VotingClassifier` and `permutation_importance`. The
[cookbook](../cookbook/pipelines) has examples.

Next: [inspect and explain](./inspect-and-explain) what a model learned.
