---
title: "Cookbook: evaluation and tuning"
description: Recipes to measure what related tables add, cross-validate with several rows per entity, run a randomized search over a relational forest and compare the featurizer with relational trees.
---

# Evaluation and tuning

**Measure before you tune: first check how much the related tables add over
the entity table alone, then search the parameters that matter.** The
[model selection tutorial](../tutorials/model-selection) explains the
reasoning.

## How much do the related tables add?

Fit the same model on the columns of the entity table only, and with the
database. `include` keeps only the expressions that read the entity table.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer

db, X, y = make_relational_classification(
    n_entities=800, signal="mixed", random_state=0
)


def score(**params):
    pipe = make_pipeline(
        RelationalFeaturizer(
            db,
            entity="customers",
            key="customer_id",
            max_relationship_depth=1,
            **params,
        ),
        HistGradientBoostingClassifier(random_state=0),
    )
    return cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean()


print(f"entity table only {score(include=['customers']):.3f}")
print(f"with orders       {score(conditional=True):.3f}")
```

<!-- output -->
```text
entity table only 0.911
with orders       0.991
```

## Several rows per entity

When the same customer appears in several rows of `X`, for example at
different cutoffs, keep all its rows in the same fold with `GroupKFold`.
Without time ordering, use it only when the rows do not depend on each other
over time; otherwise use `TemporalCutoffSplit`.

```python
import warnings

from sklearn.model_selection import GroupKFold
from sklink.tree import RelationalDecisionTreeClassifier

db_t, X_t, y_t = make_relational_classification(
    n_entities=300, with_time=True, n_cutoffs=3, random_state=0
)
tree = RelationalDecisionTreeClassifier(
    db_t, entity="customers", key="customer_id", time="cutoff", max_depth=3
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    scores = cross_val_score(
        tree, X_t, y_t, cv=GroupKFold(5), groups=X_t["customer_id"]
    )
print(f"{scores.mean():.3f}")
```

<!-- output -->
```text
0.999
```

## Randomized search over a relational forest

```python
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklink.ensemble import RelationalRandomForestClassifier

forest = RelationalRandomForestClassifier(
    db,
    entity="customers",
    key="customer_id",
    n_estimators=30,
    n_jobs=-1,
    random_state=0,
)
search = RandomizedSearchCV(
    forest,
    {
        "max_features": [0.3, 0.5, None],
        "max_conditions": [1, 2],
        "min_samples_leaf": randint(1, 20),
    },
    n_iter=4,
    cv=3,
    scoring="roc_auc",
    random_state=0,
)
search.fit(X, y)
print(search.best_params_)
print(f"{search.best_score_:.3f}")
```

<!-- output -->
```text
{'max_conditions': 1, 'max_features': 0.5, 'min_samples_leaf': 1}
0.975
```

## Featurizer or relational tree?

Compare both on the same folds. The featurizer with gradient boosting is often
the stronger model; the tree gives rules you can read.

```python
from sklearn.model_selection import StratifiedKFold

folds = StratifiedKFold(5, shuffle=True, random_state=0)
candidates = {
    "featurizer + boosting": make_pipeline(
        RelationalFeaturizer(
            db,
            entity="customers",
            key="customer_id",
            max_relationship_depth=1,
            conditional=True,
        ),
        HistGradientBoostingClassifier(random_state=0),
    ),
    "relational tree": RelationalDecisionTreeClassifier(
        db,
        entity="customers",
        key="customer_id",
        max_depth=4,
        max_conditions=2,
        min_samples_leaf=10,
    ),
}
for name, model in candidates.items():
    print(
        f"{name:22} {cross_val_score(model, X, y, cv=folds, scoring='roc_auc').mean():.3f}"
    )
```

<!-- output -->
```text
featurizer + boosting  0.991
relational tree        0.964
```
