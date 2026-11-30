---
title: Tune relational gradient boosting
description: "How learning rate, number of trees, depth, subsampling, L2 regularization and early stopping change scikit-link's relational gradient boosting."
---

# Tune relational gradient boosting

**Gradient boosting adds shallow relational trees one after another, so its
parameters trade the size of each step against the number of steps. Fix the
reach and the questions first, then tune the size of the trees together with
the learning rate and the number of trees, then subsampling and L2.** The relational parameters, such as
`max_relationship_depth` and `max_conditions`, work as in
[trees and forests](./tune-trees-and-forests#reach). Read
[where to start](./tuning) first for the order of the steps.

## Setup

```python
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalGradientBoostingClassifier

db, X, y = make_relational_classification(
    400, signal="mixed", n_noise_tables=2, random_state=0
)
cv = StratifiedKFold(3, shuffle=True, random_state=0)


def curve(model, name, values):
    train, test = validation_curve(
        model, X, y, param_name=name, param_range=values, cv=cv, n_jobs=-1
    )
    for value, a, b in zip(values, train.mean(1), test.mean(1)):
        print(f"{name}={value!s:<6} train {a:.3f}  test {b:.3f}")


# 30 trees instead of the default 100 keep this guide quick to run.
boosting = RelationalGradientBoostingClassifier(
    db, entity="customers", key="customer_id", n_estimators=30, random_state=0
)
```

To run in a few minutes, the examples use 400 samples, 30 trees and two or
three values per parameter. On your own data, search wider ranges with more
values, such as those [at the end of this page](#ranges), and choose the number of trees with a validation split that matches deployment: a wider search usually finds better
settings, at the cost of more fits.

## Learning rate and number of trees {#learning-rate}

Each tree's contribution is multiplied by `learning_rate`. A smaller rate
needs more trees to reach the same training loss and usually generalizes
better; halving the rate needs about twice the trees. With a fixed 30
trees, as here, a small rate may stop before it catches up, so compare rates with
early stopping, as in the next section.

```python
curve(boosting, "learning_rate", [0.03, 0.1, 0.3])
```

<!-- output -->
```text
learning_rate=0.03   train 0.978  test 0.938
learning_rate=0.1    train 1.000  test 0.950
learning_rate=0.3    train 1.000  test 0.940
```

## Stop early instead of searching the number of trees {#early-stopping}

With `n_iter_no_change`, the model holds out `validation_fraction` of the
training samples and stops when their loss has not improved by `tol` for
`n_iter_no_change` iterations, so a large `n_estimators` costs only the
trees it needs. `n_estimators_` says how many iterations it fitted. The
held-out rows are a random split of the rows of `X`, stratified for the
classifier: with cutoffs or several rows per entity, they can share entities or
periods with the training rows. An outer `TemporalCutoffSplit` orders the folds,
but each call to `fit` still makes this internal split at random. For dated
samples, [select the stages on chronological folds](#chronological-stages).

```python
early = RelationalGradientBoostingClassifier(
    db,
    entity="customers",
    key="customer_id",
    learning_rate=0.1,
    n_estimators=1000,
    n_iter_no_change=10,
    random_state=0,
).fit(X, y)
print(early.n_estimators_)
```

<!-- output -->
```text
55
```

## Select the number of stages on chronological folds {#chronological-stages}

Set `n_iter_no_change=None` and reserve the latest cutoff for a single final
evaluation. Here the same customers return each quarter. The model reads orders
strictly before each cutoff. Treat each synthetic label as available at its cutoff.
For labels observed later, set the splitter's
[label horizon](../tutorials/time-and-cutoffs#gaps-and-label-horizons)
and exclude training labels that would still be unknown at the final cutoff.

Fit the largest candidate once per fold. Its staged probabilities let each
candidate see the same validation rows. Select the lowest mean log loss,
breaking ties in favor of fewer stages, then refit on all earlier cutoffs.

```python
import numpy as np
from sklearn.metrics import log_loss
from sklink.model_selection import TemporalCutoffSplit

history, dated, labels = make_relational_classification(
    40, signal="child_categorical", with_time=True, n_cutoffs=5, random_state=0
)
latest = dated["cutoff"].max()
past = dated["cutoff"] < latest
development, target = dated.loc[past], np.asarray(labels)[past]
candidates = (2, 4, 8)
losses = {n: [] for n in candidates}


def model(stages):
    return RelationalGradientBoostingClassifier(
        history,
        entity="customers",
        key="customer_id",
        time="cutoff",
        n_estimators=stages,
        n_iter_no_change=None,
        max_depth=2,
        random_state=0,
    )


splitter = TemporalCutoffSplit(time="cutoff", n_splits=2)
for train, valid in splitter.split(development):
    assert (
        development.iloc[train]["cutoff"].max()
        < development.iloc[valid]["cutoff"].min()
    )
    fitted = model(max(candidates)).fit(development.iloc[train], target[train])
    for n, proba in enumerate(fitted.staged_predict_proba(development.iloc[valid]), 1):
        if n in losses:
            losses[n].append(log_loss(target[valid], proba, labels=fitted.classes_))

chosen = min(candidates, key=lambda n: (np.mean(losses[n]), n))
final = model(chosen).fit(development, target)
test_proba = final.predict_proba(dated.loc[~past])
test_loss = log_loss(np.asarray(labels)[~past], test_proba, labels=final.classes_)
print(f"{chosen} stages, final log loss {test_loss:.3f}")
```

<!-- output -->
```text
8 stages, final log loss 0.269
```

## Size of each tree {#size}

`max_depth` (default 3) sets how many questions combine in one step: depth 2
captures pairs of signals, depth 3 triples. `max_leaf_nodes` grows the tree
best-first instead, and `min_samples_leaf` keeps leaves from fitting a few
samples. With Newton trees, `min_weight_fraction_leaf` counts each sample by
its weight times its Hessian, so it bounds a leaf's share of the total
Hessian weight: a relative form of XGBoost's `min_child_weight`, on top of
`min_samples_leaf`.

```python
curve(boosting, "max_depth", [2, 3, 5])
curve(boosting, "min_samples_leaf", [1, 10, 40])
```

<!-- output -->
```text
max_depth=2      train 0.990  test 0.937
max_depth=3      train 1.000  test 0.950
max_depth=5      train 1.000  test 0.858
min_samples_leaf=1      train 1.000  test 0.950
min_samples_leaf=10     train 0.999  test 0.945
min_samples_leaf=40     train 0.994  test 0.950
```

## Subsampling and L2 regularization {#regularization}

`subsample` below 1.0 fits each tree on a random share of the samples, which
adds randomness like a forest's bootstrap. `l2_regularization` shrinks the
leaf values of the Newton trees towards zero, more for leaves with few
or confidently predicted samples, and a node splits only when its penalized
gain is positive.

```python
curve(boosting, "subsample", [0.5, 0.8, 1.0])
curve(boosting, "l2_regularization", [0.0, 1.0, 10.0])
```

<!-- output -->
```text
subsample=0.5    train 0.997  test 0.908
subsample=0.8    train 1.000  test 0.940
subsample=1.0    train 1.000  test 0.950
l2_regularization=0.0    train 1.000  test 0.950
l2_regularization=1.0    train 1.000  test 0.942
l2_regularization=10.0   train 0.999  test 0.943
```

The default stays at 0 because no penalty won consistently in our checks.
On RelBench F1 (three seeds, validation split), a penalty of 10 raised the
top 3 AUC from 0.853 to 0.861 and left the DNF AUC and the position MAE
where they were, while on synthetic data 1 and 10 moved the scores either
way by less than their spread across seeds. It costs no fit time, so it is
worth a place in a search, with values such as 1 and 10.

## Conditions and their penalty {#conditions}

Boosting fits many small trees to residuals, so a condition that only fits
noise costs more than in a single tree. `condition_penalty` (default 2 for
boosting) makes each learned condition pay the gain it would make by chance,
and `max_conditions` caps how many conditions one aggregate combines. On
small or noisy data, try a higher penalty or `max_conditions=0`.

```python
curve(boosting, "condition_penalty", [0, 2, 6])
curve(boosting, "max_conditions", [0, 2])
```

<!-- output -->
```text
condition_penalty=0      train 1.000  test 0.907
condition_penalty=2      train 1.000  test 0.950
condition_penalty=6      train 1.000  test 0.880
max_conditions=0      train 0.961  test 0.748
max_conditions=2      train 1.000  test 0.950
```

## Leaf weights of related rows {#leaf-weights}

`leaf_weights=2` adds a Relboost-style question, as in getML: each tree fits
a small tree of that depth over the rows each path reaches, on the
working responses of a random half of its samples, and asks about the sum or
the mean of the leaf weights of each sample's rows, such as
`mean_weights(orders: +0.4 [type == 'pickup'] -0.1 [type in ('economy', 'express', 'standard')])`. One
question then combines several filters of the same rows, where a learned
condition holds at most two. Each split of the small tree pays
`condition_penalty` like a learned condition. It is off by default: over
three seeds it raised the AUC on PKDD'99 loans from 0.921 to 0.924 and on a
synthetic ratio task from 0.936 to 0.945, left seven other synthetic tasks
unchanged, and moved RelBench F1 driver DNF by one seed up and one down.
Compare it with your own validation split; it fits about 10% slower.

## Newton or gradient trees {#criterion}

With the default `criterion="newton"`, each tree uses the gradient and the
Hessian of the loss, as XGBoost and LightGBM do.
`criterion="squared_error"` chooses the splits on the gradient alone and
then sets each leaf to a Newton step, as scikit-learn's
`GradientBoostingClassifier` does. `l2_regularization` needs
`criterion="newton"`.

```python
curve(boosting, "criterion", ["newton", "squared_error"])
```

<!-- output -->
```text
criterion=newton train 1.000  test 0.950
criterion=squared_error train 1.000  test 0.950
```

## Where to start a search {#ranges}

| Parameter | Default | Range to search | Notes |
| --- | --- | --- | --- |
| `learning_rate` | `0.1` | 0.02 to 0.3, log scale | Smaller with more trees |
| `n_estimators` | `100` | Large with early stopping, or a fixed grid | For time-ordered data use chronological validation |
| `max_depth` | `3` | 2 to 6 | |
| `min_samples_leaf` | `1` | 1 to 50 | |
| `subsample` | `1.0` | 0.5 to 1.0 | |
| `l2_regularization` | `0.0` | 1e-8 to 10, log scale | Needs `criterion="newton"`, and the squared error loss for the regressor |
| `condition_penalty` | `2.0` | 0 to 6 | Higher on small or noisy data |
| `max_conditions` | `2` | 0 to 2 | |
| `leaf_weights` | `0` | 0 or 2 | Off by default; compare it on your own validation split |
| `max_features` | `None` | 0.3 to 1.0 | Mostly a speed setting: faster, usually a little less accurate |
| `max_search_samples` | `2000` | 1000 to 5000, or `None` | A speed setting that only acts on nodes with more samples; `None` searches on all of them |

## Next steps

- [Tune trees and forests](./tune-trees-and-forests)
- [Relational gradient boosting](../tutorials/relational-gradient-boosting)
  for losses, staged predictions and explanations.
