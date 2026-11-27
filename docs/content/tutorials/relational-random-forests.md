---
title: Relational random forests
description: Train random forests of relational decision trees in Python, estimate accuracy out of bag, choose max_features and max_conditions, run in parallel and group importances by table.
---

# Relational random forests

**A relational random forest averages many relational decision trees, each
grown on a bootstrap sample of `X`. It is usually more accurate and more
stable than one tree, and it keeps the readable questions: importances and
explanations still use canonical names.** Candidate expressions are computed
once and shared by all the trees.

## A harder problem

`signal="mixed"` builds a label from a majority vote of three rules: one on
columns of the customer, one on the share of pickup orders and one on large
express orders. Five percent of the labels are flipped, and two extra tables
carry only noise.

```python
from sklearn.model_selection import train_test_split
from sklink.datasets import make_relational_classification

db, X, y, rule = make_relational_classification(
    n_entities=1000,
    signal="mixed",
    flip_y=0.05,
    n_noise_tables=2,
    return_rule=True,
    random_state=0,
)
print(rule)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
```

<!-- output -->
```text
(-1.7 * x_root_0 + 1.1 * x_root_1 >= -0.17) + (proportion(orders[type == 'pickup']) >= 0.14) + (count(orders[amount > 100.0 & type == 'express']) >= 1) >= 2
```

## One tree against a forest

```python
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_conditions=2,
    min_samples_leaf=5,
    random_state=0,
).fit(X_train, y_train)

forest = RelationalRandomForestClassifier(
    db,
    entity="customers",
    key="customer_id",
    n_estimators=50,
    max_features=None,
    max_conditions=2,
    min_samples_leaf=3,
    oob_score=True,
    n_jobs=-1,
    random_state=0,
).fit(X_train, y_train)

print(f"tree   {tree.score(X_test, y_test):.3f}")
print(
    f"forest {forest.score(X_test, y_test):.3f}  (out of bag {forest.oob_score_:.3f})"
)
```

<!-- output -->
```text
tree   0.900
forest 0.928  (out of bag 0.905)
```

`oob_score=True` scores each training sample with the trees that did not draw
it, an estimate of accuracy that costs no extra data. Pass a callable, such as
a metric from `sklearn.metrics`, to use another score.

## Choose `max_features`

At each node, a tree of the forest tries `max_features` candidate **groups**:
a column of `X`, or a related table with one of its columns. The classifier
defaults to `"sqrt"`, as in scikit-learn. Relational data often has few
informative groups among many, so trying more of them per node helps.

```python
for max_features in ["sqrt", 0.5]:
    model = RelationalRandomForestClassifier(
        db,
        entity="customers",
        key="customer_id",
        n_estimators=50,
        max_features=max_features,
        max_conditions=2,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=0,
    ).fit(X_train, y_train)
    print(max_features, f"{model.score(X_test, y_test):.3f}")
```

<!-- output -->
```text
sqrt 0.824
0.5 0.912
```

Tune it together with `max_conditions` in a search, as shown in
[model selection](./model-selection). `None` tries every group: the slowest
option, and the most accurate on this problem.

## Importances by table

`aggregate_importances` sums the importances of all the questions by table,
column, relationship or primitive. The noise tables get little weight.

```python
from sklink.inspection import aggregate_importances

for table, importance in aggregate_importances(forest, by="table").items():
    print(f"{table:12} {importance:.3f}")
```

<!-- output -->
```text
orders       0.657
customers    0.281
noise_1      0.035
noise_0      0.028
```

Impurity-based importances are computed on training data and favour
expressions with many possible cuts. For a less biased view, use
`sklearn.inspection.permutation_importance` on held-out data: it works with
every relational estimator, over the columns of `X`.

## Explain a prediction of the forest

For a forest, `explain` lists the expressions the sample's paths use across
the trees, weighted by how much each one contributed.

```python
from sklink.inspection import explain

explanation = explain(forest, X_test.iloc[:1])[0]
print("probabilities:", [round(p, 3) for p in explanation["value"]])
for item in explanation["contributions"][:3]:
    print(f"{item['contribution']:.2f}  {item['expression']} = {item['value']}")
```

<!-- output -->
```text
probabilities: [0.962, 0.038]
0.12  proportion(orders[type == 'pickup']) = 0.0
0.03  proportion(orders[amount > 42.8 & type == 'pickup']) = 0.0
0.03  mean(orders.amount[amount > 100.86 & type == 'express']) = None
```

## Parallel and reproducible

`n_jobs` grows trees in parallel worker processes. Results do not depend on it: with the
same `random_state`, `n_jobs=1` and `n_jobs=-1` give the same forest.
`verbose` prints the progress of the parallel loop.

## Regression

`RelationalRandomForestRegressor` has the same parameters without
`class_weight`. Its `criterion` is `"squared_error"`, `max_features` defaults
to `1.0` as in scikit-learn, and `oob_score_` is an R².

## Parameters at a glance

The forest accepts every parameter of the
[relational tree](./relational-decision-trees), plus:

| Parameter | Default | What it does |
| --- | --- | --- |
| `n_estimators` | `100` | Number of trees |
| `max_features` | `"sqrt"` (classifier), `1.0` (regressor) | Candidate groups tried at each node |
| `bootstrap` | `True` | Draw a bootstrap sample of `X` for each tree |
| `max_samples` | `None` | Size of each bootstrap sample (all rows when `None`) |
| `oob_score` | `False` | Score on the rows each tree did not draw; `True` or a callable |
| `class_weight` | `None` | `"balanced"`, `"balanced_subsample"` or a dict (classifier only) |
| `n_jobs` | `None` | Trees grown in parallel worker processes |
| `random_state` | `None` | Seed for bootstrapping and `max_features` sampling |
| `verbose` | `0` | Verbosity of the parallel loop |

Fitted forests expose `estimators_` (the trees), `estimators_samples_` (the
rows each tree drew), `expressions_`, `expression_importances_` and
`feature_importances_`, plus `oob_score_` and `oob_decision_function_`
(classifier) or `oob_prediction_` (regressor) when `oob_score` is set.

Next: [time and cutoffs](./time-and-cutoffs), for data that arrives over time.
