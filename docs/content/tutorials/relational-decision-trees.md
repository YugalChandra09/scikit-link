---
title: Relational decision trees
description: Fit decision trees whose splits are learned conditions on related tables, such as exists(orders[amount > 100 & type == 'express']), read the rules, explain one prediction and tune every parameter.
---

# Relational decision trees

**A relational decision tree asks questions about the related tables while it
grows. At each node it searches aggregates such as `count(orders[...])`, the
conditions inside the brackets and their thresholds, and keeps the question
that best separates the classes.** The result is a model you can read as a list
of rules in your own column names.

## Fit a tree

The same synthetic problem as in the previous tutorial: class 1 means at least
one express order above 100.

```python
from sklearn.model_selection import train_test_split
from sklink.datasets import make_relational_classification
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y = make_relational_classification(
    n_entities=1000, signal="conditional", random_state=0
)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

tree = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=3,
    max_conditions=2,
    random_state=0,
)
tree.fit(X_train, y_train)
print(f"test accuracy: {tree.score(X_test, y_test):.3f}")
print(export_text(tree))
```

<!-- output -->
```text
test accuracy: 0.996
|--- exists(orders[amount > 99.935 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 99.935 & type == 'express']) >  0.500
|   |--- class: 1
```

The tree needed one question. It learned the category, the threshold of 99.9
on the amount, and that "at least one" is what matters. No feature list was
written by hand.

## How many conditions to learn

`max_conditions` sets how many conditions a question can hold inside the
brackets: 0, 1 or 2. More conditions find interactions between columns of the
same row, at the cost of a larger search.

```python
for max_conditions in [0, 1, 2]:
    model = RelationalDecisionTreeClassifier(
        db,
        entity="customers",
        key="customer_id",
        max_depth=3,
        max_conditions=max_conditions,
        random_state=0,
    ).fit(X_train, y_train)
    print(max_conditions, f"{model.score(X_test, y_test):.3f}")
```

<!-- output -->
```text
0 0.652
1 0.928
2 0.996
```

With no conditions the tree only sees whole-table aggregates such as
`max(orders.amount)`. With one, it can ask about express orders or about large
orders, but not both at once. Two conditions find the rule.

## Read the rules

`export_text` follows the layout of `sklearn.tree.export_text`. Name the
classes and show how many training samples reached each leaf:

```python
print(export_text(tree, class_names=["regular", "target"], show_weights=True))
```

<!-- output -->
```text
|--- exists(orders[amount > 99.935 & type == 'express']) <= 0.500
|   |--- weights: [398.000, 0.000] class: regular
|--- exists(orders[amount > 99.935 & type == 'express']) >  0.500
|   |--- weights: [0.000, 352.000] class: target
```

A branch that ends in `or missing` receives the samples whose value is
missing, for example customers without orders when the aggregate is a mean.
The tree learns which side they go to.

## Explain one prediction

`explain` returns, for each sample, the questions on its path with the value
computed for that sample.

```python
from sklink.inspection import explain

for step in explain(tree, X_test.iloc[:1])[0]["path"]:
    print(
        step["expression"],
        step["operator"],
        step["threshold"],
        "| value:",
        step["value"],
    )
```

<!-- output -->
```text
exists(orders[amount > 99.935 & type == 'express']) <= 0.5 | value: 0.0
```

## Importances

`expression_importances_` gives the impurity-based importance of every
question, by canonical name. `aggregate_importances` groups them by table,
column, relationship or primitive.

```python
from sklink.inspection import aggregate_importances

print(tree.expression_importances_)
print(aggregate_importances(tree, by="column"))
```

<!-- output -->
```text
{"exists(orders[amount > 99.935 & type == 'express'])": 1.0}
{'orders.amount': 0.5, 'orders.type': 0.5}
```

## Regression

`RelationalDecisionTreeRegressor` takes the same parameters, without
`class_weight`, and predicts the mean target of each leaf.

```python
from sklink.datasets import make_relational_regression
from sklink.tree import RelationalDecisionTreeRegressor

db_r, X_r, y_r, formula = make_relational_regression(
    n_entities=800, signal="conditional", return_rule=True, random_state=0
)
print(formula)
regressor = RelationalDecisionTreeRegressor(
    db_r, entity="customers", key="customer_id", max_depth=3, max_conditions=2
).fit(X_r, y_r)
print(export_text(regressor, max_depth=1))
```

<!-- output -->
```text
count(orders[amount > 100.0 & type == 'express'])
|--- count(orders[amount > 99.94 & type == 'express']) <= 2.000
|   |--- mean(orders.amount[amount > 92.92 & type == 'express']) <= 100.000
|   |   |--- value: [-0.000]
|   |--- mean(orders.amount[amount > 92.92 & type == 'express']) >  100.000
|   |   |--- truncated branch of depth 2
|--- count(orders[amount > 99.94 & type == 'express']) >  2.000
|   |--- count(orders[amount > 100.2 & type == 'express']) <= 5.500
|   |   |--- truncated branch of depth 2
|   |--- count(orders[amount > 100.2 & type == 'express']) >  5.500
|   |   |--- truncated branch of depth 2
```

`max_depth` in `export_text` limits how much of the tree is printed; deeper
branches appear as `truncated branch of depth d`, as in scikit-learn.

## Without a database

With `database=None` the tree is a standard CART tree on the columns of `X`.
That makes it easy to compare the same model with and without the related
tables.

## Parameters at a glance

Tree shape and stopping rules work as in scikit-learn:

| Parameter | Default | What it does |
| --- | --- | --- |
| `criterion` | `"gini"` | `"gini"`, `"entropy"` or `"log_loss"`; `"squared_error"` for the regressor |
| `max_depth` | `None` | Maximum depth |
| `min_samples_split` | `2` | Minimum samples to split a node |
| `min_samples_leaf` | `1` | Minimum samples in each leaf |
| `min_weight_fraction_leaf` | `0.0` | Minimum fraction of the total sample weight in a leaf |
| `max_features` | `None` | Candidate groups tried at each node (see below) |
| `max_leaf_nodes` | `None` | Grow best-first with at most this many leaves |
| `min_impurity_decrease` | `0.0` | Minimum impurity decrease to split |
| `class_weight` | `None` | Class weights, or `"balanced"` (classifier only) |
| `random_state` | `None` | Seed for the sampling of `max_features` |

The relational search has its own parameters:

| Parameter | Default | What it does |
| --- | --- | --- |
| `database`, `entity`, `key`, `time` | `None` | As in the featurizer |
| `max_relationship_depth` | `2` | Relationships a path may follow |
| `primitives` | `"default"` | Aggregations of questions without conditions |
| `max_conditions` | `1` | Conditions learned inside an aggregate: 0, 1 or 2 |
| `max_bins` | `255` | Candidate thresholds per numeric expression, from quantiles |
| `max_condition_bins` | `32` | Candidate cuts per numeric condition column before refinement |
| `max_categories` | `32` | Most frequent categories tried in conditions |
| `allow_reverse_paths` | `False` | Allow paths through shared tables to other entities |
| `handle_unknown_entity` | `"error"` | `"error"` or `"empty"` for unknown keys |

`max_features` samples **groups** rather than single features: a column of
`X`, or one related table with one of its columns. Wide tables therefore do not
dominate the sampling.

Only aggregates that can be computed from running sums, such as `count`,
`sum`, `mean`, `exists` and `proportion`, carry learned conditions. Other
primitives, such as `mode` or `nunique`, are asked about without conditions.

Next: [relational random forests](./relational-random-forests) average many
such trees.
