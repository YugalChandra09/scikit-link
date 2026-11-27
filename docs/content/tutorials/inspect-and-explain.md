---
title: Inspect and explain relational models
description: Read what a scikit-link model learned - list the expressions it reads, group importances by table or column, explain individual predictions and export trees and forests to JSON.
---

# Inspect and explain relational models

**`sklink.inspection` answers three questions about a fitted model: which
tables and columns does it read, which of them matter, and why did it predict
this for that sample.** Every answer uses canonical names, so it can be checked
by the people who own the data.

```python
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y = make_relational_classification(
    n_entities=600, signal="mixed", random_state=0
)
tree = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=3,
    max_conditions=2,
    random_state=0,
).fit(X, y)
forest = RelationalRandomForestClassifier(
    db,
    entity="customers",
    key="customer_id",
    n_estimators=30,
    max_features=0.5,
    max_conditions=2,
    n_jobs=-1,
    random_state=0,
).fit(X, y)
```

## What a model reads

`describe_expressions` lists every expression of a featurizer, tree or forest
with its kind, primitive, table, path, column and conditions. Use it to audit
dependencies, for example before a column is removed upstream.

```python
from sklink.inspection import describe_expressions

for item in describe_expressions(tree):
    print(
        item["kind"], "|", item["table"], "|", item["column"], "|", item["conditions"]
    )
```

<!-- output -->
```text
aggregate | orders | None | [{'column': 'noise_child_2', 'op': '>', 'value': -1.6165}, {'column': 'type', 'op': '==', 'value': 'pickup'}]
aggregate | orders | None | [{'column': 'amount', 'op': '>', 'value': 99.04}, {'column': 'type', 'op': '==', 'value': 'express'}]
aggregate | orders | None | [{'column': 'amount', 'op': '>', 'value': 115.5}]
attribute | customers | x_root_1 | []
aggregate | orders | amount | [{'column': 'amount', 'op': '>', 'value': 82.94}, {'column': 'type', 'op': '==', 'value': 'express'}]
aggregate | orders | amount | [{'column': 'amount', 'op': '<=', 'value': 77.66}]
```

## Rules as text

```python
from sklink.inspection import export_text

print(export_text(tree, decimals=1))
```

<!-- output -->
```text
|--- proportion(orders[noise_child_2 > -1.6165 & type == 'pickup']) <= 0.1 or missing
|   |--- proportion(orders[amount > 99.04 & type == 'express']) <= 0.1
|   |   |--- count(orders[amount > 115.5]) <= 9.5
|   |   |   |--- class: 0
|   |   |--- count(orders[amount > 115.5]) >  9.5
|   |   |   |--- class: 1
|   |--- proportion(orders[amount > 99.04 & type == 'express']) >  0.1
|   |   |--- x_root_1 <= -0.2
|   |   |   |--- class: 1
|   |   |--- x_root_1 >  -0.2
|   |   |   |--- class: 0
|--- proportion(orders[noise_child_2 > -1.6165 & type == 'pickup']) >  0.1
|   |--- mean(orders.amount[amount > 82.94 & type == 'express']) <= 98.8 or missing
|   |   |--- x_root_1 <= 0.1
|   |   |   |--- class: 1
|   |   |--- x_root_1 >  0.1
|   |   |   |--- class: 0
|   |--- mean(orders.amount[amount > 82.94 & type == 'express']) >  98.8
|   |   |--- mean(orders.amount[amount <= 77.66]) <= 76.0
|   |   |   |--- class: 1
|   |   |--- mean(orders.amount[amount <= 77.66]) >  76.0
|   |   |   |--- class: 0
```

## Importances, grouped

`aggregate_importances` shares the importance of each expression among its
parts, so the totals are comparable whatever you group by: `"expression"`,
`"table"`, `"column"`, `"relationship"` or `"primitive"`.

```python
from sklink.inspection import aggregate_importances

for by in ["table", "primitive"]:
    groups = aggregate_importances(forest, by=by)
    print(by, {name: round(value, 2) for name, value in list(groups.items())[:4]})
```

<!-- output -->
```text
table {'orders': 0.77, 'customers': 0.23, 'order_items': 0.0}
primitive {'mean': 0.42, 'attribute': 0.23, 'proportion': 0.22, 'exists': 0.05}
```

`normalize=False` returns the raw mean decrease in impurity, weighted by the
fraction of samples of each node, as scikit-learn computes it before
normalizing.

## Permutation importance

Impurity-based importances are computed on the training data. Permutation
importance on held-out data is less biased. It permutes the columns of `X`,
so give the model `X` with the columns you want to measure.

```python
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=3,
    max_conditions=2,
    random_state=0,
).fit(X_train, y_train)
result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=0)
print(f"customer_id: {result.importances_mean[0]:.3f}")
```

<!-- output -->
```text
customer_id: 0.435
```

Permuting the key gives each sample the related rows of another customer, so
its importance measures how much the model relies on the related tables as a
whole.

## Explain predictions

`explain` returns one JSON-ready dictionary per sample. For a tree, it is the
path from the root to the leaf with the value of each expression for that
sample. For a forest, it is the expressions used across the trees, weighted by
their contribution.

```python
from sklink.inspection import explain

sample = explain(tree, X.iloc[:1])[0]
print("prediction:", sample["prediction"], [round(p, 3) for p in sample["value"]])
for step in sample["path"]:
    print(f"  {step['expression']} = {step['value']:.2f} -> {step['branch']}")

sample = explain(forest, X.iloc[:1])[0]
for item in sample["contributions"][:3]:
    print(
        f"  {item['contribution']:.2f} {item['expression']} ({item['n_trees']} trees)"
    )
```

<!-- output -->
```text
prediction: 1 [0.006, 0.994]
  proportion(orders[noise_child_2 > -1.6165 & type == 'pickup']) = 0.44 -> right
  mean(orders.amount[amount > 82.94 & type == 'express']) = 108.11 -> right
  mean(orders.amount[amount <= 77.66]) = 60.73 -> left
  0.08 x_root_1 (10 trees)
  0.05 proportion(orders[type == 'pickup']) (6 trees)
  0.03 proportion(orders[noise_child_2 <= 1.428 & type == 'pickup']) (2 trees)
```

`max_samples` (default 10) limits how many rows are explained. `explain` is
the only function that returns values computed from your data, because it is
asked to, and it never logs them.

## Export to JSON

`export_dict` and `export_json` describe a fitted tree or forest with JSON
types only: the schema, the expressions with their definitions, and every
node with its threshold or categories. The description is complete enough to
reimplement `predict` in another language, and holds no training data beyond
thresholds, category labels and sample counts.

```python
from sklink.inspection import export_dict

description = export_dict(tree)
print(sorted(description))
root = description["nodes"][0]
print(root["expression_name"], root["threshold"])
```

<!-- output -->
```text
['classes', 'entity', 'estimator', 'expressions', 'format_version', 'nodes', 'params', 'schema', 'sklink_version', 'task', 'visibility']
proportion(orders[noise_child_2 > -1.6165 & type == 'pickup']) 0.095
```

It is a one-way export. To save a model and load it again, use pickle, as
shown in [save and deploy](./save-and-deploy).

## Functions at a glance

| Function | Works with | Returns |
| --- | --- | --- |
| `describe_expressions` | Featurizer, tree, forest | What each expression reads |
| `export_text` | Tree | Rules as text, like `sklearn.tree.export_text` |
| `aggregate_importances` | Tree, forest | Importances grouped by table, column, relationship or primitive |
| `explain` | Tree, forest | Decision path or contributions per sample |
| `export_dict`, `export_json` | Tree, forest | A JSON description of the fitted model |

All of them accept a `Pipeline` that ends with the model, or a fitted search
whose `best_estimator_` is one.

Next: [save and deploy](./save-and-deploy) a fitted model.
