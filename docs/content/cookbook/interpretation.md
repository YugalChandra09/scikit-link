---
title: "Cookbook: interpretation"
description: Recipes to turn scikit-link models into tables you can share - importances as a DataFrame, the tables a model depends on, the most important featurizer columns, explanations for a batch of customers and rules exported to JSON.
---

# Interpretation

**These recipes turn what a model learned into tables and files you can share
with the people who own the data.** The
[inspect and explain tutorial](../tutorials/inspect-and-explain) describes each
function.

```python
import pandas as pd
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier

db, X, y = make_relational_classification(
    n_entities=600, signal="mixed", random_state=0
)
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

## Importances as a DataFrame

```python
from sklink.inspection import aggregate_importances

importances = pd.Series(aggregate_importances(forest), name="importance")
print(importances.head(5).round(3))
```

<!-- output -->
```text
x_root_1                                                         0.222
proportion(orders[type == 'pickup'])                             0.032
mean(orders.amount[amount > 103.32 & type == 'express'])         0.013
mean(orders.amount[amount > 88.84 & type == 'express'])          0.013
proportion(orders[noise_child_2 <= 1.428 & type == 'pickup'])    0.013
Name: importance, dtype: float64
```

## Which tables and columns does a model need?

Useful before a schema change upstream: list the distinct tables and columns
the fitted model reads.

```python
from sklink.inspection import describe_expressions

expressions = pd.DataFrame(describe_expressions(forest))
print(expressions["table"].value_counts())
print(sorted(set(expressions["column"].dropna())))
```

<!-- output -->
```text
table
orders         329
customers        4
order_items      3
Name: count, dtype: int64
['amount', 'noise_child_0', 'noise_child_2', 'noise_root_0', 'noise_root_1', 'quantity', 'x_root_0', 'x_root_1']
```

## Most important featurizer columns

For a featurizer pipeline, use permutation importance on held-out data over
the **output** of the featurizer: transform once, then permute the columns.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklink.feature_extraction import RelationalFeaturizer

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
featurizer = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    max_relationship_depth=1,
    conditional=True,
).fit(X_train)
model = HistGradientBoostingClassifier(random_state=0).fit(
    featurizer.transform(X_train), y_train
)
result = permutation_importance(
    model, featurizer.transform(X_test), y_test, n_repeats=5, random_state=0
)
top = pd.Series(result.importances_mean, index=featurizer.get_feature_names_out())
print(top.sort_values(ascending=False).head(3).round(3))
```

<!-- output -->
```text
mean(orders.amount[type == 'express'])    0.228
proportion(orders[type == 'pickup'])      0.225
x_root_1                                  0.196
dtype: float64
```

## Explanations for a batch of customers

`explain` returns JSON-ready dictionaries. Flatten them into a DataFrame to
review or store them.

```python
from sklink.inspection import explain

rows = [
    {
        "customer_id": X["customer_id"].iloc[item["sample"]],
        "probability": round(item["value"][1], 3),
        "main_reason": item["contributions"][0]["expression"],
    }
    for item in explain(forest, X, max_samples=4)
]
print(pd.DataFrame(rows))
```

<!-- output -->
```text
   customer_id  probability                           main_reason
0            0        0.967                              x_root_1
1            1        0.033                              x_root_1
2            2        1.000  proportion(orders[type == 'pickup'])
3            3        1.000  proportion(orders[type == 'pickup'])
```

## Rules to JSON

```python
import json

from sklink.inspection import export_json

export_json(forest, "forest.json")
with open("forest.json") as file:
    description = json.load(file)
print(description["estimator"], len(description["estimators"]), "trees")
```

<!-- output -->
```text
RelationalRandomForestClassifier 30 trees
```
