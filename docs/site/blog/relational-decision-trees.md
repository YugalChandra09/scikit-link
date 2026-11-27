---
title: "Relational decision trees: splits that learn conditions on related tables"
description: How relational decision trees work, why they find interactions that flattened features miss, and how to fit, read and tune them in Python with scikit-link.
date: 2026-11-27
---

# Relational decision trees: splits that learn conditions on related tables

**A relational decision tree is a decision tree whose questions can aggregate
rows of related tables, such as "does the customer have an express order above
100?". The aggregate, the conditions inside it and their thresholds are all
learned while the tree grows.** That lets it find interactions between columns
of the same related row, which flattened features only capture if someone
wrote them by hand.

## The idea in one example

A standard decision tree on a flattened table can only ask about columns that
exist: `max(amount)`, `count(express orders)`. If the label depends on express
orders **that are also** large, neither column separates the classes, because
the information about which order was express and which was large is gone
after aggregation.

A relational tree keeps the rows. At each node it considers questions of the
form

```text
primitive(table[condition & condition]) <= threshold
```

and searches the primitive, the conditions and the threshold together.

## See it on data with a known rule

```python
from sklearn.model_selection import train_test_split
from sklink.datasets import make_relational_classification
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y, rule = make_relational_classification(
    n_entities=1000, signal="conditional", return_rule=True, random_state=0
)
print("rule:", rule)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

for max_conditions in [0, 1, 2]:
    tree = RelationalDecisionTreeClassifier(
        db,
        entity="customers",
        key="customer_id",
        max_depth=3,
        max_conditions=max_conditions,
        random_state=0,
    ).fit(X_train, y_train)
    print(f"max_conditions={max_conditions}: accuracy {tree.score(X_test, y_test):.3f}")
print(export_text(tree))
```

<!-- output -->
```text
rule: count(orders[amount > 100.0 & type == 'express']) >= 1
max_conditions=0: accuracy 0.652
max_conditions=1: accuracy 0.928
max_conditions=2: accuracy 0.996
|--- exists(orders[amount > 99.935 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 99.935 & type == 'express']) >  0.500
|   |--- class: 1
```

With no conditions, the tree is close to what a flattened table gives you.
With one condition it can ask about express orders or about large orders. With
two, it finds the rule in a single split and writes it in your column names.

## How the search stays fast

Trying every condition on every column at every node would be slow. The tree
keeps it tractable in three ways:

- **Binning.** Numeric columns are cut at up to `max_condition_bins` candidate
  thresholds, refined around the best one; categorical columns try their
  `max_categories` most frequent values.
- **Decomposable aggregates.** Learned conditions are combined with primitives
  that can be computed from running sums, such as `count`, `sum`, `mean`,
  `exists` and `proportion`, so that many thresholds are scored in one pass.
- **Shared candidates.** In a random forest, candidate expressions are
  evaluated and binned once and shared by all the trees.

## Tuning in a few lines

The parameters that matter most are `max_depth`, `max_conditions` and
`min_samples_leaf`. They are ordinary hyperparameters:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    RelationalDecisionTreeClassifier(
        db, entity="customers", key="customer_id", random_state=0
    ),
    {"max_depth": [2, 3], "max_conditions": [1, 2]},
    cv=3,
).fit(X_train, y_train)
print(search.best_params_, f"{search.score(X_test, y_test):.3f}")
```

<!-- output -->
```text
{'max_conditions': 2, 'max_depth': 2} 0.996
```

For more accuracy, a
[relational random forest](https://scikit-link.rodrigo-arenas.com/dev/tutorials/relational-random-forests)
averages many such trees and keeps the same readable questions.

## Where this comes from

Relational trees are not new: TILDE and multi-relational decision trees were
studied in inductive logic programming in the late 1990s, and getML offers
condition learning in its paid editions. scikit-link brings the idea to the
scikit-learn API, with readable canonical names, missing value handling and
leakage-safe fitting.

## Learn more

- [Relational decision trees tutorial](https://scikit-link.rodrigo-arenas.com/dev/tutorials/relational-decision-trees),
  with every parameter.
- [What is relational machine learning?](/relational-machine-learning)
- [How to train a scikit-learn model on multiple tables](./scikit-learn-multiple-tables)
