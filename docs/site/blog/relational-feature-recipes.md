---
title: "8 relational feature recipes for Python, with scikit-link"
description: A code cookbook for multi-table machine learning in Python - counts, conditional aggregates, multi-hop features, windows, custom primitives, catalog control, feature names and explanations, each in a few lines.
date: 2026-11-27
---

# 8 relational feature recipes for Python

**Each recipe below answers one common question about features from related
tables, in a few lines you can copy. They all use the same small shop
database: customers, orders, order items and products.** The full
[cookbook](https://scikit-link.rodrigo-arenas.com/dev/cookbook/) has more.

```python
from sklink.datasets import load_shop
from sklink.feature_extraction import RelationalFeaturizer

shop = load_shop()
db, X = shop.database, shop.X


def names(**params):
    featurizer = RelationalFeaturizer(
        db, entity="customers", key="customer_id", **params
    )
    return list(featurizer.fit(X).get_feature_names_out())
```

## 1. Count the related rows

```python
print(names(max_relationship_depth=1, primitives=["count"])[2:5])
```

<!-- output -->
```text
['count(orders)', "count(orders[type == 'express'])", "count(orders[type == 'pickup'])"]
```

Counts per category come for free: the featurizer counts the rows of each
frequent value of every categorical column.

## 2. Aggregate a numeric column per category

```python
for name in names(max_relationship_depth=1, conditional=True):
    if name.startswith("mean(orders.amount["):
        print(name)
```

<!-- output -->
```text
mean(orders.amount[type == 'express'])
mean(orders.amount[type == 'pickup'])
mean(orders.amount[type == 'standard'])
```

## 3. Reach tables several relationships away

Products are three relationships away from customers: through orders and
order items.

```python
deep = [name for name in names(max_relationship_depth=3) if ".products" in name]
print(len(deep), "features reach products, for example:")
print(deep[0])
print(deep[-1])
```

<!-- output -->
```text
15 features reach products, for example:
count(orders.order_items.products[category == 'books'])
sum(orders.order_items.products.price)
```

## 4. Keep only some tables or columns

Glob patterns over canonical names, table names or relationship names:

```python
print("\n".join(names(max_relationship_depth=3, include=["*products.price*"])))
```

<!-- output -->
```text
max(orders.order_items.products.price)
mean(orders.order_items.products.price)
min(orders.order_items.products.price)
std(orders.order_items.products.price)
sum(orders.order_items.products.price)
```

## 5. Use only the primitives you trust

```python
print(len(names()), "default features")
print(len(names(primitives=["count", "sum"])), "with count and sum only")
```

<!-- output -->
```text
25 default features
12 with count and sum only
```

## 6. Guard against an exploding catalog

```python
try:
    names(max_relationship_depth=3, conditional=True, max_features=50)
except ValueError as error:
    print(error)
```

<!-- output -->
```text
The catalog has 54 expressions, more than max_features=50. Reduce max_relationship_depth or max_categories, or narrow it with include/exclude.
```

## 7. Short names for downstream tools

```python
print(names(max_relationship_depth=1, feature_names="safe")[:3])
```

<!-- output -->
```text
['f0_1171b3d5', 'f1_b3166a4d', 'f2_c8e48c60']
```

`sklink.inspection.describe_expressions` maps each alias back to what it
computes.

## 8. Let a tree pick the features

When you do not know which aggregates matter, let a relational tree search
them, and read what it chose.

```python
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2
)
print(export_text(tree.fit(X, shop.y)))
```

<!-- output -->
```text
|--- count(orders) <= 2.500
|   |--- class: 0
|--- count(orders) >  2.500
|   |--- class: 1
```

## Further reading on relational features

- [Relational features tutorial](https://scikit-link.rodrigo-arenas.com/dev/tutorials/relational-features),
  every parameter of `RelationalFeaturizer`.
- [Time and cutoffs](https://scikit-link.rodrigo-arenas.com/dev/tutorials/time-and-cutoffs),
  for windows such as the last 30 days.
- [Custom primitives](https://scikit-link.rodrigo-arenas.com/dev/tutorials/custom-primitives),
  to add your own aggregation.
