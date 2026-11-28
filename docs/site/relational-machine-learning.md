---
title: What is relational machine learning?
description: Relational machine learning trains models on several tables linked by keys, such as customers and their orders, instead of a single flat table. A practical introduction for scikit-learn users.
date: 2026-11-27
---

# What is relational machine learning?

**Relational machine learning uses records from tables linked by keys to make
a prediction for each sample.** For a customer, the model can use the
customer's country together with the amounts and types of their orders.

## Why one table is not enough

<RelationalExample />

A tabular estimator expects one row per customer. The same customer's records
can have different granularities in the source tables:

| Table | Rows per customer | Example columns |
|---|---|---|
| `customers` | 1 | `id`, `country`, `signup_channel` |
| `orders` | 0 to hundreds | `customer_id`, `amount`, `type` |
| `order_items` | many per order | `order_id`, `product_id`, `quantity` |
| `products` | shared by all | `id`, `category`, `price` |

To predict something about a customer, the useful signal is often in the child
tables: how many express orders they placed, the mean amount, the share of
orders in one category. A model trained only on `customers` cannot see it.
On the RelBench benchmark, the gap between a gradient boosting model trained on
the entity table alone and the same model with relational features is around 12
AUROC points on average for binary classification tasks (KumoRFM-2 paper,
table 3, 2026).

## The three main approaches

<ApproachDiagram />

1. **Propositionalization (flattening).** Compute aggregations along each
   relationship, such as `count`, `mean`, `mode` or `nunique`, and join them
   into one row per sample. Then train any tabular model. Featuretools implements this
   approach with Deep Feature Synthesis. Additional relationship paths and
   aggregations increase the number of candidate features. A condition such
   as "express orders above 100" must be specified to generate that feature.
2. **Relational learners.** Models whose splits or rules are themselves
   relational, like first-order decision trees (TILDE), multi-relational
   decision trees and first-order random forests. They can learn the condition
   inside the aggregation, and their rules stay readable.
3. **Relational deep learning.** Graph neural networks and transformers that
   treat the database as a graph of rows. They are accurate on large
   benchmarks, but need PyTorch, usually a GPU, and the result is hard to
   explain.

## The main pitfall: leakage

With several tables, it is easy to leak information from the test set:

<LeakageDiagram />

- **Between folds.** If vocabularies, thresholds or aggregations are computed on
  all customers before cross-validation, the score is optimistic.
- **Across time.** If a sample uses orders placed after the moment of the
  prediction, the model looks better in evaluation than it will be in
  production.

A relational library has to guarantee that, during `fit`, only rows reachable
from the training samples (and, when dates are declared, before each sample's
cutoff) are used.

## Where scikit-link fits

scikit-link covers the first two approaches with the scikit-learn API:

- `RelationalFeaturizer` flattens the database into readable features for any
  scikit-learn estimator.
- Relational decision trees and random forests learn conditions across tables
  directly.
- Both are designed to be leakage-safe in cross-validation, with or without
  dates.

scikit-link is in early development. See the [roadmap](./roadmap) and the
[comparison with other libraries](./compare/).

## Further reading

- [How to train a scikit-learn model on multiple tables](./blog/scikit-learn-multiple-tables),
  a step-by-step tutorial from `groupby` to a relational tree.
- [Relational decision trees](./blog/relational-decision-trees): how splits
  learn conditions on related tables.
- [Data leakage in multi-table feature engineering](./blog/leakage-multi-table-features),
  measured on a dataset where the future contradicts the past.
- [8 relational feature recipes for Python](./blog/relational-feature-recipes).
- The [documentation tutorials](https://scikit-link.rodrigo-arenas.com/dev/tutorials/),
  from installation to random forests and custom primitives.

## Glossary

- **Entity table**: The table with one row per sample, such as `customers`.
- **Population table (`X`)**: The rows you want predictions for: the key of each sample and, optionally, a cutoff time.
- **Relationship**: A foreign key from a child table to a parent table, such as `orders.customer_id → customers.id`.
- **Aggregation**: A function that summarizes the child rows of a sample, such as `count(orders)` or `mean(orders.amount)`.
- **Cutoff time**: The moment a prediction is made. Rows after it must not be used.
