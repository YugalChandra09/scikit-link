---
title: Getting started with scikit-link
description: Install scikit-link, fit a first model on a sample shop dataset, then use your own related tables for features, training and evaluation.
---

# scikit-link documentation

**Use scikit-link when one prediction draws on several tables, such as a
customer and their orders, a patient and their visits, or a machine and its
sensor readings. Each row of `X` identifies one entity, and a `Database`
holds the tables and the keys that connect them.** The guides use a small
shop of customers and orders because it is easy to follow; the same code
works for any tables linked by keys.

## Run your first model {#where-to-start}

1. [Install scikit-link with pandas](./getting-started/installation).
2. [Fit a model on the shop dataset](./getting-started/quickstart). The data comes with the package. By the end you can read the rule that predicts a customer's label.
3. [Describe your own database](./tutorials/describe-your-database). Choose the table you predict for and connect a second table by its foreign key.
4. [Build `X` and `y` from your own tables](./tutorials/your-own-data): one row per prediction, and a label that does not leak.

## How orders become features {#from-tables-to-features}

A customer can appear on several order rows. To use order amounts in a
customer model, follow the customer key and compute one value for that customer.

<RelationalExample />

A [featurizer](./tutorials/relational-features) does this calculation for a
scikit-learn pipeline. A [relational tree](./tutorials/relational-decision-trees)
can also learn which orders to include in a split, for example only express
orders above a certain amount.

## Find what you need

<LinkGrid :links="[
  { icon: 'tutorials', title: 'Choose a tutorial', text: 'Build a model, evaluate it on later dates or take it into production.', href: '/tutorials/' },
  { icon: 'pipeline', title: 'Follow a case study', text: 'Churn, forecasts with intervals, segments and anomalies, end to end.', href: '/case-studies/' },
  { icon: 'recipes', title: 'Look up a recipe', text: 'Load Parquet tables, tune a pipeline or export a tree.', href: '/cookbook/' },
  { icon: 'api', title: 'API reference', text: 'Look up a constructor, method, parameter or plotting display.', href: '/api/' },
]" />

For terminology, read [core concepts](./getting-started/concepts). If you
already work with scikit-learn, [use scikit-link with scikit-learn](./guides/scikit-learn)
shows pipelines, searches, ensembles and transformers on the tables. If you use
Featuretools, start with the [migration guide](./guides/migrate-from-featuretools).
