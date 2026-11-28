---
title: Getting started with scikit-link
description: Install scikit-link, fit a first model on customer orders, then use your own tables for features, training and evaluation.
---

# scikit-link documentation

**Use scikit-link when one prediction draws on several tables. For a customer
model, each row of `X` identifies one customer. A `Database` holds the
customers, their orders and the keys that connect them.**

## Run your first model {#where-to-start}

1. [Install scikit-link with pandas](./getting-started/installation). The examples use the development version from GitHub.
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
  { icon: 'tutorials', title: 'Choose a tutorial', text: 'Build a model, evaluate it on new customers or take it into production.', href: '/tutorials/' },
  { icon: 'recipes', title: 'Look up a recipe', text: 'Load Parquet tables, tune a pipeline or export a tree.', href: '/cookbook/' },
  { icon: 'api', title: 'API reference', text: 'Look up a constructor, method, parameter or plotting display.', href: '/api/' },
]" />

For terminology, read [core concepts](./getting-started/concepts). If you use
Featuretools, start with the [migration guide](./guides/migrate-from-featuretools).
