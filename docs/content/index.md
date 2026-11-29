---
title: Getting started with scikit-link
description: Install scikit-link, fit a first model on a sample shop dataset, then use your own related tables for features, training and evaluation.
---

<script setup>
import { withBase } from 'vitepress'
</script>

# scikit-link documentation

**Use scikit-link when one prediction draws on several tables, such as a
customer and their orders, a patient and their visits, or a machine and its
sensor readings. Each row of `X` identifies one entity, and a `Database`
holds the tables and the keys that connect them.** The guides use a small
shop of customers and orders because it is easy to follow; the same code
works for any tables linked by keys.

You could compute such columns yourself with `groupby` and `merge`.
scikit-link does it inside a scikit-learn pipeline, so each cross-validation
fold learns its features only from its training rows, and with dates it uses
only the rows that existed at each prediction date. Its trees can also learn
which related rows to count, such as express orders above an amount, instead
of using a fixed list of aggregates. New to the idea? Read
[what relational machine learning is](https://scikit-link.rodrigo-arenas.com/relational-machine-learning).

<img class="sl-demo sl-demo-light" :src="withBase('/brand/scikit-link-demo-light.gif')" width="1200" height="675" alt="Animation with real output from the quickstart data: the tables and keys of a shop database; a relational decision tree whose splits read the orders, order items and products tables; customer 4 following its path to class 1; a random forest whose trees learn different relational splits and where 93 of 100 trees vote class 1 for that customer; gradient boosting adding trees one after another, with expression importances that recover the two conditions behind the label; and pip install scikit-link.">
<img class="sl-demo sl-demo-dark" :src="withBase('/brand/scikit-link-demo-dark.gif')" width="1200" height="675" loading="lazy" alt="Animation with real output from the quickstart data: the tables and keys of a shop database; a relational decision tree whose splits read the orders, order items and products tables; customer 4 following its path to class 1; a random forest whose trees learn different relational splits and where 93 of 100 trees vote class 1 for that customer; gradient boosting adding trees one after another, with expression importances that recover the two conditions behind the label; and pip install scikit-link.">

## Run your first model {#where-to-start}

1. [Install scikit-link with pandas](./getting-started/installation).
2. [Fit a model on the shop dataset](./getting-started/quickstart). The data comes with the package. By the end you can read the rule that predicts a customer's label.
3. [Learn the core ideas](./getting-started/concepts): the database, the entity table, `X`, canonical names and cutoffs.
4. [Describe your own database](./tutorials/describe-your-database). Choose the table you predict for and connect a second table by its foreign key.
5. [Build `X` and `y` from your own tables](./tutorials/your-own-data): one row per prediction, and a label that does not leak.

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
