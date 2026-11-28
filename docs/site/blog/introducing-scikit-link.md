---
title: "Introducing scikit-link: scikit-learn for related tables"
description: Why we are building scikit-link, what problem it solves, and what the first release will include.
date: 2026-11-27
---

# Introducing scikit-link

**scikit-link is an open source Python library for training scikit-learn
models on related tables.** The examples use the development version.

## The gap

Suppose the customer table is the input to a churn model. A customer's order
count and average order amount both belong in that customer's feature row,
but the amounts live in a separate table. For a new question, such as how
many express orders exceeded a threshold, the aggregation changes again.

We built scikit-link to do that work inside a scikit-learn estimator. A
pipeline can compute the aggregates during each training fold, and a
relational tree can learn which orders to count.

## What scikit-link does

- Keep your tables as they are. `X` has one row per sample; the related tables
  live in a `Database`.
- Get readable features such as `count(orders[type == 'express'])` for any
  estimator, or fit a relational decision tree or forest that learns those
  conditions directly.
- Evaluate with cross-validation and hyperparameter search without leaking rows
  between folds. Dates are optional.

See the [roadmap](../roadmap) for the full list and
[how it compares](../compare/) with other tools.

## Follow along

The code is on [GitHub](https://github.com/rodrigo-arenas/scikit-link). If you
work with multi-table data, or moved away from Featuretools, we would like to
hear about your use case in
[Discussions](https://github.com/rodrigo-arenas/scikit-link/discussions).
