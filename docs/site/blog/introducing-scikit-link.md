---
title: "Introducing scikit-link: machine learning on related tables with scikit-learn"
description: Why we are building scikit-link, what problem it solves, and what the first release will include.
date: 2026-11-27
---

# Introducing scikit-link

**scikit-link is a new open source Python library for machine learning on
several related tables, with the scikit-learn API.** It is in early
development. This post explains why it exists and what comes first.

## The gap

Most business data is relational: customers, orders, products, payments. Yet
the usual workflow still starts by flattening it by hand into one row per
sample. The tools that automated this step have slowed down. Featuretools, the
best known Python library for Deep Feature Synthesis, has not had a release
since May 2024. getML keeps its condition-learning algorithms in paid editions.
Relational deep learning needs PyTorch and a GPU, and its predictions are hard
to explain.

At the same time, 2026 benchmarks keep showing that good relational features
and a tabular model are close to the best results on RelBench. The missing
piece is a maintained, leakage-safe library that fits the scikit-learn
workflow.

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
