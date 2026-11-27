---
title: scikit-link compared with Featuretools, getML, skrub and relational deep learning
description: How scikit-link relates to other Python tools for machine learning on multiple tables, and when to use each one.
date: 2026-11-27
pageClass: wide-page
aside: false
---

# scikit-link compared with other tools

**Use scikit-link when your data is in several related tables and you want
scikit-learn estimators, readable features and rules, and leakage-safe
evaluation, on a CPU.** Other tools are a better fit in some cases; this page
says which.

::: info Status
scikit-link has no release yet. Its column describes the design for version
0.1. Release dates of other projects were checked on PyPI on 2026-11-27.
:::

## Summary

| | scikit-link (planned) | Featuretools | getML community | skrub | Relational deep learning |
|---|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes | No |
| Learns conditions inside aggregations | Yes | No, conditions are listed by hand | In paid editions | No | Implicitly |
| Readable features and rules | Yes | Yes | Yes | Yes | No |
| Runs on CPU without PyTorch | Yes | Yes | Yes | Yes | No |
| Windows and macOS without Docker | Yes | Yes | No | Yes | Yes |
| Latest release | Not released | 1.31.0, May 2024 | 1.5.1, May 2025 | 0.12.0, November 2026 | Varies |

## Featuretools

Featuretools popularized Deep Feature Synthesis: aggregations and
transformations stacked along relationships. It is the reference for automated
relational features in Python, and its ideas are part of scikit-link's
`RelationalFeaturizer`.

Choose Featuretools if you need its large catalog of primitives today. Its last
release on PyPI is from May 2024.

scikit-link differs in three ways: the featurizer is a scikit-learn transformer
that is fitted inside each cross-validation fold, conditions inside
aggregations can be learned instead of listed, and it adds native relational
trees and forests.

## getML

getML is a fast C++ engine for relational feature learning. Its community
edition includes FastProp; the algorithms that learn conditions (Multirel,
Relboost) are in paid editions. On Windows and macOS it runs through Docker.

Choose getML if you need its speed on very large data and can use its own API
and runtime.

## skrub

skrub is the scikit-learn ecosystem's library for machine learning with
dataframes. Its `AggJoiner` and DataOps build multi-table pipelines with
cross-validation and tuning.

skrub orchestrates the joins and aggregations you describe; scikit-link
searches which paths, aggregations and conditions to use. They are
complementary: a scikit-link estimator is meant to be usable as a step in a
skrub pipeline.

## Relational deep learning

Graph neural networks (RelGNN, RelGT) and relational foundation models
(KumoRFM) reach the highest scores on the RelBench benchmark. They need
PyTorch, usually a GPU or a hosted service, and their predictions are hard to
explain.

Choose them when accuracy on large data matters more than interpretability and
infrastructure. Recent evidence (RelArena, 2026) shows that well-flattened
features with a tabular model are competitive, which is the space scikit-link
targets.

## Related reading

- [What is relational machine learning?](../relational-machine-learning)
- [Roadmap](../roadmap)
