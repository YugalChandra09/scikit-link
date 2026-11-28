---
title: scikit-link vs Featuretools, getML, skrub and relational deep learning
description: How scikit-link relates to other Python tools for machine learning on multiple tables, and when to use each one.
date: 2026-11-27
pageClass: wide-page
aside: false
---

# scikit-link compared with other tools

**Use scikit-link to compute relational features inside a scikit-learn
pipeline or fit a decision tree that splits directly on related rows.
Both run on CPU.**

::: info Status
scikit-link has no release yet. Its column describes the design for the first
release.
:::

## Summary

<CompareMatrix />

## Featuretools

Featuretools popularized Deep Feature Synthesis: aggregations and
transformations stacked along relationships. scikit-link's
`RelationalFeaturizer` also follows relationships to generate features.

Choose Featuretools if you need its large catalog of primitives today.

scikit-link differs in three ways: the featurizer is a scikit-learn transformer
that is fitted inside each cross-validation fold, conditions inside
aggregations can be learned instead of listed, and it adds native relational
trees and forests. The
[migration guide](https://scikit-link.rodrigo-arenas.com/dev/guides/migrate-from-featuretools)
maps each Featuretools step to its scikit-link equivalent.

## getML

getML is a C++ engine for relational feature learning. Its community
edition includes FastProp; the algorithms that learn conditions (Multirel,
Relboost) are in paid editions. On Windows and macOS it runs through Docker.

Choose getML if you want its feature learners and can use its API and runtime.

## skrub

skrub is the scikit-learn ecosystem's library for machine learning with
dataframes. Its `AggJoiner` and DataOps build multi-table pipelines with
cross-validation and tuning.

skrub orchestrates the joins and aggregations you describe; scikit-link
searches which paths, aggregations and conditions to use. They are
complementary: a scikit-link estimator is meant to be usable as a step in a
skrub pipeline.

## Relational deep learning

Graph neural networks such as RelGNN and RelGT learn representations of
related rows. KumoRFM is a relational foundation model. If you are considering
these approaches, compare predictive performance on your task alongside
hardware requirements and the explanations you need for individual predictions.
The [benchmarks page](../benchmarks) lists published RelBench scores by task.

## Related reading

- [What is relational machine learning?](../relational-machine-learning)
- [Roadmap](../roadmap)
