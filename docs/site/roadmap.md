---
title: Roadmap
description: What scikit-link 0.1 and 0.2 will include, and what is out of scope.
date: 2026-11-27
---

# Roadmap

**scikit-link 0.1 will include a `Database` object, a relational featurizer,
and relational decision trees and random forests for classification and
regression, all with the scikit-learn API.** There is no release yet. This page
is updated as the work moves.

## 0.1

- `sklink.Database`: tables, primary keys and relationships, immutable and
  cheap to clone.
- `RelationalFeaturizer`: readable relational features for any scikit-learn
  estimator.
- `RelationalDecisionTreeClassifier` and `RelationalDecisionTreeRegressor`.
- `RelationalRandomForestClassifier` and `RelationalRandomForestRegressor`.
- Leakage-safe fitting in cross-validation. Optional dates and cutoff times,
  with `TemporalCutoffSplit`.
- Export of trees and features as text and JSON, and explanations per sample.
- Synthetic datasets with a known rule, and a small example database.

## 0.2

- Relational gradient boosting.
- Loaders for RelBench tasks and public, reproducible benchmarks.

## Out of scope

- Deep learning models and GPU training.
- Hosting or managing databases. scikit-link reads tables you pass to it.

## Influence the roadmap

Tell us about your data and your use case in
[GitHub Discussions](https://github.com/rodrigo-arenas/scikit-link/discussions).
