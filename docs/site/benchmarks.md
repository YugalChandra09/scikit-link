---
title: Benchmarks against the best flattened pipelines
description: How scikit-link compares with the strongest known solutions on well-known multi-table datasets such as Home Credit, Elo and RelBench, where the standard approach is to merge everything into one table.
kicker: Benchmarks
pageClass: wide-page
aside: false
---

# Benchmarks

**scikit-link is measured against the way multi-table datasets are solved
today: merge everything into one table with hand-crafted aggregations and
train the best tabular model available.** The baselines reproduce the
feature engineering of top public solutions and get the same tuning budget
as scikit-link. Results where scikit-link loses are published too.

<BenchmarkBoard />

## Current published results on RelBench

The strongest published numbers on the RelBench tasks scikit-link will be run
on. LightGBM sees only the entity table, so the gap to the graph neural
networks shows how much the related tables are worth. scikit-link has to close
that gap on CPU, with readable features.

<ReferenceResults />

Home Credit and Elo are scored by Kaggle on hidden labels, so leaderboard
scores can't be compared with cross-validation. For those two datasets the
baselines are the public top solutions, rerun under the protocol below.

## What scikit-link is compared with

| Family | What it is |
|---|---|
| Entity table + GBDT | Only the main table, with a tuned gradient boosting model. Shows how much the related tables add |
| Manual features + GBDT | The aggregations of top public solutions, with tuned LightGBM, CatBoost and XGBoost |
| Deep Feature Synthesis + GBDT | Featuretools features at depth 2, with the best gradient boosting model |
| AutoML | AutoGluon Tabular on the manual features, and TabPFN on small datasets |
| scikit-link | `RelationalFeaturizer` with the best gradient boosting model, and the relational random forest and decision tree |
| Published results | Graph neural networks, relational foundation models and competition leaderboards, marked as *reported* and only shown when the protocol matches |

## Datasets

| Dataset | Tables | Task | Metric |
|---|---|---|---|
| Home Credit Default Risk | 7 | Loan default | ROC AUC |
| Elo Merchant Category Recommendation | 4 | Customer loyalty | RMSE |
| PKDD'99 Financial (Berka) | 8 | Loan default | ROC AUC |
| RelBench: rel-f1, rel-avito, rel-stack, rel-amazon, rel-hm | 3 to 8 | Official tasks | Official metric |

Competition data is downloaded with your own Kaggle credentials and is not
redistributed.

## Rules for a fair comparison

1. **Same splits for every method**: the official split when there is one,
   otherwise stratified 5-fold cross-validation, with 5 seeds.
2. **Features are learned inside each training fold**, for the baselines too.
   Public solutions that compute statistics on train and test together are
   corrected, and the change is noted.
3. **Same tuning budget** for every gradient boosting model, including the one
   after `RelationalFeaturizer`.
4. **Time and peak memory** of the whole pipeline, features included, on the
   same machine.
5. **Every result is published**, including the ones where scikit-link loses.

## Reproduce

```bash
uv run python -m benchmarks.run home-credit
```

Results are written to `benchmarks/results/` as JSON and this page is built
from those files. Versions, hardware and dates are stored with each result.
