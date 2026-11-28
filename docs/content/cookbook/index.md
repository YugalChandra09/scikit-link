---
title: "Cookbook: short recipes for related tables"
description: Short, runnable scikit-link recipes for loading relational data, building pipelines, evaluating and tuning models and interpreting what they learned.
---

# Cookbook

**Find the recipe for the task you want to do, from loading your tables to
explaining a prediction.** Start with the setup on each page before running
a recipe. The [quickstart](../getting-started/quickstart) puts these pieces
together in a first model.

<LinkGrid :links="[
  { icon: 'install', tag: 'Data', title: 'Load your tables', text: 'Start with CSV, SQL, Parquet, NumPy arrays or Polars DataFrames.', href: '/cookbook/loading-data' },
  { icon: 'api', tag: 'Pipelines', title: 'Build a scikit-learn model', text: 'Handle categories or missing values, calibrate probabilities, combine models or find lookalikes.', href: '/cookbook/pipelines' },
  { icon: 'benchmarks', tag: 'Evaluation', title: 'Check what related data adds', text: 'Compare models on the same folds, keep customers together or tune a forest.', href: '/cookbook/evaluation' },
  { icon: 'concepts', tag: 'Interpretation', title: 'Inspect a fitted model', text: 'Rank features, see which columns a model reads, explain predictions or export rules.', href: '/cookbook/interpretation' },
  { icon: 'changes', tag: 'Ecosystem', title: 'Use other libraries', text: 'skrub encoders, SHAP values, skops and MLflow files, joblib workers.', href: '/cookbook/ecosystem' },
  { icon: 'benchmarks', tag: 'Performance', title: 'Fit faster', text: 'Numba-compiled trees, parallel forests, a narrower search, bounded memory.', href: '/cookbook/performance' },
]" />
