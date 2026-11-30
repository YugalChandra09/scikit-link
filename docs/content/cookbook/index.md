---
title: "Cookbook: short recipes for related tables"
description: Short, runnable scikit-link recipes for loading relational data, building pipelines, evaluating and tuning models and interpreting what they learned.
---

# Cookbook

**Find the recipe for the task you want to do, from loading your tables to
explaining a prediction.** Start with the setup on each page before running
a recipe. The [quickstart](../getting-started/quickstart) puts these pieces
together in a first model. To investigate a suspicious feature, [check the entity joins](./loading-data#audit-entity-joins) or [recalculate a cutoff from a snapshot](./loading-data#audit-cutoff).

<LinkGrid :links="[
  { icon: 'data', tag: 'Data', title: 'Load your tables', text: 'Load CSV, SQL, Parquet or dataframes, then audit joins and cutoff visibility.', href: '/cookbook/loading-data' },
  { icon: 'pipeline', tag: 'Pipelines', title: 'Build a scikit-learn model', text: 'Handle categories or missing values, calibrate probabilities, combine models or find lookalikes.', href: '/cookbook/pipelines' },
  { icon: 'evaluate', tag: 'Evaluation', title: 'Check what related data adds', text: 'Compare models on the same folds, keep the rows of one entity together or tune a forest.', href: '/cookbook/evaluation' },
  { icon: 'inspect', tag: 'Interpretation', title: 'Inspect a fitted model', text: 'Rank features, see which columns a model reads, explain predictions or export rules.', href: '/cookbook/interpretation' },
  { icon: 'ecosystem', tag: 'Ecosystem', title: 'Use other libraries', text: 'skrub encoders, SHAP values, skops and MLflow files, joblib workers.', href: '/cookbook/ecosystem' },
  { icon: 'speed', tag: 'Performance', title: 'Fit faster', text: 'Numba-compiled trees, parallel forests, a narrower search, bounded memory.', href: '/cookbook/performance' },
]" />
