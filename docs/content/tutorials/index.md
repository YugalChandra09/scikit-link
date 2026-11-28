---
title: "Tutorials: from install to random forests"
description: A learning path for scikit-link, from describing your tables to relational trees, forests, temporal data, model selection, explanations, deployment and custom primitives.
---

# Tutorials

**The tutorials go from your first database to the most advanced options, in
the order you will need them. Each one runs as written, shows its real output
and most end with a table of the parameters they cover.** Start with the
[quickstart](../getting-started/quickstart) if you have not run scikit-link yet.

## The basics

1. [Describe your database](./describe-your-database): tables, keys,
   relationships, column types, exclusions, orphan rows and file formats.
2. [Relational features for any scikit-learn model](./relational-features):
   `RelationalFeaturizer` in a pipeline, conditional aggregates and catalog
   control.
3. [Relational decision trees](./relational-decision-trees): splits that learn
   conditions on related rows, readable rules and explanations.
4. [Relational random forests](./relational-random-forests): accuracy out of
   bag, `max_features`, parallel training and grouped importances.

## Real projects

5. [Time, cutoffs and temporal cross-validation](./time-and-cutoffs): predict
   at a moment without reading the future.
6. [Model selection and hyperparameter search](./model-selection):
   `GridSearchCV`, pipelines and the right splitter.
7. [Inspect and explain relational models](./inspect-and-explain): what a
   model reads, what matters and why it predicted something.
8. [Save, load and deploy](./save-and-deploy): `detach`, `rebind`, new
   entities and resource settings.

## Advanced

9. [Custom primitives and expressions](./custom-primitives): write your own
   aggregation and work with canonical names directly.

Looking for a short answer to a specific task? The [cookbook](../cookbook/)
has recipes you can copy.
