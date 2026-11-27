---
layout: home
title: Relational machine learning for scikit-learn
description: scikit-link is a Python library of scikit-learn compatible estimators that learn directly from multi-table relational data.

hero:
  name: scikit-link
  text: Machine learning on relational data
  tagline: scikit-learn compatible estimators that learn directly from the tables of a relational database.
  actions:
    - theme: brand
      text: Read the documentation
      link: '@docs'
    - theme: alt
      text: View on GitHub
      link: https://github.com/rodrigo-arenas/scikit-link

features:
  - title: A natural extension of scikit-learn
    details: Estimators follow the scikit-learn API, so they are designed to work inside pipelines, cross-validation and hyperparameter search like any other estimator.
  - title: Features from related tables
    details: Customers, their orders and the products in those orders stay in separate tables. Aggregations across relationships are computed for you, one row per sample.
  - title: Dates are optional
    details: Features come from the type and values of your columns. A time column unlocks point-in-time filtering, but nothing requires one.
  - title: Leakage guards built in
    details: What is learned during fit comes only from rows reachable from the training samples.
---

## Project status

scikit-link is in early development and has no release yet. The package layout,
tooling and this site are in place; the first estimators are being built. Follow
the [repository](https://github.com/rodrigo-arenas/scikit-link) for progress.
