---
title: Documentation
description: Documentation of scikit-link, a scikit-learn compatible library for machine learning on multi-table relational data.
---

<script setup>
import RelationalExample from '../.vitepress/theme/components/RelationalExample.vue'
</script>

# scikit-link documentation

scikit-link is a Python library for machine learning on relational data: several
tables linked by keys, such as customers, their orders and the products in those
orders. Its estimators follow the scikit-learn API.

::: info Early development
There is no release yet and the estimators are still being built. These pages
describe the development version and grow with the code.
:::

## From tables to features

<RelationalExample />

## Where to start

- [Installation](./getting-started/installation): install the development version
  and check your environment.
- [API reference](./api/): generated from the docstrings of the package.
- [Contributing](./development/contributing): set up a development environment
  and run the checks.
- [Release notes](./release-notes): what changed in each version.

## Background

- [What is relational machine learning?](https://scikit-link.rodrigo-arenas.com/relational-machine-learning):
  the problem scikit-link solves and the main approaches.
- [Comparison with other tools](https://scikit-link.rodrigo-arenas.com/compare/):
  Featuretools, getML, skrub and relational deep learning.
- [Roadmap](https://scikit-link.rodrigo-arenas.com/roadmap): what version 0.1 will include.
