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

<LinkGrid :links="[
  { tag: 'Start', title: 'Installation', text: 'Install the development version and check your environment.', href: '/getting-started/installation' },
  { tag: 'Reference', title: 'API reference', text: 'Generated from the docstrings of the package.', href: '/api/' },
  { tag: 'Contribute', title: 'Contributing', text: 'Set up a development environment and run the checks.', href: '/development/contributing' },
  { tag: 'Changes', title: 'Release notes', text: 'What changed in each version.', href: '/release-notes' },
]" />

## Background

<LinkGrid :links="[
  { tag: 'Concepts', title: 'What is relational machine learning?', text: 'The problem scikit-link solves and the main approaches.', href: 'https://scikit-link.rodrigo-arenas.com/relational-machine-learning' },
  { tag: 'Comparison', title: 'Compared with other tools', text: 'Featuretools, getML, skrub and relational deep learning.', href: 'https://scikit-link.rodrigo-arenas.com/compare/' },
  { tag: 'Roadmap', title: 'What comes next', text: 'What version 0.1 will include.', href: 'https://scikit-link.rodrigo-arenas.com/roadmap' },
]" />
