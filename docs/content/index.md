---
title: Documentation
description: Documentation of scikit-link, a scikit-learn compatible library for machine learning on multi-table relational data.
---

<script setup>
import RelationalExample from '../.vitepress/theme/components/RelationalExample.vue'
</script>

# scikit-link documentation

**Use scikit-link to fit a model on tables linked by keys. Pass the sample
rows in `X` and the related tables in a `Database`.**

::: info Development version
These pages describe the development version. The first PyPI release is pending.
:::

## From tables to features

<RelationalExample />

## Where to start

<LinkGrid :links="[
  { icon: 'install', tag: 'Start', title: 'Quickstart', text: 'Fit a pipeline and a relational tree on customer orders.', href: '/getting-started/quickstart' },
  { icon: 'concepts', tag: 'Concepts', title: 'Core concepts', text: 'Database, entity, key, expressions and leakage in one page.', href: '/getting-started/concepts' },
  { icon: 'roadmap', tag: 'Learn', title: 'Tutorials', text: 'From your tables to trees, forests, time and deployment.', href: '/tutorials/' },
  { icon: 'changes', tag: 'Recipes', title: 'Cookbook', text: 'Load tables, build pipelines and export fitted rules.', href: '/cookbook/' },
  { icon: 'api', tag: 'Reference', title: 'API reference', text: 'Every public class and function, grouped by task.', href: '/api/' },
  { icon: 'contribute', tag: 'Contribute', title: 'Contributing', text: 'Set up a development environment and run the checks.', href: '/development/contributing' },
]" />

## Background

<LinkGrid :links="[
  { icon: 'concepts', tag: 'Concepts', title: 'What is relational machine learning?', text: 'The problem scikit-link solves and the main approaches.', href: 'https://scikit-link.rodrigo-arenas.com/relational-machine-learning' },
  { icon: 'compare', tag: 'Comparison', title: 'Compared with other tools', text: 'Featuretools, getML, skrub and relational deep learning.', href: 'https://scikit-link.rodrigo-arenas.com/compare/' },
  { icon: 'roadmap', tag: 'Roadmap', title: 'What comes next', text: 'What the first release will include.', href: 'https://scikit-link.rodrigo-arenas.com/roadmap' },
]" />
