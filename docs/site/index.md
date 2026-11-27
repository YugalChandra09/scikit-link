---
layout: page
title: Relational machine learning for scikit-learn
description: Learn how scikit-link uses related tables to build one row of features per sample for scikit-learn estimators.
---

<script setup>
import { useData, withBase } from 'vitepress'
import RelationalExample from '../.vitepress/theme/components/RelationalExample.vue'

const { theme } = useData()
</script>

<main class="atlas-home">
  <section class="atlas-intro" aria-labelledby="intro-title">
    <div class="atlas-intro-copy">
      <h1 id="intro-title">Machine learning<br>on <em>related tables.</em></h1>
      <p>scikit-link is a Python library in development for learning from linked tables in scikit-learn pipelines.</p>
      <div class="atlas-actions">
        <a class="atlas-primary" :href="theme.docsHome" target="_self">Read the documentation <span aria-hidden="true">→</span></a>
        <a class="atlas-secondary" href="https://github.com/rodrigo-arenas/scikit-link">GitHub</a>
      </div>
    </div>
    <img class="atlas-plate" :src="withBase('/brand/atlas-latente.svg')" width="560" height="378" alt="A coral thread traces one sample through two related tables to a neighborhood on the feature map.">
  </section>

  <section class="atlas-example" aria-labelledby="example-title">
    <div class="atlas-section-intro">
      <h2 id="example-title">One row per customer</h2>
      <p>A customer can place several orders. Follow the marked customer through both tables to see how two purchases become one feature.</p>
    </div>
    <RelationalExample />
  </section>

  <section class="atlas-notes" aria-label="Working with scikit-link">
    <div>
      <h2>Training and evaluation</h2>
      <p>During fit, estimators learn only from rows reachable from the training samples. Dates are optional. A cutoff time lets each sample use only the records available at that point.</p>
    </div>
    <div>
      <h2>Project status</h2>
      <p>scikit-link is in early development. The first estimators are being built for use in pipelines, cross-validation and hyperparameter search. The documentation tracks the development version.</p>
    </div>
  </section>
</main>

<style src="../.vitepress/theme/home.css"></style>
