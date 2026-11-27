---
layout: page
title: Machine learning on multiple related tables for scikit-learn
description: scikit-link is an open source Python library for machine learning on multi-table relational data, such as customers and their orders, with scikit-learn estimators, readable features and leakage-safe cross-validation.
---

<script setup>
import { useData, withBase } from 'vitepress'
import RelationalExample from '../.vitepress/theme/components/RelationalExample.vue'
import RuleTree from '../.vitepress/theme/components/RuleTree.vue'

const { theme } = useData()
</script>

<main class="atlas-home">
<section class="atlas-intro" aria-labelledby="intro-title">
<div class="atlas-intro-copy">
  <p class="atlas-eyebrow"><span class="atlas-dot" aria-hidden="true"></span>Open source · scikit-learn API · in development</p>
  <h1 id="intro-title">Machine learning<br>on <em>related tables.</em></h1>
  <p>scikit-link trains scikit-learn models on several tables linked by keys: customers and their orders, products and payments. No hand-written joins or aggregations, readable features and rules, and cross-validation without leakage.</p>
  <div class="atlas-actions">
    <a class="atlas-primary" :href="theme.docsHome" target="_self">Read the documentation <span aria-hidden="true">→</span></a>
    <a class="atlas-secondary" :href="withBase('/relational-machine-learning')">What is relational ML?</a>
    <a class="atlas-secondary" href="https://github.com/rodrigo-arenas/scikit-link">GitHub</a>
  </div>
  <div class="atlas-install vp-doc">

```bash
pip install "scikit-link @ git+https://github.com/rodrigo-arenas/scikit-link"
```

</div>
</div>
<img class="atlas-plate" :src="withBase('/brand/atlas-latente.svg')" width="560" height="378" alt="A coral thread traces one sample through two related tables to a neighborhood on the feature map.">
</section>

<section class="atlas-example" aria-labelledby="example-title">
  <div class="atlas-section-intro">
    <p class="atlas-kicker">01 · The idea</p>
    <h2 id="example-title">One row per customer</h2>
    <p>A customer can place several orders. Follow the marked customer through both tables to see how two purchases become one feature.</p>
  </div>
  <RelationalExample />
</section>

<section class="atlas-split" aria-labelledby="api-title">
<div class="atlas-split-copy">
  <p class="atlas-kicker">02 · Two ways to use it</p>
  <h2 id="api-title">Keep your model, or let the tree read the tables</h2>
  <ol class="atlas-paths">
    <li><b>Relational features.</b> <code>RelationalFeaturizer</code> turns the database into readable columns for any scikit-learn estimator, inside a <code>Pipeline</code>.</li>
    <li><b>Relational trees and forests.</b> Splits are conditions on related rows, learned during <code>fit</code> instead of listed by hand.</li>
  </ol>
  <p class="atlas-note">Planned API for the first release. Not implemented yet.</p>
</div>
<div class="atlas-split-code vp-doc">

::: code-group

```python [featurizer.py]
import sklink
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.feature_extraction import RelationalFeaturizer

db = sklink.Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "id", "orders": "id"},
    relationships=[("orders.customer_id", "customers.id")],
)

pipe = make_pipeline(
    RelationalFeaturizer(database=db, entity="customers", key="id"),
    HistGradientBoostingClassifier(),
)
cross_val_score(pipe, customers[["id"]], y, cv=5)
```

```python [tree.py]
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    database=db, entity="customers", key="id", max_depth=2
)
tree.fit(customers[["id"]], y)
print(export_text(tree))
```

```text [output]
|--- count(orders[type == 'express' & amount > 137.5]) <= 2.5
|   |--- customers.country in {'CO', 'PE'}
|   |   |--- class: standard
|   |--- customers.country not in {'CO', 'PE'}
|   |   |--- class: premium
|--- count(orders[type == 'express' & amount > 137.5]) >  2.5
|   |--- class: premium
```

:::

</div>
</section>

<section class="atlas-split atlas-split-reverse" aria-labelledby="rules-title">
<div class="atlas-split-copy">
  <p class="atlas-kicker">03 · Rules you can read</p>
  <h2 id="rules-title">A model that explains itself in your column names</h2>
  <p>Every feature and every split has a name built from the path, the aggregation and the condition. You can show it to the person who owns the data, check it against what they know, and catch a leak before it reaches production.</p>
</div>
<RuleTree />
</section>

<section class="atlas-steps" aria-labelledby="steps-title">
  <div class="atlas-section-intro">
    <p class="atlas-kicker">04 · How it works</p>
    <h2 id="steps-title">From a database to a fitted estimator</h2>
    <p>Each step runs inside <code>fit</code>, on the rows reachable from the training samples only. That is what keeps cross-validation honest.</p>
  </div>
  <ol class="atlas-steplist">
    <li>
      <span class="atlas-step-num">1</span>
      <h3>Describe the tables</h3>
      <p>Tables, primary keys and relationships go into an immutable <code>Database</code>. <code>X</code> keeps one row per sample.</p>
      <code class="atlas-step-sample">orders.customer_id → customers.id</code>
    </li>
    <li>
      <span class="atlas-step-num">2</span>
      <h3>Search aggregations</h3>
      <p>Counts, means, modes and shares along each relationship, with conditions on the values of related rows.</p>
      <code class="atlas-step-sample">mean(orders[type == 'express'].amount)</code>
    </li>
    <li>
      <span class="atlas-step-num">3</span>
      <h3>Fit any estimator</h3>
      <p>Use the features with gradient boosting, or fit a relational tree or forest. Tune it with <code>GridSearchCV</code> like any other model.</p>
      <code class="atlas-step-sample">GridSearchCV(forest, param_grid, cv=5)</code>
    </li>
  </ol>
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

<section class="atlas-learn" aria-labelledby="learn-title">
  <h2 id="learn-title">Learn more</h2>
  <ul>
    <li><a :href="withBase('/relational-machine-learning')"><span>What is relational machine learning?</span><small>Why one flat table is not enough, the three main approaches, and the leakage pitfalls of multi-table data.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/compare/')"><span>Compared with other tools</span><small>Featuretools, getML, skrub and relational deep learning, and when to use each one.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/benchmarks')"><span>Benchmarks</span><small>Against the best known flattened pipelines on Home Credit, Elo and RelBench, with the same tuning budget.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/roadmap')"><span>Roadmap</span><small>First release: a relational featurizer, and relational decision trees and random forests.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/blog/introducing-scikit-link')"><span>Introducing scikit-link</span><small>Why the project exists and what comes first.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
  </ul>
</section>

<section class="atlas-closing" aria-labelledby="closing-title">
  <h2 id="closing-title">Working with <em>multi-table data?</em></h2>
  <p>Tell us about your tables and what you want to predict. Early use cases decide what the first release covers.</p>
  <div class="atlas-actions">
    <a class="atlas-primary" href="https://github.com/rodrigo-arenas/scikit-link/discussions">Share your use case <span aria-hidden="true">→</span></a>
    <a class="atlas-secondary" href="https://github.com/rodrigo-arenas/scikit-link">Watch the repository</a>
  </div>
</section>
</main>

<style src="../.vitepress/theme/home.css"></style>
