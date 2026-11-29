---
layout: page
title: "scikit-link: machine learning on related tables in Python"
description: "Python library for machine learning on multiple related tables with the scikit-learn API: relational features, trees, forests, boosting and clustering."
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
  <h1 id="intro-title">Machine learning<br>on <em>related tables.</em></h1>
  <p>Customers and orders, patients and visits, machines and sensor readings: keep each in its own table, and learn from the related rows of every entity with the scikit-learn API.</p>
  <div class="atlas-actions">
    <a class="atlas-primary" :href="theme.docsHome" target="_self">Read the documentation <span aria-hidden="true">→</span></a>
    <a class="atlas-secondary" :href="withBase('/relational-machine-learning')">What is relational ML?</a>
    <a class="atlas-secondary" href="https://github.com/rodrigo-arenas/scikit-link">GitHub</a>
  </div>
  <div class="atlas-install vp-doc">

```bash
pip install "scikit-link[pandas]"
```

</div>
</div>
<img class="atlas-plate atlas-light" :src="withBase('/brand/atlas-latente-light.svg')" width="560" height="378" alt="A coral thread traces one sample through two related tables to a neighborhood on the feature map.">
<img class="atlas-plate atlas-dark" :src="withBase('/brand/atlas-latente-dark.svg')" width="560" height="378" alt="A coral thread traces one sample through two related tables to a neighborhood on the feature map.">
</section>

<section class="atlas-demo" aria-label="scikit-link in thirty seconds">
  <img class="sl-demo sl-demo-light" :src="withBase('/brand/scikit-link-demo-light.gif')" width="1200" height="675" alt="Animation with real output from the quickstart data: the tables and keys of a shop database; a relational decision tree whose splits read the orders, order items and products tables; customer 4 following its path to class 1; a random forest whose trees learn different relational splits and where 93 of 100 trees vote class 1 for that customer; gradient boosting adding trees one after another, with expression importances that recover the two conditions behind the label; and pip install scikit-link.">
  <img class="sl-demo sl-demo-dark" :src="withBase('/brand/scikit-link-demo-dark.gif')" width="1200" height="675" loading="lazy" alt="Animation with real output from the quickstart data: the tables and keys of a shop database; a relational decision tree whose splits read the orders, order items and products tables; customer 4 following its path to class 1; a random forest whose trees learn different relational splits and where 93 of 100 trees vote class 1 for that customer; gradient boosting adding trees one after another, with expression importances that recover the two conditions behind the label; and pip install scikit-link.">
</section>

<section class="atlas-example" aria-labelledby="example-title">
  <div class="atlas-section-intro">
    <p class="atlas-kicker">01 · The idea</p>
    <h2 id="example-title">One row per entity</h2>
    <p>An entity, such as a customer, can have many related rows, such as orders. Follow the marked customer through both tables to see how two purchases become one feature.</p>
  </div>
  <RelationalExample />
</section>

<section class="atlas-split" aria-labelledby="api-title">
<div class="atlas-split-copy">
  <p class="atlas-kicker">02 · Two ways to use it</p>
  <h2 id="api-title">Compute features or fit a relational tree</h2>
  <ol class="atlas-paths">
    <li><b>Relational features.</b> <code>RelationalFeaturizer</code> computes one feature row per sample. Use it in a <code>Pipeline</code> with a tabular estimator such as gradient boosting.</li>
    <li><b>Relational trees, forests and gradient boosting.</b> A split can learn which related rows to count and how many are enough to take a branch.</li>
  </ol>
  <p class="atlas-note">Run <code>data.py</code> first, then paste either example into the same session. <code>db</code> holds the related tables, <code>X</code> has one row per customer, and <code>y</code> holds the labels.</p>
</div>
<div class="atlas-split-code vp-doc">

::: code-group

```python [data.py]
from sklink.datasets import make_relational_classification

# A Database of customers, orders, order items and products, and X with one
# row per customer. Build your own with sklink.Database(tables=...,
# primary_keys=..., relationships=[("orders.customer_id", "customers.customer_id")]).
db, X, y = make_relational_classification(1000, signal="conditional", random_state=0)
```

```python [featurizer.py]
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.feature_extraction import RelationalFeaturizer

pipe = make_pipeline(
    RelationalFeaturizer(db, entity="customers", key="customer_id"),
    HistGradientBoostingClassifier(),
)
print(f"accuracy {cross_val_score(pipe, X, y, cv=5).mean():.3f}")
```

```python [tree.py]
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2
)
print(export_text(tree.fit(X, y)))
```

```text [output]
accuracy 0.959
|--- exists(orders[amount > 100.06 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.06 & type == 'express']) >  0.500
|   |--- class: 1
```

:::

</div>
</section>

<section class="atlas-split atlas-split-reverse" aria-labelledby="rules-title">
<div class="atlas-split-copy">
  <p class="atlas-kicker">03 · Rules you can read</p>
  <h2 id="rules-title">Read a tree split</h2>
  <p>This illustrative tree, not the one fitted above, first counts each customer's express orders above 137.5. Customers with three or more follow the right branch to <code>premium</code>; the others are split again by country.</p>
</div>
<RuleTree />
</section>

<section class="atlas-steps" aria-labelledby="steps-title">
  <div class="atlas-section-intro">
    <p class="atlas-kicker">04 · How it works</p>
    <h2 id="steps-title">From a database to a fitted estimator</h2>
    <p>Pass the database to the estimator and the sample rows to <code>fit</code>. Cross-validation splits the sample rows while each estimator keeps a reference to the database.</p>
  </div>
  <ol class="atlas-steplist">
    <li>
      <span class="atlas-step-num">1</span>
      <h3>Describe the tables</h3>
      <p>Tables, primary keys and relationships go into an immutable <code>Database</code>. <code>X</code> keeps one row per sample.</p>
      <code class="atlas-step-sample">orders.customer_id → customers.customer_id</code>
    </li>
    <li>
      <span class="atlas-step-num">2</span>
      <h3>Search aggregations</h3>
      <p>Follow table relationships to compute counts, means, modes and shares. An aggregation can use only rows that meet a condition.</p>
      <code class="atlas-step-sample">mean(orders.amount[type == 'express'])</code>
    </li>
    <li>
      <span class="atlas-step-num">3</span>
      <h3>Fit any estimator</h3>
      <p>Use the features with gradient boosting, or fit a relational tree or forest. Tune either workflow with <code>GridSearchCV</code>.</p>
      <code class="atlas-step-sample">GridSearchCV(forest, param_grid, cv=5)</code>
    </li>
  </ol>
</section>

<section class="atlas-notes" aria-label="Working with scikit-link">
  <div>
    <h2>Training and evaluation</h2>
    <p>During <code>fit</code>, estimators learn feature definitions, categories and split thresholds from rows reachable from the training samples.</p>
  </div>
  <div>
    <h2>Features at a point in time</h2>
    <p>If events arrive over time, give each sample a cutoff and declare the event timestamp columns. Features then use only events strictly before that sample's cutoff. Static data can omit dates.</p>
  </div>
</section>

<section class="atlas-learn" aria-labelledby="learn-title">
  <h2 id="learn-title">Learn more</h2>
  <ul>
    <li><a :href="withBase('/relational-machine-learning')"><span>What is relational machine learning?</span><small>How models use related tables and where information can leak during evaluation.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/compare/')"><span>Compared with other tools</span><small>Featuretools, getML, skrub and relational deep learning, and when to use each one.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/benchmarks')"><span>Benchmarks</span><small>Datasets, training splits and tuning budgets for comparisons with flattened-table baselines.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/roadmap')"><span>Roadmap</span><small>First release: a relational featurizer, relational trees, forests and gradient boosting, clustering and anomaly detection.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
    <li><a :href="withBase('/blog/introducing-scikit-link')"><span>Introducing scikit-link</span><small>Why the project exists and what comes first.</small><span class="atlas-arrow" aria-hidden="true">→</span></a></li>
  </ul>
</section>

<section class="atlas-closing" aria-labelledby="closing-title">
  <h2 id="closing-title">Working with <em>multi-table data?</em></h2>
  <p>Share your table schema, the entity you predict for and the target you want to model.</p>
  <div class="atlas-actions">
    <a class="atlas-primary" href="https://github.com/rodrigo-arenas/scikit-link/discussions">Share your use case <span aria-hidden="true">→</span></a>
    <a class="atlas-secondary" href="https://github.com/rodrigo-arenas/scikit-link">Watch the repository</a>
  </div>
</section>
</main>

<style src="../.vitepress/theme/home.css"></style>
