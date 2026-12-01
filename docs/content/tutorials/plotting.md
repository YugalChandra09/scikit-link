---
title: "Plot schemas, trees, forests and predictions"
description: "Draw what a relational model reads, learns and predicts with sklink.plotting: schemas, trees, split search, predictions, importances and temporal splits."
---

<script setup>
import plotSchema from './figures/plot-schema.svg?url'
import plotTree from './figures/plot-tree.svg?url'
import plotSearch from './figures/plot-search.svg?url'
import plotLeafSupport from './figures/plot-leaf-support.svg?url'
import plotCoverage from './figures/plot-feature-coverage.svg?url'
import plotExplanation from './figures/plot-explanation.svg?url'
import plotImportance from './figures/plot-importance.svg?url'
import plotForest from './figures/plot-forest.svg?url'
import plotCutoffs from './figures/plot-cutoffs.svg?url'
</script>

# Plot schemas, trees, forests and predictions

**`sklink.plotting` draws a database, a fitted model or one prediction with
one call: `SchemaDisplay.from_estimator(model)`, `TreeDisplay.from_estimator(model)`
and so on. In a notebook each figure is interactive HTML; anywhere else you can
print it as text or save it as SVG, HTML or JSON.** This tutorial draws every
figure using a fitted tree, forest and featurizer.

The figures need no plotting library and load nothing from the network.
They are drawn in Python as SVG and follow the light or dark theme of
JupyterLab and VS Code, and the system light or dark setting elsewhere.

## Fit a model to draw

The synthetic shop below has four tables and a label that depends on several
of them, so the tree has something to show.

```python
from sklearn.model_selection import train_test_split
from sklink.datasets import make_relational_classification
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y = make_relational_classification(
    n_entities=400, signal="mixed", random_state=0, output="pandas"
)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=3, random_state=0
).fit(X_train, y_train)
print(f"{tree.score(X_test, y_test):.2f}")
```

<!-- output -->
```text
0.94
```

## The schema the model reads

`SchemaDisplay` draws the tables, their keys and how they link. Built from a
fitted model, it also marks the entity, the target and, with a dot, every
column the model reads. The strip below the tables shows how many child rows
each parent row has, which is where skewed relationships stand out.

```python
from sklink.plotting import SchemaDisplay

schema = SchemaDisplay.from_estimator(tree, y_train)
schema.save("plot-schema.svg")
```

<a :href="plotSchema"><img :src="plotSchema" alt="Schema of the shop: customers, orders, order items and products. Dots mark the customer and order columns the tree reads; histograms show how many orders each customer has."></a>

Before fitting anything, `SchemaDisplay.from_database(db, entity="customers")`
draws the same tables without the model's marks: a quick check that the keys
and relationships are the ones you meant.

## The fitted tree

`TreeDisplay` draws every node as a card with its question, its number of
samples and its class mix. Pass rows of `X` to trace their path: here the
first test customer, in coral.

```python
from sklink.plotting import TreeDisplay

view = TreeDisplay.from_estimator(tree, X_test.iloc[[0]])
view.save("plot-tree.svg")
```

<a :href="plotTree"><img :src="plotTree" alt="A relational decision tree of depth three. The first question is whether a customer has an express order above 100; the path of one customer runs through two questions to a leaf of class 0."></a>

In a notebook, clicking a node opens its detail. `max_depth` (default 4)
limits how many levels are drawn, which keeps large trees readable.

Every display also prints as plain text, which is what a terminal shows:

```python
print(view.to_text())
```

<!-- output -->
```text
|--- exists(orders[amount > 100.0 & type == 'express']) <= 0.5
|   |--- proportion(orders[noise_child_2 > -2.82 & type == 'pickup']) <= 0.17
|   |   |--- class: 0
|   |--- proportion(orders[noise_child_2 > -2.82 & type == 'pickup']) > 0.17
|   |   |--- x_root_0 <= -0.325
|   |   |   |--- class: 1
|   |   |--- x_root_0 > -0.325
|   |   |   |--- class: 0
|--- exists(orders[amount > 100.0 & type == 'express']) > 0.5
|   |--- x_root_0 <= 0.1167
|   |   |--- noise_root_0 <= -2.452
|   |   |   |--- class: 0
|   |   |--- noise_root_0 > -2.452
|   |   |   |--- class: 1
|   |--- x_root_0 > 0.1167
|   |   |--- proportion(orders[type == 'pickup']) <= 0.17
|   |   |   |--- class: 0
|   |   |--- proportion(orders[type == 'pickup']) > 0.17
|   |   |   |--- class: 1
```

## Why the tree chose a question

While it grows, the tree scores many questions at each node and keeps the
best. With `record_candidates` (5 by default), it remembers the runners-up.
`SearchDisplay` prints each expression and its score beside a common scale.
At this root, three different expressions achieve the same decrease in impurity.
The ring marks the one the tree uses.
Forests and gradient boosting models keep none by default; set
`record_candidates` on them and pass one of their trees, such as
`forest.estimators_[0]` or `boosting.estimators_[0, 0]`.

```python
from sklink.plotting import SearchDisplay

search = SearchDisplay.from_estimator(tree, node=0)
search.save("plot-search.svg")
print(search.to_text())
```

<!-- output -->
```text
node 0 (depth 0, 300 samples): 5 best questions recorded
 * 51.57  exists(orders[amount > 100.0 & type == 'express']) <= 0.5
   51.57  mean(orders.amount[amount > 91.175 & type == 'express']) <= 100
   51.57  sum(orders.amount[amount > 100.0 & type == 'express']) <= 0
   41.3  proportion(orders[amount <= 94.195 & type == 'pickup']) <= 0.1094
   33.17  mean(orders.noise_child_0[amount > 91.08500000000001 & type == 'express']) <= 1.165
A tie in raw impurity decrease with the runner-up
Every recorded question filters the rows it aggregates
```

<a :href="plotSearch"><img :src="plotSearch" alt="The five best questions scored at the root, the chosen one first, with the impurity decrease of each."></a>

## Where do new samples land in the tree?

`LeafSupportDisplay` compares the share of training rows and the share of a
second population that reach each leaf. Read across a row to compare the two
shares. For example, leaf 12 receives 10.3% of the training customers and
16% of the held-out customers, a difference of 5.7 percentage points. The
comparison only needs their features.

```python
from sklink.plotting import LeafSupportDisplay

support = LeafSupportDisplay.from_estimator(tree, X_test)
support.save("plot-leaf-support.svg")
```

<a :href="plotLeafSupport"><img :src="plotLeafSupport" alt="The share of training and held-out customers reaching each leaf of the same fitted tree."></a>

## Which features have missing values?

A conditional mean can be missing for a customer with no matching orders,
even when the count of those orders is a valid zero. Use
`FeatureCoverageDisplay` to see which fitted features produce missing values
most often on the population you plan to score. Each row of that population
counts once, including repeated customers. This example focuses on order
counts and mean amounts by order type.

```python
from sklink.feature_extraction import RelationalFeaturizer
from sklink.plotting import FeatureCoverageDisplay

features = RelationalFeaturizer(
    db,
    entity="customers",
    key="customer_id",
    passthrough=False,
    include=["count(orders)", "mean(orders.amount)", "mean(orders.amount*type ==*)"],
).fit(X_train)
coverage = FeatureCoverageDisplay.from_estimator(features, X_test)
coverage.save("plot-feature-coverage.svg")
```

<a :href="plotCoverage"><img :src="plotCoverage" alt="Missing mean order amounts by order type among the 100 held-out customers."></a>

## Why one sample got its prediction

`ExplanationDisplay` follows one sample through the tree. Each question is a
number line with the threshold and the sample's value, so you see how close
the sample was to going the other way.

```python
from sklink.plotting import ExplanationDisplay

explanation = ExplanationDisplay.from_estimator(tree, X_test, sample=0)
explanation.save("plot-explanation.svg")
print(explanation.to_text())
```

<!-- output -->
```text
sample 0: class 0
  1. exists(orders[amount > 100.0 & type == 'express']) = 0 <= 0.5, goes left
  2. proportion(orders[noise_child_2 > -2.82 & type == 'pickup']) = 0.07692 <= 0.17, goes left
```

<a :href="plotExplanation"><img :src="plotExplanation" alt="Two questions on number lines, each with the threshold and the value of the first test customer."></a>

For a forest, the same display lists the expressions on the sample's paths
across the trees, each weighted by the share of training samples that reach
those nodes; the weights sum to 1. It shows which expressions the prediction
relied on, not in which direction they moved it.

## Where the importance comes from

`ImportanceDisplay` groups the importance of a tree or forest from tables, to
columns, to primitives such as `mean` or `proportion`. It answers questions a
flat list cannot, such as how much of the model rests on the orders table.

```python
from sklink.plotting import ImportanceDisplay

importance = ImportanceDisplay.from_estimator(tree)
importance.save("plot-importance.svg")
```

<a :href="plotImportance"><img :src="plotImportance" alt="Flows of importance from tables to columns to primitives."></a>

## How a forest fitted

`ForestDisplay` shows the score as trees are added, the size of the trees and
which expressions each tree asks, and how close to its root. A score curve
that is still rising asks for more trees; a flat one says you can use fewer. It
draws a gradient boosting model too, with its test score after each
iteration.

```python
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.plotting import ForestDisplay

forest = RelationalRandomForestClassifier(
    db, entity="customers", key="customer_id", n_estimators=50, random_state=0
).fit(X_train, y_train)
forest_view = ForestDisplay.from_estimator(
    forest, X_train, y_train, X_test=X_test, y_test=y_test
)
forest_view.save("plot-forest.svg")
```

<a :href="plotForest"><img :src="plotForest" alt="Out-of-bag and test accuracy by number of trees, the number of leaves per tree, and which expressions each of the 50 trees asks."></a>

The out-of-bag curve needs the training data (`X_train`, `y_train`); the test
curve needs `X_test` and `y_test`. Both are optional.

## Temporal splits

With a cutoff per sample, `CutoffSplitDisplay` draws which cutoff dates
train and which test in each split of a
[`TemporalCutoffSplit`](./time-and-cutoffs). It makes gaps and label horizons
visible before you trust a score.

```python
from sklink.model_selection import TemporalCutoffSplit
from sklink.plotting import CutoffSplitDisplay

db_time, X_time, y_time = make_relational_classification(
    n_entities=200, with_time=True, n_cutoffs=6, random_state=0
)
cv = TemporalCutoffSplit(time="cutoff", n_splits=3, gap="30D")
splits = CutoffSplitDisplay.from_splitter(cv, X_time, y_time)
splits.save("plot-cutoffs.svg")
print(splits.to_text())
```

<!-- output -->
```text
TemporalCutoffSplit(n_splits=3, gap='30D'): 3 splits over 6 cutoffs, gap 30 days
  split 1: train 2024-03-31 to 2024-09-27 (600 rows) · test 2024-12-26 (200 rows)
  split 2: train 2024-03-31 to 2024-12-26 (800 rows) · test 2025-03-26 (200 rows)
  split 3: train 2024-03-31 to 2025-03-26 (1,000 rows) · test 2025-06-24 (200 rows)
```

<a :href="plotCutoffs"><img :src="plotCutoffs" alt="Three temporal splits over six cutoff dates: each trains on earlier cutoffs and tests on a later one, 30 days apart."></a>

## Watch a fit while it runs

With scikit-learn 1.9 or later, `LiveFit` is a callback that draws the
progress of `fit` while it runs: trees done and the time left for a forest,
iterations for gradient boosting, nodes grown for a tree. When the fit ends it becomes a display like the others.

```python
from sklink.plotting import LiveFit

live = LiveFit(output="none")  # "auto" draws in a notebook or a terminal
forest.set_callbacks(live).fit(X_train, y_train)
print(live.record_["status"], live.record_["done"])
```

<!-- output -->
```text
finished 50
```

## Save, share and redraw

Every display has the same methods:

| Method | Returns or writes |
| --- | --- |
| `show()` | Shows the figure where the code runs: a notebook output or the browser |
| `save(path)` | An `.svg`, `.html` or `.json` file, chosen by the extension |
| `to_svg()` | A standalone SVG document, without interaction |
| `to_html()` | An HTML fragment with inline CSS and JavaScript |
| `to_text()` | A plain-text summary, also what a terminal prints |
| `to_dict()` | The data of the figure, JSON-serializable |

The constructors also accept the dictionaries of
[`sklink.inspection`](./inspect-and-explain), such as `export_dict(tree)`.
You can redraw a figure from saved JSON on a machine that has neither the
model nor the data, with the same display class:

<!-- skip -->
```python
import json
from sklink.plotting import TreeDisplay

with open("tree.json") as f:
    TreeDisplay(**json.load(f)["data"])
```

## Figures at a glance

| Display | Built with | Shows |
| --- | --- | --- |
| `SchemaDisplay` | `from_database(db)`, `from_estimator(model, y)` | Tables, keys, relationships, the columns a model reads |
| `TreeDisplay` | `from_estimator(tree, X=None)` | The fitted tree, with the path of some samples |
| `SearchDisplay` | `from_estimator(tree, node=0)` | The questions scored at one node |
| `LeafSupportDisplay` | `from_estimator(tree, X)` | Training and supplied population shares at each leaf |
| `FeatureCoverageDisplay` | `from_estimator(featurizer, X)` | Which output features are missing most often |
| `ExplanationDisplay` | `from_estimator(model, X, sample=0)` | Why one sample got its prediction |
| `ImportanceDisplay` | `from_estimator(model)` | Importance by table, column and primitive |
| `ForestDisplay` | `from_estimator(forest, X, y, X_test=, y_test=)` | Score by number of trees (or boosting iterations), tree sizes, expressions per tree |
| `CutoffSplitDisplay` | `from_splitter(cv, X, y)` | Train and test cutoffs of each temporal split |
| `LiveFit` | `model.set_callbacks(LiveFit())` | The progress of a fit, then its summary |

Next: [inspect and explain](./inspect-and-explain) a model with the functions
behind these figures, or [save and deploy](./save-and-deploy) it.
