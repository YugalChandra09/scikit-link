---
url: /dev/api/sklink.ensemble.md
description: API reference of sklink.ensemble. Random forests of relational decision trees.
---

::: v-pre

# `sklink.ensemble` {#sklink.ensemble}

Random forests of relational decision trees.

**Classes:**

* [**RelationalRandomForestClassifier**](#sklink.ensemble.RelationalRandomForestClassifier) – Random forest of relational decision tree classifiers.
* [**RelationalRandomForestRegressor**](#sklink.ensemble.RelationalRandomForestRegressor) – Random forest of relational decision tree regressors.

## `sklink.ensemble.RelationalRandomForestClassifier` {#sklink.ensemble.RelationalRandomForestClassifier}

```python
RelationalRandomForestClassifier(database: Database | None = None, *, entity: str | None = None, key: str | int | Sequence[str | int] | None = None, time: str | int | None = None, n_estimators: int = 100, criterion: Literal['gini', 'entropy', 'log_loss'] = 'gini', max_depth: int | None = None, min_samples_split: int | float = 2, min_samples_leaf: int | float = 1, min_weight_fraction_leaf: float = 0.0, max_features: int | float | Literal['sqrt', 'log2'] | None = 'sqrt', max_leaf_nodes: int | None = None, min_impurity_decrease: float = 0.0, bootstrap: bool = True, max_samples: int | float | None = None, oob_score: bool | Callable[..., float] = False, class_weight: dict[Any, float] | Literal['balanced', 'balanced_subsample'] | None = None, max_relationship_depth: int = 2, max_lookup_depth: int = 1, primitives: Literal['default'] | Sequence[str] = 'default', max_conditions: int = 1, max_bins: int = 255, max_condition_bins: int = 32, max_categories: int = 32, record_candidates: int = 0, allow_reverse_paths: bool = False, handle_unknown_entity: Literal['error', 'empty'] = 'error', n_jobs: int | None = None, random_state: int | np.random.RandomState | None = None, verbose: int = 0) -> None
```

Bases: [ClassifierMixin](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html), BaseRelationalForest

Random forest of relational decision tree classifiers.

Each tree is a [`RelationalDecisionTreeClassifier`](./sklink.tree#sklink.tree.RelationalDecisionTreeClassifier)
grown on a bootstrap sample of the rows of `X`; the forest averages
their class probabilities. Candidate expressions are evaluated and binned
once for the whole forest and shared by all trees. With `database=None`
it is a standard random forest on the columns of `X`.

**Parameters:**

* **database** ([Database](./sklink.database#sklink.database.Database)) – Related tables. `None` gives a standard forest on `X`.
* **entity** ([str](https://docs.python.org/3/library/stdtypes.html#str)) – Table whose rows are the samples; required with a database.
* **key** (([str](https://docs.python.org/3/library/stdtypes.html#str), [int](https://docs.python.org/3/library/functions.html#int) or sequence)) – Column(s) of `X` holding the entity key.
* **time** ([str](https://docs.python.org/3/library/stdtypes.html#str) or [int](https://docs.python.org/3/library/functions.html#int)) – Column of `X` with the cutoff of each sample; `None` is static.
* **n\_estimators** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of trees.
* **criterion** ((gini, entropy, log_loss)) – Impurity measure.
* **max_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum depth of each tree.
* **min_samples_split** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Minimum number of samples to split a node.
* **min_samples_leaf** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Minimum number of samples in each leaf.
* **min_weight_fraction_leaf** ([float](https://docs.python.org/3/library/functions.html#float)) – Minimum fraction of the total sample weight in each leaf.
* **max_features** (([int](https://docs.python.org/3/library/functions.html#int), [float](https://docs.python.org/3/library/functions.html#float), {sqrt, log2} or None)) – Number of candidate groups tried at each node (see the tree).
* **max_leaf_nodes** ([int](https://docs.python.org/3/library/functions.html#int)) – Grow each tree best-first with at most this many leaves.
* **min_impurity_decrease** ([float](https://docs.python.org/3/library/functions.html#float)) – A node is split only if the weighted impurity decrease reaches this.
* **bootstrap** ([bool](https://docs.python.org/3/library/functions.html#bool)) – Draw a bootstrap sample of the rows of `X` for each tree. Rows are
  drawn with probability proportional to `sample_weight` (times the
  class weights), and each tree weighs its rows by how often they were
  drawn, as in scikit-learn 1.9 whatever version is installed. With
  `False` every tree sees every row with its weight.
* **max_samples** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Size of each bootstrap sample: all rows when `None`, that many draws
  for an int (it may exceed the number of rows), and that fraction of the
  number of rows, or of the total `sample_weight` when it is given,
  for a float.
* **oob_score** ([bool](https://docs.python.org/3/library/functions.html#bool) or [callable](https://docs.python.org/3/library/functions.html#callable)) – Score the forest on the rows each tree did not draw. A callable is
  called as `score(y_true, y_pred)`.
* **class_weight** (([dict](https://docs.python.org/3/library/stdtypes.html#dict), balanced, balanced_subsample or None)) – Weights of the classes; `"balanced_subsample"` recomputes them for
  each bootstrap sample.
* **max_relationship_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum number of relationship hops of a path.
* **max_lookup_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum number of many-to-one hops from the rows a path aggregates to
  the columns its conditions read, such as
  `proportion(orders.order_items[products.category == 'toys'])`. These
  lookups start where `max_relationship_depth` stops and do not count
  as hops of it. `0` keeps conditions on the last table of the path.
  A numeric column of a looked-up table gets
  `max(2, max_condition_bins // 4)` candidate cuts.
* **primitives** ("default" or sequence of str) – Primitives of the unconditioned aggregates.
* **max_conditions** ([int](https://docs.python.org/3/library/functions.html#int)) – Conditions learned inside an aggregate: 0, 1 or 2.
* **max_bins** ([int](https://docs.python.org/3/library/functions.html#int)) – Thresholds per base feature.
* **max_condition_bins** ([int](https://docs.python.org/3/library/functions.html#int)) – Candidate cuts per numeric condition column before refinement; a
  quarter of it, at least 2, for a column of a looked-up table (see
  `max_lookup_depth`).
* **max_categories** ([int](https://docs.python.org/3/library/functions.html#int)) – Most frequent categories tried in conditions.
* **record_candidates** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of best questions each tree keeps for each split node, in
  `tree_.candidates` of its estimator (see the tree). `0` keeps none.
* **allow_reverse_paths** ([bool](https://docs.python.org/3/library/functions.html#bool)) – Allow paths that read rows of other entities through shared tables.
* **handle_unknown_entity** ((error, empty)) – What to do with keys that are not in the entity table.
* **n\_jobs** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of trees grown in parallel, in worker processes unless another
  joblib backend is configured. Results do not depend on it.
* **random_state** (([int](https://docs.python.org/3/library/functions.html#int), RandomState or None)) – Controls bootstrapping and the sampling of `max_features`.
* **verbose** ([int](https://docs.python.org/3/library/functions.html#int)) – Verbosity of the parallel loop.

**Attributes:**

* **estimators\_** (list of RelationalDecisionTreeClassifier) – Fitted trees: `n_estimators` of them, unless a callback stopped
  the fit (see Notes).
* **estimators_samples\_** (list of ndarray) – Indices of the rows of `X` drawn for each tree, with repetitions and
  in draw order, as in scikit-learn.
* **classes\_** (ndarray of shape (n_classes,)) – Class labels.
* **n\_classes\_** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of classes.
* **expressions\_** (tuple of Expression) – Distinct questions used by all trees.
* **feature_importances\_** (ndarray of shape (n_features_in\_,)) – Mean impurity-based importance per column of `X`.
* **expression_importances\_** ([dict](https://docs.python.org/3/library/stdtypes.html#dict)) – Importance per canonical expression name, averaged over the trees and
  normalized to sum to one, in decreasing order.
* **oob_score\_** ([float](https://docs.python.org/3/library/functions.html#float)) – Out-of-bag accuracy (or the given score); only with `oob_score`.
* **oob_decision_function\_** (ndarray of shape (n_samples, n_classes)) – Out-of-bag class probabilities; only with `oob_score`.
* [**schema\_**](#sklink.ensemble.RelationalRandomForestClassifier.schema_) ([Schema](./sklink.database#sklink.database.Schema) or None) – Part of the database schema the model reads.
* **visibility\_** (Visibility) – Visibility rules used during fit.
* **n\_features_in\_** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of columns of `X`.
* **feature_names_in\_** (ndarray of shape (n_features_in\_,)) – Column names of `X` when it has them.

With scikit-learn 1.9 or later the forest supports scikit-learn's
experimental callbacks: set them with `set_callbacks`, for example
[`sklearn.callback.ProgressBar`](https://scikit-learn.org/stable/modules/generated/sklearn.callback.ProgressBar.html). The `"fit"` task has
`n_estimators` subtasks named `"tree"`, one per tree in the order of
`estimators_`: subtask `i` is `estimators_[i]`. They begin and end in
the main process as each tree comes back from the workers, whatever
`n_jobs`. The workers get no callback, so the trees report no node
subtasks. As scikit-learn specifies, a true return of `on_fit_task_end`
asks to stop the iterations: for a tree, no further tree is grown (those
already running are cancelled) and the forest is fitted with the trees
grown so far, which are those of the full forest. `estimators_` and
`estimators_samples_` then have fewer than `n_estimators` entries,
which the parameter keeps. The `"fit"` task gets `X`, `y` and, when
given, `metadata={"sample_weight": ...}`, and its end the fitted forest.
Callbacks that never ask to stop change nothing that is learned. With
scikit-learn 1.8 there is no `set_callbacks`.

**Examples:**

```pycon
>>> from sklink.datasets import make_relational_classification
>>> from sklink.ensemble import RelationalRandomForestClassifier
>>> db, X, y = make_relational_classification(
...     300, signal="conditional", output="numpy", random_state=0
... )
>>> forest = RelationalRandomForestClassifier(
...     db, entity="customers", key=0, n_estimators=10,
...     max_conditions=2, random_state=0,
... ).fit(X, y)
>>> forest.predict_proba(X).shape
(300, 2)
```

**Functions:**

* [**apply**](#sklink.ensemble.RelationalRandomForestClassifier.apply) – Leaf index of every sample in every tree.
* [**fit**](#sklink.ensemble.RelationalRandomForestClassifier.fit) – Grow the trees.
* [**predict**](#sklink.ensemble.RelationalRandomForestClassifier.predict) – Class with the highest mean probability.
* [**predict_log_proba**](#sklink.ensemble.RelationalRandomForestClassifier.predict_log_proba) – Logarithm of `predict_proba`.
* [**predict_proba**](#sklink.ensemble.RelationalRandomForestClassifier.predict_proba) – Mean class probabilities of the trees.

### `sklink.ensemble.RelationalRandomForestClassifier.allow_reverse_paths` {#sklink.ensemble.RelationalRandomForestClassifier.allow_reverse_paths}

```python
allow_reverse_paths = allow_reverse_paths
```

### `sklink.ensemble.RelationalRandomForestClassifier.apply` {#sklink.ensemble.RelationalRandomForestClassifier.apply}

```python
apply(X: Any) -> npt.NDArray[np.int64]
```

Leaf index of every sample in every tree.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **X\_leaves** (ndarray of shape (n_samples, n_estimators)) – Leaf of each sample in each tree.

### `sklink.ensemble.RelationalRandomForestClassifier.bootstrap` {#sklink.ensemble.RelationalRandomForestClassifier.bootstrap}

```python
bootstrap = bootstrap
```

### `sklink.ensemble.RelationalRandomForestClassifier.class_weight` {#sklink.ensemble.RelationalRandomForestClassifier.class_weight}

```python
class_weight = class_weight
```

### `sklink.ensemble.RelationalRandomForestClassifier.criterion` {#sklink.ensemble.RelationalRandomForestClassifier.criterion}

```python
criterion = criterion
```

### `sklink.ensemble.RelationalRandomForestClassifier.database` {#sklink.ensemble.RelationalRandomForestClassifier.database}

```python
database = database
```

### `sklink.ensemble.RelationalRandomForestClassifier.entity` {#sklink.ensemble.RelationalRandomForestClassifier.entity}

```python
entity = entity
```

### `sklink.ensemble.RelationalRandomForestClassifier.fit` {#sklink.ensemble.RelationalRandomForestClassifier.fit}

```python
fit(X: Any, y: Any, sample_weight: Any = None) -> Self
```

Grow the trees.

With scikit-learn 1.9 or later, callbacks set with `set_callbacks`
follow the fit: see `RelationalRandomForestClassifier`.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table: entity key, optional cutoff and sample features.
* **y** (array-like of shape (n_samples,)) – Class labels.
* **sample_weight** (array-like of shape (n_samples,)) – Sample weights. With `bootstrap=True` they set how often each
  row is drawn; integer weights then match repeating rows in
  distribution, not tree by tree. The bins and condition cuts shared
  by all trees are learned once from these weights, not from any
  bootstrap sample, and a row of weight zero is ignored as if it were
  not in `X`.

**Returns:**

* **self** ([RelationalRandomForestClassifier](#sklink.ensemble.RelationalRandomForestClassifier)) – Fitted estimator.

### `sklink.ensemble.RelationalRandomForestClassifier.handle_unknown_entity` {#sklink.ensemble.RelationalRandomForestClassifier.handle_unknown_entity}

```python
handle_unknown_entity = handle_unknown_entity
```

### `sklink.ensemble.RelationalRandomForestClassifier.key` {#sklink.ensemble.RelationalRandomForestClassifier.key}

```python
key = key
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_bins` {#sklink.ensemble.RelationalRandomForestClassifier.max_bins}

```python
max_bins = max_bins
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_categories` {#sklink.ensemble.RelationalRandomForestClassifier.max_categories}

```python
max_categories = max_categories
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_condition_bins` {#sklink.ensemble.RelationalRandomForestClassifier.max_condition_bins}

```python
max_condition_bins = max_condition_bins
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_conditions` {#sklink.ensemble.RelationalRandomForestClassifier.max_conditions}

```python
max_conditions = max_conditions
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_depth` {#sklink.ensemble.RelationalRandomForestClassifier.max_depth}

```python
max_depth = max_depth
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_features` {#sklink.ensemble.RelationalRandomForestClassifier.max_features}

```python
max_features = max_features
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_leaf_nodes` {#sklink.ensemble.RelationalRandomForestClassifier.max_leaf_nodes}

```python
max_leaf_nodes = max_leaf_nodes
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_lookup_depth` {#sklink.ensemble.RelationalRandomForestClassifier.max_lookup_depth}

```python
max_lookup_depth = max_lookup_depth
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_relationship_depth` {#sklink.ensemble.RelationalRandomForestClassifier.max_relationship_depth}

```python
max_relationship_depth = max_relationship_depth
```

### `sklink.ensemble.RelationalRandomForestClassifier.max_samples` {#sklink.ensemble.RelationalRandomForestClassifier.max_samples}

```python
max_samples = max_samples
```

### `sklink.ensemble.RelationalRandomForestClassifier.min_impurity_decrease` {#sklink.ensemble.RelationalRandomForestClassifier.min_impurity_decrease}

```python
min_impurity_decrease = min_impurity_decrease
```

### `sklink.ensemble.RelationalRandomForestClassifier.min_samples_leaf` {#sklink.ensemble.RelationalRandomForestClassifier.min_samples_leaf}

```python
min_samples_leaf = min_samples_leaf
```

### `sklink.ensemble.RelationalRandomForestClassifier.min_samples_split` {#sklink.ensemble.RelationalRandomForestClassifier.min_samples_split}

```python
min_samples_split = min_samples_split
```

### `sklink.ensemble.RelationalRandomForestClassifier.min_weight_fraction_leaf` {#sklink.ensemble.RelationalRandomForestClassifier.min_weight_fraction_leaf}

```python
min_weight_fraction_leaf = min_weight_fraction_leaf
```

### `sklink.ensemble.RelationalRandomForestClassifier.n_estimators` {#sklink.ensemble.RelationalRandomForestClassifier.n_estimators}

```python
n_estimators = n_estimators
```

### `sklink.ensemble.RelationalRandomForestClassifier.n_jobs` {#sklink.ensemble.RelationalRandomForestClassifier.n_jobs}

```python
n_jobs = n_jobs
```

### `sklink.ensemble.RelationalRandomForestClassifier.oob_score` {#sklink.ensemble.RelationalRandomForestClassifier.oob_score}

```python
oob_score = oob_score
```

### `sklink.ensemble.RelationalRandomForestClassifier.predict` {#sklink.ensemble.RelationalRandomForestClassifier.predict}

```python
predict(X: Any) -> np.ndarray
```

Class with the highest mean probability.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **y\_pred** (ndarray of shape (n_samples,)) – Predicted labels.

### `sklink.ensemble.RelationalRandomForestClassifier.predict_log_proba` {#sklink.ensemble.RelationalRandomForestClassifier.predict_log_proba}

```python
predict_log_proba(X: Any) -> np.ndarray
```

Logarithm of `predict_proba`.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **log_proba** (ndarray of shape (n_samples, n_classes)) – Columns in the order of `classes_`.

### `sklink.ensemble.RelationalRandomForestClassifier.predict_proba` {#sklink.ensemble.RelationalRandomForestClassifier.predict_proba}

```python
predict_proba(X: Any) -> np.ndarray
```

Mean class probabilities of the trees.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **proba** (ndarray of shape (n_samples, n_classes)) – Columns in the order of `classes_`.

### `sklink.ensemble.RelationalRandomForestClassifier.primitives` {#sklink.ensemble.RelationalRandomForestClassifier.primitives}

```python
primitives = primitives
```

### `sklink.ensemble.RelationalRandomForestClassifier.random_state` {#sklink.ensemble.RelationalRandomForestClassifier.random_state}

```python
random_state = random_state
```

### `sklink.ensemble.RelationalRandomForestClassifier.record_candidates` {#sklink.ensemble.RelationalRandomForestClassifier.record_candidates}

```python
record_candidates = record_candidates
```

### `sklink.ensemble.RelationalRandomForestClassifier.schema_` {#sklink.ensemble.RelationalRandomForestClassifier.schema\_}

```python
schema_: Schema | None
```

### `sklink.ensemble.RelationalRandomForestClassifier.time` {#sklink.ensemble.RelationalRandomForestClassifier.time}

```python
time = time
```

### `sklink.ensemble.RelationalRandomForestClassifier.verbose` {#sklink.ensemble.RelationalRandomForestClassifier.verbose}

```python
verbose = verbose
```

## `sklink.ensemble.RelationalRandomForestRegressor` {#sklink.ensemble.RelationalRandomForestRegressor}

```python
RelationalRandomForestRegressor(database: Database | None = None, *, entity: str | None = None, key: str | int | Sequence[str | int] | None = None, time: str | int | None = None, n_estimators: int = 100, criterion: Literal['squared_error'] = 'squared_error', max_depth: int | None = None, min_samples_split: int | float = 2, min_samples_leaf: int | float = 1, min_weight_fraction_leaf: float = 0.0, max_features: int | float | Literal['sqrt', 'log2'] | None = 1.0, max_leaf_nodes: int | None = None, min_impurity_decrease: float = 0.0, bootstrap: bool = True, max_samples: int | float | None = None, oob_score: bool | Callable[..., float] = False, max_relationship_depth: int = 2, max_lookup_depth: int = 1, primitives: Literal['default'] | Sequence[str] = 'default', max_conditions: int = 1, max_bins: int = 255, max_condition_bins: int = 32, max_categories: int = 32, record_candidates: int = 0, allow_reverse_paths: bool = False, handle_unknown_entity: Literal['error', 'empty'] = 'error', n_jobs: int | None = None, random_state: int | np.random.RandomState | None = None, verbose: int = 0) -> None
```

Bases: [RegressorMixin](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html), BaseRelationalForest

Random forest of relational decision tree regressors.

Same parameters as `RelationalRandomForestClassifier` without
`class_weight`; `criterion` is `"squared_error"` and `max_features`
defaults to `1.0`, as in scikit-learn.

**Parameters:**

* **database** ([Database](./sklink.database#sklink.database.Database)) – Related tables. `None` gives a standard forest on `X`.
* **entity** ([str](https://docs.python.org/3/library/stdtypes.html#str)) – Table whose rows are the samples; required with a database.
* **key** (([str](https://docs.python.org/3/library/stdtypes.html#str), [int](https://docs.python.org/3/library/functions.html#int) or sequence)) – Column(s) of `X` holding the entity key.
* **time** ([str](https://docs.python.org/3/library/stdtypes.html#str) or [int](https://docs.python.org/3/library/functions.html#int)) – Column of `X` with the cutoff of each sample; `None` is static.
* **n\_estimators** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of trees.
* **criterion** (squared_error) – Impurity measure.
* **max_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum depth of each tree.
* **min_samples_split** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Minimum number of samples to split a node.
* **min_samples_leaf** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Minimum number of samples in each leaf.
* **min_weight_fraction_leaf** ([float](https://docs.python.org/3/library/functions.html#float)) – Minimum fraction of the total sample weight in each leaf.
* **max_features** (([int](https://docs.python.org/3/library/functions.html#int), [float](https://docs.python.org/3/library/functions.html#float), {sqrt, log2} or None)) – Number of candidate groups tried at each node.
* **max_leaf_nodes** ([int](https://docs.python.org/3/library/functions.html#int)) – Grow each tree best-first with at most this many leaves.
* **min_impurity_decrease** ([float](https://docs.python.org/3/library/functions.html#float)) – A node is split only if the weighted impurity decrease reaches this.
* **bootstrap** ([bool](https://docs.python.org/3/library/functions.html#bool)) – Draw a bootstrap sample of the rows of `X` for each tree. Rows are
  drawn with probability proportional to `sample_weight` (times the
  class weights), and each tree weighs its rows by how often they were
  drawn, as in scikit-learn 1.9 whatever version is installed. With
  `False` every tree sees every row with its weight.
* **max_samples** ([int](https://docs.python.org/3/library/functions.html#int) or [float](https://docs.python.org/3/library/functions.html#float)) – Size of each bootstrap sample: all rows when `None`, that many draws
  for an int (it may exceed the number of rows), and that fraction of the
  number of rows, or of the total `sample_weight` when it is given,
  for a float.
* **oob_score** ([bool](https://docs.python.org/3/library/functions.html#bool) or [callable](https://docs.python.org/3/library/functions.html#callable)) – Score the forest (R², or the given score) on the rows each tree did
  not draw.
* **max_relationship_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum number of relationship hops of a path.
* **max_lookup_depth** ([int](https://docs.python.org/3/library/functions.html#int)) – Maximum number of many-to-one hops from the rows a path aggregates to
  the columns its conditions read, such as
  `proportion(orders.order_items[products.category == 'toys'])`. These
  lookups start where `max_relationship_depth` stops and do not count
  as hops of it. `0` keeps conditions on the last table of the path.
  A numeric column of a looked-up table gets
  `max(2, max_condition_bins // 4)` candidate cuts.
* **primitives** ("default" or sequence of str) – Primitives of the unconditioned aggregates.
* **max_conditions** ([int](https://docs.python.org/3/library/functions.html#int)) – Conditions learned inside an aggregate: 0, 1 or 2.
* **max_bins** ([int](https://docs.python.org/3/library/functions.html#int)) – Thresholds per base feature.
* **max_condition_bins** ([int](https://docs.python.org/3/library/functions.html#int)) – Candidate cuts per numeric condition column before refinement; a
  quarter of it, at least 2, for a column of a looked-up table (see
  `max_lookup_depth`).
* **max_categories** ([int](https://docs.python.org/3/library/functions.html#int)) – Most frequent categories tried in conditions.
* **record_candidates** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of best questions each tree keeps for each split node, in
  `tree_.candidates` of its estimator (see the tree). `0` keeps none.
* **allow_reverse_paths** ([bool](https://docs.python.org/3/library/functions.html#bool)) – Allow paths that read rows of other entities through shared tables.
* **handle_unknown_entity** ((error, empty)) – What to do with keys that are not in the entity table.
* **n\_jobs** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of trees grown in parallel, in worker processes unless another
  joblib backend is configured. Results do not depend on it.
* **random_state** (([int](https://docs.python.org/3/library/functions.html#int), RandomState or None)) – Controls bootstrapping and the sampling of `max_features`.
* **verbose** ([int](https://docs.python.org/3/library/functions.html#int)) – Verbosity of the parallel loop.

**Attributes:**

* **estimators\_** (list of RelationalDecisionTreeRegressor) – Fitted trees: `n_estimators` of them, unless a callback stopped
  the fit (see Notes).
* **estimators_samples\_** (list of ndarray) – Indices of the rows of `X` drawn for each tree, with repetitions and
  in draw order, as in scikit-learn.
* **expressions\_** (tuple of Expression) – Distinct questions used by all trees.
* **feature_importances\_** (ndarray of shape (n_features_in\_,)) – Mean impurity-based importance per column of `X`.
* **expression_importances\_** ([dict](https://docs.python.org/3/library/stdtypes.html#dict)) – Importance per canonical expression name, averaged over the trees and
  normalized to sum to one, in decreasing order.
* **oob_score\_** ([float](https://docs.python.org/3/library/functions.html#float)) – Out-of-bag R² (or the given score); only with `oob_score`.
* **oob_prediction\_** (ndarray of shape (n_samples,)) – Out-of-bag predictions; only with `oob_score`.
* [**schema\_**](#sklink.ensemble.RelationalRandomForestRegressor.schema_) ([Schema](./sklink.database#sklink.database.Schema) or None) – Part of the database schema the model reads.
* **visibility\_** (Visibility) – Visibility rules used during fit.
* **n\_features_in\_** ([int](https://docs.python.org/3/library/functions.html#int)) – Number of columns of `X`.
* **feature_names_in\_** (ndarray of shape (n_features_in\_,)) – Column names of `X` when it has them.

With scikit-learn 1.9 or later, `set_callbacks` follows the fit tree by
tree, as described for `RelationalRandomForestClassifier`.

**Functions:**

* [**apply**](#sklink.ensemble.RelationalRandomForestRegressor.apply) – Leaf index of every sample in every tree.
* [**fit**](#sklink.ensemble.RelationalRandomForestRegressor.fit) – Grow the trees.
* [**predict**](#sklink.ensemble.RelationalRandomForestRegressor.predict) – Mean prediction of the trees.

### `sklink.ensemble.RelationalRandomForestRegressor.allow_reverse_paths` {#sklink.ensemble.RelationalRandomForestRegressor.allow_reverse_paths}

```python
allow_reverse_paths = allow_reverse_paths
```

### `sklink.ensemble.RelationalRandomForestRegressor.apply` {#sklink.ensemble.RelationalRandomForestRegressor.apply}

```python
apply(X: Any) -> npt.NDArray[np.int64]
```

Leaf index of every sample in every tree.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **X\_leaves** (ndarray of shape (n_samples, n_estimators)) – Leaf of each sample in each tree.

### `sklink.ensemble.RelationalRandomForestRegressor.bootstrap` {#sklink.ensemble.RelationalRandomForestRegressor.bootstrap}

```python
bootstrap = bootstrap
```

### `sklink.ensemble.RelationalRandomForestRegressor.criterion` {#sklink.ensemble.RelationalRandomForestRegressor.criterion}

```python
criterion = criterion
```

### `sklink.ensemble.RelationalRandomForestRegressor.database` {#sklink.ensemble.RelationalRandomForestRegressor.database}

```python
database = database
```

### `sklink.ensemble.RelationalRandomForestRegressor.entity` {#sklink.ensemble.RelationalRandomForestRegressor.entity}

```python
entity = entity
```

### `sklink.ensemble.RelationalRandomForestRegressor.fit` {#sklink.ensemble.RelationalRandomForestRegressor.fit}

```python
fit(X: Any, y: Any, sample_weight: Any = None) -> Self
```

Grow the trees.

With scikit-learn 1.9 or later, callbacks set with `set_callbacks`
follow the fit: see `RelationalRandomForestClassifier`.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table: entity key, optional cutoff and sample features.
* **y** (array-like of shape (n_samples,)) – Target values.
* **sample_weight** (array-like of shape (n_samples,)) – Sample weights. With `bootstrap=True` they set how often each
  row is drawn; integer weights then match repeating rows in
  distribution, not tree by tree. The bins and condition cuts shared
  by all trees are learned once from these weights, not from any
  bootstrap sample, and a row of weight zero is ignored as if it were
  not in `X`.

**Returns:**

* **self** ([RelationalRandomForestRegressor](#sklink.ensemble.RelationalRandomForestRegressor)) – Fitted estimator.

### `sklink.ensemble.RelationalRandomForestRegressor.handle_unknown_entity` {#sklink.ensemble.RelationalRandomForestRegressor.handle_unknown_entity}

```python
handle_unknown_entity = handle_unknown_entity
```

### `sklink.ensemble.RelationalRandomForestRegressor.key` {#sklink.ensemble.RelationalRandomForestRegressor.key}

```python
key = key
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_bins` {#sklink.ensemble.RelationalRandomForestRegressor.max_bins}

```python
max_bins = max_bins
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_categories` {#sklink.ensemble.RelationalRandomForestRegressor.max_categories}

```python
max_categories = max_categories
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_condition_bins` {#sklink.ensemble.RelationalRandomForestRegressor.max_condition_bins}

```python
max_condition_bins = max_condition_bins
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_conditions` {#sklink.ensemble.RelationalRandomForestRegressor.max_conditions}

```python
max_conditions = max_conditions
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_depth` {#sklink.ensemble.RelationalRandomForestRegressor.max_depth}

```python
max_depth = max_depth
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_features` {#sklink.ensemble.RelationalRandomForestRegressor.max_features}

```python
max_features = max_features
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_leaf_nodes` {#sklink.ensemble.RelationalRandomForestRegressor.max_leaf_nodes}

```python
max_leaf_nodes = max_leaf_nodes
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_lookup_depth` {#sklink.ensemble.RelationalRandomForestRegressor.max_lookup_depth}

```python
max_lookup_depth = max_lookup_depth
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_relationship_depth` {#sklink.ensemble.RelationalRandomForestRegressor.max_relationship_depth}

```python
max_relationship_depth = max_relationship_depth
```

### `sklink.ensemble.RelationalRandomForestRegressor.max_samples` {#sklink.ensemble.RelationalRandomForestRegressor.max_samples}

```python
max_samples = max_samples
```

### `sklink.ensemble.RelationalRandomForestRegressor.min_impurity_decrease` {#sklink.ensemble.RelationalRandomForestRegressor.min_impurity_decrease}

```python
min_impurity_decrease = min_impurity_decrease
```

### `sklink.ensemble.RelationalRandomForestRegressor.min_samples_leaf` {#sklink.ensemble.RelationalRandomForestRegressor.min_samples_leaf}

```python
min_samples_leaf = min_samples_leaf
```

### `sklink.ensemble.RelationalRandomForestRegressor.min_samples_split` {#sklink.ensemble.RelationalRandomForestRegressor.min_samples_split}

```python
min_samples_split = min_samples_split
```

### `sklink.ensemble.RelationalRandomForestRegressor.min_weight_fraction_leaf` {#sklink.ensemble.RelationalRandomForestRegressor.min_weight_fraction_leaf}

```python
min_weight_fraction_leaf = min_weight_fraction_leaf
```

### `sklink.ensemble.RelationalRandomForestRegressor.n_estimators` {#sklink.ensemble.RelationalRandomForestRegressor.n_estimators}

```python
n_estimators = n_estimators
```

### `sklink.ensemble.RelationalRandomForestRegressor.n_jobs` {#sklink.ensemble.RelationalRandomForestRegressor.n_jobs}

```python
n_jobs = n_jobs
```

### `sklink.ensemble.RelationalRandomForestRegressor.oob_score` {#sklink.ensemble.RelationalRandomForestRegressor.oob_score}

```python
oob_score = oob_score
```

### `sklink.ensemble.RelationalRandomForestRegressor.predict` {#sklink.ensemble.RelationalRandomForestRegressor.predict}

```python
predict(X: Any) -> np.ndarray
```

Mean prediction of the trees.

**Parameters:**

* **X** (DataFrame or array-like of shape (n_samples, n_columns)) – Population table with the same columns as in `fit`.

**Returns:**

* **y\_pred** (ndarray of shape (n_samples,)) – Predicted values.

### `sklink.ensemble.RelationalRandomForestRegressor.primitives` {#sklink.ensemble.RelationalRandomForestRegressor.primitives}

```python
primitives = primitives
```

### `sklink.ensemble.RelationalRandomForestRegressor.random_state` {#sklink.ensemble.RelationalRandomForestRegressor.random_state}

```python
random_state = random_state
```

### `sklink.ensemble.RelationalRandomForestRegressor.record_candidates` {#sklink.ensemble.RelationalRandomForestRegressor.record_candidates}

```python
record_candidates = record_candidates
```

### `sklink.ensemble.RelationalRandomForestRegressor.schema_` {#sklink.ensemble.RelationalRandomForestRegressor.schema\_}

```python
schema_: Schema | None
```

### `sklink.ensemble.RelationalRandomForestRegressor.time` {#sklink.ensemble.RelationalRandomForestRegressor.time}

```python
time = time
```

### `sklink.ensemble.RelationalRandomForestRegressor.verbose` {#sklink.ensemble.RelationalRandomForestRegressor.verbose}

```python
verbose = verbose
```

:::
