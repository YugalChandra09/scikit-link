---
url: /stable/api/sklink.utils.validation.md
description: >-
  API reference of sklink.utils.validation. Validation of the population table
  ``X`` and of the ``database`` parameter.
---

::: v-pre

# `sklink.utils.validation` {#sklink.utils.validation}

Validation of the population table `X` and of the `database` parameter.

`check_relational_X` is the single place where `X` is interpreted: it
resolves the key and cutoff columns (names or positions), separates the sample
feature columns and records `n_features_in_` and `feature_names_in_`.

**Classes:**

* [**ValidatedX**](#sklink.utils.validation.ValidatedX): `X` split into entity keys, cutoffs and sample feature columns.

**Functions:**

* [**check_database**](#sklink.utils.validation.check_database): Check that `database` is a usable [`Database`](./sklink#sklink.Database).
* [**check_relational\_X**](#sklink.utils.validation.check_relational_X): Validate the population table `X` of a relational estimator.
* [**check_temporal_setup**](#sklink.utils.validation.check_temporal_setup): Warn when a validation set-up does not match the time mode of a model.

## `sklink.utils.validation.ValidatedX` {#sklink.utils.validation.ValidatedX}

```python
ValidatedX(n_samples: int, keys: list[np.ndarray] | None, key_missing: np.ndarray | None, cutoff: np.ndarray | None, feature_names: list[str], feature_positions: list[int], features: list[RawColumn]) -> None
```

`X` split into entity keys, cutoffs and sample feature columns.

**Attributes:**

* [**n\_samples**](#sklink.utils.validation.ValidatedX.n_samples) ([int](https://docs.python.org/3/library/functions.html#int)): Number of rows.
* [**keys**](#sklink.utils.validation.ValidatedX.keys) (list of ndarray or None): Key columns in the order of the entity's primary key (relational mode).
* [**key_missing**](#sklink.utils.validation.ValidatedX.key_missing) (ndarray of bool or None): Rows whose key has a missing component.
* [**cutoff**](#sklink.utils.validation.ValidatedX.cutoff) (ndarray of int64 or None): Cutoff of every row in nanoseconds since the epoch (temporal mode).
* [**feature_names**](#sklink.utils.validation.ValidatedX.feature_names) (list of str): Names of the sample feature columns.
* [**feature_positions**](#sklink.utils.validation.ValidatedX.feature_positions) (list of int): Positions of the sample feature columns in `X`.
* [**features**](#sklink.utils.validation.ValidatedX.features) (list of RawColumn): Sample feature columns.

**Functions:**

* [**take**](#sklink.utils.validation.ValidatedX.take): Return the rows `rows` of `X`, validated like the whole.

### `sklink.utils.validation.ValidatedX.cutoff` {#sklink.utils.validation.ValidatedX.cutoff}

```python
cutoff: np.ndarray | None
```

### `sklink.utils.validation.ValidatedX.feature_names` {#sklink.utils.validation.ValidatedX.feature_names}

```python
feature_names: list[str]
```

### `sklink.utils.validation.ValidatedX.feature_positions` {#sklink.utils.validation.ValidatedX.feature_positions}

```python
feature_positions: list[int]
```

### `sklink.utils.validation.ValidatedX.features` {#sklink.utils.validation.ValidatedX.features}

```python
features: list[RawColumn]
```

### `sklink.utils.validation.ValidatedX.key_missing` {#sklink.utils.validation.ValidatedX.key_missing}

```python
key_missing: np.ndarray | None
```

### `sklink.utils.validation.ValidatedX.keys` {#sklink.utils.validation.ValidatedX.keys}

```python
keys: list[np.ndarray] | None
```

### `sklink.utils.validation.ValidatedX.n_samples` {#sklink.utils.validation.ValidatedX.n_samples}

```python
n_samples: int
```

### `sklink.utils.validation.ValidatedX.take` {#sklink.utils.validation.ValidatedX.take}

```python
take(rows: slice) -> ValidatedX
```

Return the rows `rows` of `X`, validated like the whole.

## `sklink.utils.validation.check_database` {#sklink.utils.validation.check_database}

```python
check_database(database: Any, *, entity: str | None = None) -> Database
```

Check that `database` is a usable [`Database`](./sklink#sklink.Database).

**Parameters:**

* **database** ([object](https://docs.python.org/3/library/functions.html#object)): Value of an estimator's `database` parameter.
* **entity** ([str](https://docs.python.org/3/library/stdtypes.html#str)): Table that must exist in the database.

**Returns:**

* **database** ([Database](./sklink.database#sklink.database.Database)):

**Raises:**

* [DetachedDatabaseError](./sklink.exceptions#sklink.exceptions.DetachedDatabaseError): If the estimator was detached with [`sklink.detach`](./sklink#sklink.detach).
* [TypeError](https://docs.python.org/3/library/exceptions.html#TypeError): If `database` is not a `Database`.
* [SchemaError](./sklink.exceptions#sklink.exceptions.SchemaError): If `entity` is not a table of the database.

## `sklink.utils.validation.check_relational_X` {#sklink.utils.validation.check_relational_X}

```python
check_relational_X(estimator: Any, X: Any, *, reset: bool, database: Database | None = None, entity: str | None = None, key: Any = None, time: Any = None) -> ValidatedX
```

Validate the population table `X` of a relational estimator.

**Parameters:**

* **estimator** (estimator): The estimator; `n_features_in_` and `feature_names_in_` are recorded
  on it when `reset` is true and checked otherwise.
* **X** (DataFrame or array-like of shape (n_samples, n_columns)): Population table.
* **reset** ([bool](https://docs.python.org/3/library/functions.html#bool)): True in `fit`, false in `transform` and `predict`.
* **database** ([Database](./sklink.database#sklink.database.Database) or None): `None` means flat mode: every column is a feature.
* **entity** ([str](https://docs.python.org/3/library/stdtypes.html#str) or None): The estimator's `entity` parameter.
* **key** (([str](https://docs.python.org/3/library/stdtypes.html#str), [int](https://docs.python.org/3/library/functions.html#int), sequence or None)): The estimator's `key` parameter.
* **time** (([str](https://docs.python.org/3/library/stdtypes.html#str), [int](https://docs.python.org/3/library/functions.html#int) or None)): The estimator's `time` parameter.

**Returns:**

* **validated** ([ValidatedX](#sklink.utils.validation.ValidatedX)):

## `sklink.utils.validation.check_temporal_setup` {#sklink.utils.validation.check_temporal_setup}

```python
check_temporal_setup(estimator: Any, cv: Any = None) -> None
```

Warn when a validation set-up does not match the time mode of a model.

[`TemporalCutoffSplit`](./sklink.model_selection#sklink.model_selection.TemporalCutoffSplit) never checks the
estimator it validates. Call this function before a cross-validation or a
search to catch the combinations that make its scores meaningless:

* a temporal split of a relational model in static mode (`time=None`),
  which reads the rows after each cutoff and so scores optimistically;
* a temporal model and a split that read different cutoff columns.

**Parameters:**

* **estimator** (estimator): A relational estimator, or a pipeline or meta-estimator that holds
  some. Every nested estimator with a `database` is inspected.
* **cv** (cross-validation generator): The splitter that will validate `estimator`. `None` checks nothing.

**Warns:**

* [SklinkWarning](./sklink.exceptions#sklink.exceptions.SklinkWarning): For each combination listed above.

**Examples:**

```pycon
>>> import warnings
>>> from sklink.datasets import load_shop
>>> from sklink.feature_extraction import RelationalFeaturizer
>>> from sklink.model_selection import TemporalCutoffSplit
>>> from sklink.utils.validation import check_temporal_setup
>>> static = RelationalFeaturizer(load_shop().database, entity="customers")
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     check_temporal_setup(static, TemporalCutoffSplit(time="cutoff"))
>>> print(caught[0].message)
TemporalCutoffSplit validates a static model: the estimator has time=None,
so it reads the rows after each cutoff and the scores are optimistic. Set
time='cutoff' on it.
```

:::
