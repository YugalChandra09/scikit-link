---
title: Save, load and deploy relational models
description: Persist scikit-link models without their training data using detach and rebind, predict for new entities and fresh data, and tune memory and caching for production.
---

# Save, load and deploy relational models

**A fitted scikit-link model holds a reference to its database. Before
pickling, call `sklink.detach(model)` so that the file stores only the schema
and the fitted state. After loading, `sklink.rebind(model, database)` attaches
the data available at prediction time.** The same pattern lets you score fresh
data without refitting.

## Detach before saving

```python
import pickle

import sklink
from sklink.datasets import make_relational_classification
from sklink.tree import RelationalDecisionTreeClassifier

db, X, y = make_relational_classification(
    n_entities=500, signal="conditional", random_state=0
)
model = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2, max_conditions=2
).fit(X, y)

with_data = pickle.dumps(model)
without_data = pickle.dumps(sklink.detach(model))
print(f"{len(with_data):,} bytes with the tables, {len(without_data):,} without")
```

<!-- output -->
```text
1,474,935 bytes with the tables, 4,654 without
```

`detach` returns a copy; the original model keeps its database. It works on any
estimator, pipeline or search that references a `Database`.

## Load and rebind

A detached model knows the schema it was trained on, but not the data. Using it
before rebinding raises a clear error.

```python
from sklink.exceptions import DetachedDatabaseError

loaded = pickle.loads(without_data)
try:
    loaded.predict(X)
except DetachedDatabaseError as error:
    print(error)

ready = sklink.rebind(loaded, db)
print((ready.predict(X) == model.predict(X)).all())
```

<!-- output -->
```text
This model was detached from its database. Call sklink.rebind(model, database) before using it.
True
```

`rebind` checks that the new database has every table, column and relationship
the model uses. Extra tables and columns are allowed.

## Score fresh data

In production the tables change: new orders arrive every day. Build a database
with today's data, with the same declarations, and rebind the model to it.
`Database.with_tables` replaces tables and keeps keys, types and
relationships.

<!-- skip -->
```python
# todays_orders and todays_items are DataFrames with the current data.
today = db.with_tables(orders=todays_orders, order_items=todays_items)
predictions = sklink.rebind(loaded, today).predict(X_today)
```

## New entities

A customer created after training is not in the entity table of the old
database. Either rebuild the database with the new customers, or build the
model with `handle_unknown_entity="empty"` so that unknown keys are treated as
customers without related rows.

```python
import pandas as pd

lenient = RelationalDecisionTreeClassifier(
    db,
    entity="customers",
    key="customer_id",
    max_depth=2,
    max_conditions=2,
    handle_unknown_entity="empty",
).fit(X, y)
print(lenient.predict(pd.DataFrame({"customer_id": [10_000_001]})))
```

<!-- output -->
```text
[0]
```

## Memory and speed

`sklink.set_config` and `sklink.config_context` control resources for the
current thread. Environment variables with the `SKLINK_` prefix, such as
`SKLINK_CACHE_BYTES`, set the initial values.

| Option | What it does |
| --- | --- |
| `cache_bytes` | Size of the cache of evaluated expressions. `0` disables it |
| `chunk_rows` | Population rows evaluated at once by `transform` and `predict` |
| `engine_threads` | Threads used by the engine |
| `backend` | Evaluation backend; `"numpy"` is the in-memory reference |
| `warn_pickle_bytes` | Size above which pickling an in-memory database warns |

```python
with sklink.config_context(chunk_rows=10_000, cache_bytes=0):
    model.predict(X)
print(sklink.get_config()["cache_bytes"] > 0)
```

<!-- output -->
```text
True
```

## A JSON copy for other languages

`sklink.inspection.export_json(model, "model.json")` writes a description of
the tree or forest that another system can evaluate. See
[inspect and explain](./inspect-and-explain#export-to-json).

Next: [custom primitives and expressions](./custom-primitives) for advanced
use.
