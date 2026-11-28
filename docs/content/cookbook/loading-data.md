---
title: "Cookbook: loading relational data"
description: Recipes to build a scikit-link Database from CSV files, a SQL database, NumPy arrays without pandas, Parquet folders and Polars, and to keep extra columns in X.
---

# Loading relational data

**Every recipe below ends with a `Database` and a population table `X`. Pick
the one that matches where your tables live.** The
[describe your database](../tutorials/describe-your-database) tutorial explains
each parameter in depth.

## From CSV files

Read each file with pandas and parse key and date columns explicitly, so that
types do not depend on the first rows.

```python
import pandas as pd
from sklink import Database

pd.DataFrame({"customer_id": [1, 2, 3], "plan": ["free", "pro", "free"]}).to_csv(
    "customers.csv", index=False
)
pd.DataFrame(
    {
        "ticket_id": [1, 2, 3, 4],
        "customer_id": [1, 1, 3, 3],
        "priority": ["high", "low", "low", "high"],
    }
).to_csv("tickets.csv", index=False)

tables = {
    "customers": pd.read_csv("customers.csv"),
    "tickets": pd.read_csv("tickets.csv"),
}
db = Database(
    tables,
    primary_keys={"customers": "customer_id", "tickets": "ticket_id"},
    relationships=[("tickets.customer_id", "customers.customer_id")],
)
X = tables["customers"][["customer_id"]]
print(db.n_rows("tickets"), X.shape)
```

<!-- output -->
```text
4 (3, 1)
```

## From a SQL database

Load each table with `pandas.read_sql`, or push filters into the query so that
only the rows you need leave the database. This example uses SQLite from the
standard library; any SQLAlchemy connection works the same way.

```python
import sqlite3

connection = sqlite3.connect(":memory:")
tables["customers"].to_sql("customers", connection, index=False)
tables["tickets"].to_sql("tickets", connection, index=False)

db_sql = Database(
    {
        name: pd.read_sql(f"SELECT * FROM {name}", connection)
        for name in ["customers", "tickets"]
    },
    primary_keys={"customers": "customer_id", "tickets": "ticket_id"},
    relationships=[("tickets.customer_id", "customers.customer_id")],
)
print(db_sql.table_names)
```

<!-- output -->
```text
('customers', 'tickets')
```

## Without pandas

pandas is optional. A table can be a dictionary of 1-D NumPy arrays, and `X` a
2-D array. Give the key by position.

```python
import numpy as np
from sklink.feature_extraction import RelationalFeaturizer

db_np = Database(
    {
        "customers": {"customer_id": np.array([1, 2, 3])},
        "tickets": {
            "ticket_id": np.array([1, 2, 3, 4]),
            "customer_id": np.array([1, 1, 3, 3]),
            "minutes": np.array([12.0, 30.0, 5.0, 45.0]),
        },
    },
    primary_keys={"customers": "customer_id", "tickets": "ticket_id"},
    relationships=[("tickets.customer_id", "customers.customer_id")],
)
X_np = np.array([[1], [2], [3]])
featurizer = RelationalFeaturizer(
    db_np, entity="customers", key=0, primitives=["count", "sum"]
)
print(featurizer.fit_transform(X_np))
```

<!-- output -->
```text
[[ 2. 42.]
 [ 0.  0.]
 [ 2. 50.]]
```

## From a folder of Parquet files

Keep the schema as JSON next to the data. `from_parquet_dir` reads one
`<table>.parquet` file per table.

```python
from pathlib import Path

Path("data").mkdir(exist_ok=True)
tables["customers"].to_parquet("data/customers.parquet")
tables["tickets"].to_parquet("data/tickets.parquet")
Path("data/schema.json").write_text(db.schema.to_json())

db_parquet = Database.from_parquet_dir("data", schema="data/schema.json")
print(db_parquet.n_rows("customers"))
```

<!-- output -->
```text
3
```

## From Polars

Polars DataFrames go in as they are. `X` can be a Polars DataFrame too.

```python
import polars as pl

db_polars = Database(
    {name: pl.from_pandas(table) for name, table in tables.items()},
    primary_keys={"customers": "customer_id", "tickets": "ticket_id"},
    relationships=[("tickets.customer_id", "customers.customer_id")],
)
X_polars = pl.DataFrame({"customer_id": [1, 2, 3]})
print(RelationalFeaturizer(db_polars, entity="customers").fit_transform(X_polars).shape)
```

<!-- output -->
```text
(3, 9)
```

## Keep extra columns in `X`

Columns of `X` other than the key are passed through as features, for example
a score computed elsewhere. They are not looked up in the database.

```python
X_extra = pd.DataFrame({"customer_id": [1, 2, 3], "nps_score": [9, 4, 7]})
featurizer = RelationalFeaturizer(db, entity="customers", key="customer_id")
featurizer.fit(X_extra)
print(featurizer.get_feature_names_out()[:3])
```

<!-- output -->
```text
['nps_score' 'plan' 'count(tickets)']
```
