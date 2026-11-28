---
title: "Describe your database: tables, keys and relationships"
description: "Build a scikit-link Database from pandas, Polars, PyArrow or Parquet: primary keys, relationships, column types, exclusions, orphans and validation."
---

# Describe your database

**A `Database` needs three things: the tables, the primary key of each table
and the foreign keys that link them. Everything else, such as column types and
excluded columns, is optional.** This tutorial builds one step by step and
covers every parameter.

## Tables, primary keys and relationships

Start with two pandas DataFrames: customers and their orders.

```python
import pandas as pd
from sklink import Database

customers = pd.DataFrame(
    {
        "customer_id": [1, 2, 3, 4],
        "country": ["CO", "PE", "CO", "MX"],
        "zip_code": [11001, 15001, 11001, 1000],
    }
)
orders = pd.DataFrame(
    {
        "order_id": [10, 11, 12, 13, 14, 15],
        "customer_id": [1, 1, 2, 3, 3, 3],
        "type": ["express", "standard", "express", "pickup", "express", "express"],
        "amount": [120.0, 35.5, 80.0, 15.0, 210.0, 99.9],
        "internal_note": ["ok", "ok", "late", "ok", "ok", "late"],
    }
)

db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
)
print(db.table_names, db.n_rows("orders"))
```

<!-- output -->
```text
('customers', 'orders') 6
```

- **`tables`** maps a name to a table. pandas, Polars and PyArrow tables work,
  as do a mapping of column names to 1-D arrays and the path of a Parquet file.
- **`primary_keys`** gives the key column of every table, a list of columns for
  a composite key, or `None` for a table without a key.
- **`relationships`** lists the foreign keys, **child first**:
  `("orders.customer_id", "customers.customer_id")` reads "each order points at
  one customer".

The database checks keys when it is built. Duplicate primary keys and foreign
keys without a parent row are errors by default.

## Check what was inferred

`describe()` returns a plain dictionary with the row count, key, time column
and semantic type of every column.

```python
info = db.describe()
for table, details in info["tables"].items():
    print(table, details["columns"])
```

<!-- output -->
```text
customers {'customer_id': 'id', 'country': 'categorical', 'zip_code': 'numeric'}
orders {'order_id': 'id', 'customer_id': 'id', 'type': 'categorical', 'amount': 'numeric', 'internal_note': 'categorical'}
```

`zip_code` is numeric because it holds integers, but averaging zip codes makes
no sense.

## Fix types and exclude columns

`column_types` overrides the inferred type of a column, and `exclude` removes
columns from every feature and split. Exclude free text, internal notes and
anything that is only known after the outcome you predict.

```python
db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
    column_types={"customers": {"zip_code": "categorical"}},
    exclude={"orders": ["internal_note"]},
)
print(db.describe()["tables"]["customers"]["columns"])
```

<!-- output -->
```text
{'customer_id': 'id', 'country': 'categorical', 'zip_code': 'categorical'}
```

The semantic types are `numeric`, `categorical`, `boolean`, `datetime`, `text`
and `id`. Keys are always `id` and are never aggregated as numbers.

## Orphan rows

A foreign key whose parent row does not exist is an **orphan**. Real exports
often have a few: a customer was deleted, an order was not. By default the
database refuses them, so you notice.

```python
from sklink.exceptions import IntegrityError

orders_with_orphan = pd.concat(
    [
        orders,
        pd.DataFrame(
            {
                "order_id": [16],
                "customer_id": [99],
                "type": ["pickup"],
                "amount": [5.0],
                "internal_note": ["ok"],
            }
        ),
    ]
)
try:
    Database(
        tables={"customers": customers, "orders": orders_with_orphan},
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
    )
except IntegrityError as error:
    print(error)
```

<!-- output -->
```text
Relationship 'orders.customer_id->customers' has 1 rows in 'orders' whose key has no matching row in 'customers'. Pass orphans='ignore' to keep them.
```

`orphans="warn"` keeps them with a warning, and `orphans="ignore"` keeps them
silently. Orphan rows never reach a sample, because no customer points at them.

## Validation cost

`validate="full"` (the default) scans the data for duplicate keys and orphans.
For large tables you trust, `validate="schema"` and `validate="none"` skip the
scans of the data and still check the declarations, such as that every key
column exists.

## Other table formats

Polars and PyArrow tables work the same way, and so does the path of a Parquet
file. You can mix formats in one database.

```python
import polars as pl

orders.to_parquet("orders.parquet")
db_mixed = Database(
    tables={"customers": pl.from_pandas(customers), "orders": "orders.parquet"},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
)
print(db_mixed.n_rows("orders"))
```

<!-- output -->
```text
6
```

## Save and reload the schema

The `schema` is the data-free part of the database: tables, columns, types,
keys and relationships. It round-trips through JSON, so you can keep it in your
repository and rebuild the database from a folder of Parquet files, one file
per table.

```python
import os
from pathlib import Path

os.makedirs("shop", exist_ok=True)
customers.to_parquet("shop/customers.parquet")
orders.to_parquet("shop/orders.parquet")
Path("schema.json").write_text(db.schema.to_json())

reloaded = Database.from_parquet_dir("shop", schema="schema.json")
print(reloaded.table_names)
```

<!-- output -->
```text
('customers', 'orders')
```

## Composite keys and several links to the same table

A composite key is a list of columns, and a relationship over it lists the
columns in the same order on both sides.

```python
stores = pd.DataFrame({"store": [1, 2]})
days = pd.DataFrame({"store": [1, 1, 2], "day": [1, 2, 1], "visits": [30, 42, 18]})
sales = pd.DataFrame(
    {
        "sale_id": [1, 2, 3, 4],
        "store": [1, 1, 2, 2],
        "day": [1, 2, 1, 1],
        "total": [9.5, 3.0, 7.25, 1.0],
    }
)
db_stores = Database(
    tables={"stores": stores, "days": days, "sales": sales},
    primary_keys={"stores": "store", "days": ["store", "day"], "sales": "sale_id"},
    relationships=[
        ("days.store", "stores.store"),
        (("sales.store", "sales.day"), ("days.store", "days.day")),
    ],
)
print([relationship.name for relationship in db_stores.schema.relationships])
```

<!-- output -->
```text
['days.store->stores', 'sales.store+day->days']
```

When two foreign keys of a table point at the same parent, such as the sender
and the receiver of a message, name them with `Relationship`. Canonical names
then show the relationship in angle brackets, such as `count(<sent>)`.

```python
from sklink import Relationship

users = pd.DataFrame({"user_id": [1, 2]})
messages = pd.DataFrame(
    {
        "message_id": [1, 2, 3],
        "sender": [1, 2, 1],
        "receiver": [2, 1, 2],
        "length": [30, 12, 54],
    }
)
db_messages = Database(
    tables={"users": users, "messages": messages},
    primary_keys={"users": "user_id", "messages": "message_id"},
    relationships=[
        Relationship("messages.sender", "users.user_id", name="sent"),
        Relationship("messages.receiver", "users.user_id", name="received"),
    ],
)
print([relationship.name for relationship in db_messages.schema.relationships])
```

<!-- output -->
```text
['sent', 'received']
```

## Replace the data, keep the declarations

A database is immutable. `with_tables` returns a new one with some tables
replaced, for example with this month's orders, and the same keys, types and
relationships.

```python
recent = db.with_tables(orders=orders[orders["amount"] > 50])
print(recent.n_rows("orders"))
```

<!-- output -->
```text
4
```

## Parameters at a glance

| Parameter | Default | What it does |
| --- | --- | --- |
| `tables` | required | Name to table: pandas, Polars, PyArrow, a dict of arrays or a Parquet path |
| `primary_keys` | required | Key column, list of columns, or `None` per table |
| `relationships` | `()` | Foreign keys, child first, as tuples or `Relationship` objects |
| `time_columns` | `None` | Datetime column per table for [temporal mode](./time-and-cutoffs) |
| `column_types` | `None` | Override inferred semantic types per table and column |
| `exclude` | `None` | Columns that never feed a feature or a split |
| `orphans` | `"error"` | `"error"`, `"warn"` or `"ignore"` foreign keys without a parent |
| `validate` | `"full"` | `"full"`, `"schema"` or `"none"` |

Next: [build relational features](./relational-features) from this database.
