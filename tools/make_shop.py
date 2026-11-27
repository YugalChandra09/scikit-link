"""Regenerate the Parquet files of ``sklink.datasets.load_shop``.

The script is the source of the bundled data; the Parquet files are versioned.
Run it from the repository root after changing it:

    uv run python tools/make_shop.py

The data is invented and holds no personal information.
"""

from pathlib import Path

import duckdb
import numpy as np

SEED = 20240101
OUT = Path(__file__).resolve().parents[1] / "src" / "sklink" / "datasets" / "data"

N_CUSTOMERS = 24
CATEGORIES = ("books", "games", "garden", "kitchen")
SEGMENTS = ("retail", "business")
REGIONS = ("north", "south", "east", "west")
ORDER_TYPES = ("express", "standard", "pickup")
# A customer with at least this many orders is loyal.
LOYAL_MIN_ORDERS = 3


def main() -> None:
    rng = np.random.default_rng(SEED)

    n_products = 12
    products = {
        "product_id": np.arange(1, n_products + 1, dtype=np.int64),
        "category": np.array(
            [CATEGORIES[i % len(CATEGORIES)] for i in range(n_products)], dtype=object
        ),
        "price": np.round(rng.uniform(3.0, 60.0, size=n_products), 2),
    }

    customer_id = np.arange(1, N_CUSTOMERS + 1, dtype=np.int64)
    customers = {
        "customer_id": customer_id,
        "segment": np.array(SEGMENTS, dtype=object)[
            rng.integers(0, len(SEGMENTS), N_CUSTOMERS)
        ],
        "region": np.array(REGIONS, dtype=object)[
            rng.integers(0, len(REGIONS), N_CUSTOMERS)
        ],
    }

    n_orders_per_customer = rng.integers(0, 6, size=N_CUSTOMERS)
    order_customer = np.repeat(customer_id, n_orders_per_customer)
    n_orders = order_customer.shape[0]
    order_id = np.arange(1, n_orders + 1, dtype=np.int64)

    n_items_per_order = rng.integers(1, 4, size=n_orders)
    item_order = np.repeat(order_id, n_items_per_order)
    n_items = item_order.shape[0]
    item_product = rng.integers(1, n_products + 1, size=n_items).astype(np.int64)
    quantity = rng.integers(1, 4, size=n_items).astype(np.int64)
    line_total = products["price"][item_product - 1] * quantity
    amount = np.round(np.bincount(item_order - 1, weights=line_total), 2)

    orders = {
        "order_id": order_id,
        "customer_id": order_customer,
        "type": np.array(ORDER_TYPES, dtype=object)[
            rng.integers(0, len(ORDER_TYPES), n_orders)
        ],
        "amount": amount,
    }
    order_items = {
        "item_id": np.arange(1, n_items + 1, dtype=np.int64),
        "order_id": item_order,
        "product_id": item_product,
        "quantity": quantity,
    }
    target = {
        "customer_id": customer_id,
        "loyal": (n_orders_per_customer >= LOYAL_MIN_ORDERS).astype(np.int64),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    tables = {
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "products": products,
        "target": target,
    }
    for name, table in tables.items():
        key = next(iter(table))
        con.register("source", table)
        path = (OUT / f"{name}.parquet").as_posix()
        con.sql(
            f"COPY (SELECT * FROM source ORDER BY {key}) TO '{path}' (FORMAT parquet)"
        )
        con.unregister("source")
        print(f"{name}: {table[key].shape[0]} rows")


if __name__ == "__main__":
    main()
