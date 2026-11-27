"""Synthetic shop databases from :mod:`sklink.datasets`; they run anywhere.

They exercise the whole harness without downloads and are what the tests use.
Their scores say nothing about real data and are not published.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from benchmarks._aggregate import (
    SAMPLE,
    aggregate,
    attach_samples,
    categorical_columns,
    one_hot,
)
from benchmarks._aggregate import vocabularies as learn_vocabularies
from benchmarks.datasets._base import LoadOptions, TaskData, TaskSpec

if TYPE_CHECKING:
    import pandas as pd

    from sklink import Database

__all__ = ["TASKS"]

_REFERENCE = (
    "Hand-written aggregations in the style of public Kaggle kernels: counts, "
    "moments and one-hot means per child table, plus per-category means "
    "(benchmarks/datasets/synthetic.py)."
)


def _export(database: Database) -> dict[str, pd.DataFrame]:
    """Read the generated tables back as pandas frames.

    ``sklink.Database`` has no public accessor for its tables yet, so this uses
    the internal export also used by ``Database.with_tables``. It is the only
    private sklink call of the harness; replace it once a public one exists.
    """
    import pandas as pd

    return {
        name: pd.DataFrame(database._export_table(name))
        for name in database.table_names
    }


class SyntheticManualFeatures:
    """Hand-written aggregations of the shop tables.

    Parameters
    ----------
    data : TaskData
        The synthetic task.
    """

    def __init__(self, data: TaskData) -> None:
        self.data = data

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Learn category vocabularies from the training customers' rows."""
        orders = self._orders(X)
        categorical = categorical_columns(orders)
        self.order_vocab_ = learn_vocabularies(orders, categorical)
        items = self._items(orders)
        self.category_vocab_ = learn_vocabularies(items, ["category"])
        self.noise_vocab_ = {
            name: learn_vocabularies(self._noise(name, X), ["value_cat"])
            for name in self._noise_tables()
        }
        return self

    # -------------------------------------------------------------- helpers
    def _population(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.reset_index(drop=True).copy()
        frame[SAMPLE] = np.arange(len(frame))
        return frame

    def _orders(self, X: pd.DataFrame) -> pd.DataFrame:
        data = self.data
        return attach_samples(
            self._population(X),
            data.key,
            data.time,
            data.tables["orders"],
            "customer_id",
            data.time_columns.get("orders"),
        )

    def _items(self, orders: pd.DataFrame) -> pd.DataFrame:
        tables = self.data.tables
        items = orders[[SAMPLE, "order_id"]].merge(tables["order_items"], "inner")
        return items.merge(tables["products"], on="product_id", how="left")

    def _noise_tables(self) -> list[str]:
        return [name for name in self.data.tables if name.startswith("noise_")]

    def _noise(self, name: str, X: pd.DataFrame) -> pd.DataFrame:
        data = self.data
        return attach_samples(
            self._population(X), data.key, None, data.tables[name], "customer_id"
        )

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aggregate the rows each sample may see."""
        import pandas as pd

        data = self.data
        population = self._population(X)
        customers = data.tables[data.entity]
        entity = population[[SAMPLE, data.key]].merge(
            customers, on=data.key, how="left"
        )
        parts = [entity.set_index(SAMPLE).drop(columns=[data.key])]

        orders = self._orders(X)
        numeric = [
            c
            for c in orders.columns
            if c not in (SAMPLE, data.key, "order_id", "customer_id")
            and orders[c].dtype.kind in "fiu"
        ]
        encoded = one_hot(orders, self.order_vocab_)
        indicators = [c for c in encoded.columns if c not in orders.columns]
        spec: dict[str, list[str]] = {
            c: ["min", "max", "mean", "sum", "std"] for c in numeric
        }
        spec.update({c: ["mean", "sum"] for c in indicators})
        spec["order_id"] = ["size"]
        parts.append(aggregate(encoded, SAMPLE, spec, "orders_"))
        for category in self.order_vocab_.get("type", []):
            subset = orders[orders["type"] == category]
            parts.append(
                aggregate(
                    subset,
                    SAMPLE,
                    {"amount": ["mean", "sum", "max"]},
                    f"orders_{category}_",
                )
            )

        items = one_hot(self._items(orders), self.category_vocab_)
        indicators = [c for c in items.columns if c.startswith("category_")]
        spec = {"quantity": ["sum", "mean"], "price": ["mean", "max"]}
        spec.update({c: ["mean"] for c in indicators})
        parts.append(aggregate(items, SAMPLE, spec, "items_"))

        for name in self._noise_tables():
            rows = one_hot(self._noise(name, X), self.noise_vocab_[name])
            indicators = [c for c in rows.columns if c.startswith("value_cat_")]
            spec = {"value_num": ["mean", "min", "max"], f"{name}_id": ["size"]}
            spec.update({c: ["mean"] for c in indicators})
            parts.append(aggregate(rows, SAMPLE, spec, f"{name}_"))

        features = pd.concat(parts, axis=1).reindex(np.arange(len(population)))
        count_columns = [c for c in features.columns if c.endswith(("_SIZE", "_SUM"))]
        features[count_columns] = features[count_columns].fillna(0.0)
        features.index = X.index
        return features


def _load(task: str, options: LoadOptions) -> TaskData:
    from sklink.datasets import (
        make_relational_classification,
        make_relational_regression,
    )

    extra: dict[str, Any] = dict(options.extra)
    n_entities = int(extra.pop("n_entities", 1000))
    seed = int(extra.pop("random_state", 0))
    if extra:
        raise ValueError(f"Unknown options for the synthetic dataset: {sorted(extra)}.")
    common: dict[str, Any] = {
        "n_noise_tables": 1,
        "output": "pandas",
        "random_state": seed,
    }
    if task == "classification":
        database, X, y = make_relational_classification(
            n_entities, signal="mixed", flip_y=0.05, **common
        )
    elif task == "regression":
        database, X, y = make_relational_regression(
            n_entities, signal="child_numeric", noise=0.1, **common
        )
    else:
        database, X, y = make_relational_classification(
            n_entities, with_time=True, n_cutoffs=6, flip_y=0.05, **common
        )
    tables = _export(database)
    description = database.describe()
    relationships = [
        (
            r["child_table"],
            r["child_columns"][0],
            r["parent_table"],
            r["parent_columns"][0],
        )
        for r in description["relationships"]
    ]
    time = "cutoff" if task == "temporal" else None
    return TaskData(
        tables=tables,
        primary_keys={
            name: info["primary_key"][0] for name, info in description["tables"].items()
        },
        relationships=relationships,
        time_columns={
            name: info["time_column"]
            for name, info in description["tables"].items()
            if info["time_column"] is not None
        },
        X=X,
        y=np.asarray(y),
        entity="customers",
        key="customer_id",
        time=time,
        manual=SyntheticManualFeatures,
        manual_reference=_REFERENCE,
        notes=[
            f"Synthetic data from sklink.datasets ({n_entities} customers, "
            f"random_state={seed}); for testing the harness, not for publication."
        ],
        database=database,
    )


def _spec(task: str, metric: str, task_type: Any, split: Any, text: str) -> TaskSpec:
    return TaskSpec(
        dataset="synthetic",
        task=task,
        display_name="Synthetic shop",
        source="sklink.datasets",
        url="https://scikit-link.rodrigo-arenas.com/",
        license="MIT (generated data)",
        metric=metric,
        task_type=task_type,
        split=split,
        load=lambda options: _load(task, options),
        description=text,
    )


TASKS = [
    _spec(
        "classification",
        "roc_auc",
        "binary",
        "kfold",
        "make_relational_classification, signal='mixed' (static)",
    ),
    _spec(
        "regression",
        "rmse",
        "regression",
        "kfold",
        "make_relational_regression, signal='child_numeric' (static)",
    ),
    _spec(
        "temporal",
        "roc_auc",
        "binary",
        "temporal",
        "make_relational_classification with 6 cutoffs per customer",
    ),
]
