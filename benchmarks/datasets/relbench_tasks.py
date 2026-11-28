"""RelBench entity tasks with their official temporal splits.

Wraps the optional ``relbench`` package, imported only when a RelBench task is
loaded. Both of its APIs are supported: ``relbench.load_dataset`` (RelBench 3,
data from the Hugging Face Hub, cached by ``huggingface_hub``) and
``relbench.datasets.get_dataset`` (RelBench 1, cached in its own folder).
Without ``--download`` only cached data is used (RelBench 3 runs offline).
Models are trained on the official ``train`` table, tuned and early stopped on
``val`` and scored on ``test``. The metrics are ROC AUC for binary tasks and
MAE for regression, as in the RelBench paper (RelBench 3 also reports MAE
divided by the standard deviation of the training target, which ranks methods
the same way). Only entity classification and regression tasks are
registered, not recommendation (link prediction) tasks.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from benchmarks.datasets._base import (
    DatasetUnavailableError,
    LoadOptions,
    TaskData,
    TaskSpec,
)

__all__ = ["TASKS"]

REFERENCE = (
    "Robinson, J. et al. (2024). RelBench: A Benchmark for Deep Learning on "
    "Relational Databases. NeurIPS Datasets and Benchmarks. https://relbench.stanford.edu"
)
_TASKS = {
    "rel-f1": {
        "driver-dnf": "binary",
        "driver-top3": "binary",
        "driver-position": "regression",
    },
    "rel-avito": {
        "user-visits": "binary",
        "user-clicks": "binary",
        "ad-ctr": "regression",
    },
    "rel-stack": {
        "user-engagement": "binary",
        "user-badge": "binary",
        "post-votes": "regression",
    },
    "rel-amazon": {
        "user-churn": "binary",
        "item-churn": "binary",
        "user-ltv": "regression",
        "item-ltv": "regression",
    },
    "rel-hm": {"user-churn": "binary", "item-sales": "regression"},
    "rel-event": {
        "user-repeat": "binary",
        "user-ignore": "binary",
        "user-attendance": "regression",
    },
    "rel-trial": {
        "study-outcome": "binary",
        "study-adverse": "regression",
        "site-success": "regression",
    },
}
_DISPLAY = {
    "rel-f1": "RelBench rel-f1 (Formula 1)",
    "rel-avito": "RelBench rel-avito (Avito ads)",
    "rel-stack": "RelBench rel-stack (Stack Exchange)",
    "rel-amazon": "RelBench rel-amazon (Amazon reviews)",
    "rel-hm": "RelBench rel-hm (H&M purchases)",
    "rel-event": "RelBench rel-event (event recommendation)",
    "rel-trial": "RelBench rel-trial (clinical trials)",
}


def _open(dataset: str, task_name: str, download: bool) -> tuple[Any, Any]:
    """Return the RelBench database (up to the test timestamp) and task."""
    import importlib.util

    if importlib.util.find_spec("relbench") is None:
        raise DatasetUnavailableError(
            "RelBench tasks need the relbench package; see benchmarks/README.md."
        )
    import relbench

    if hasattr(relbench, "load_dataset"):  # RelBench >= 3
        if not download:
            # Read before huggingface_hub is first imported, which relbench defers.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            loaded = relbench.load_dataset(dataset)
            return loaded.get_db(), loaded.load_task(task_name)
        except FileNotFoundError as error:
            raise DatasetUnavailableError(
                f"{dataset} is not in the Hugging Face cache; rerun with --download."
            ) from error
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    db = get_dataset(dataset, download=download).get_db()
    return db, get_task(dataset, task_name, download=download)


def _load(dataset: str, task_name: str, options: LoadOptions) -> TaskData:
    import pandas as pd

    db, task = _open(dataset, task_name, options.download)
    splits = [
        task.get_table("train").df,
        task.get_table("val").df,
        task.get_table("test", mask_input_cols=False).df,
    ]
    columns = [task.entity_col, task.time_col]
    frames = [s[[*columns, task.target_col]] for s in splits]
    population = pd.concat(frames, ignore_index=True)
    ends = np.cumsum([len(f) for f in frames])
    official = (
        np.arange(0, ends[0]),
        np.arange(ends[0], ends[1]),
        np.arange(ends[1], ends[2]),
    )

    tables: dict[str, Any] = {}
    primary_keys: dict[str, str | None] = {}
    relationships: list[tuple[str, str, str, str]] = []
    time_columns: dict[str, str] = {}
    for name, table in db.table_dict.items():
        tables[name] = table.df
        primary_keys[name] = table.pkey_col
        if table.time_col is not None:
            time_columns[name] = table.time_col
    for name, table in db.table_dict.items():
        for column, parent in table.fkey_col_to_pkey_table.items():
            parent_key = db.table_dict[parent].pkey_col
            relationships.append((name, column, parent, parent_key))
    return TaskData(
        tables=tables,
        primary_keys=primary_keys,
        relationships=relationships,
        time_columns=time_columns,
        X=population[columns].copy(),
        y=population[task.target_col].to_numpy(dtype=float),
        entity=task.entity_table,
        key=task.entity_col,
        time=task.time_col,
        official=official,
        prediction_columns=(task.entity_col, task.time_col, task.target_col),
        notes=[
            "RelBench: official train/val/test tables; models are fitted on "
            "train, tuned and early stopped on val, scored on test.",
            "RelBench: rows are visible when their timestamp is strictly before "
            "the sample's cutoff (sklink's rule), for every method.",
        ],
    )


def _spec(dataset: str, task: str, task_type: str) -> TaskSpec:
    return TaskSpec(
        dataset=dataset,
        task=task,
        display_name=_DISPLAY[dataset],
        source=REFERENCE,
        url=f"https://relbench.stanford.edu/datasets/{dataset}/",
        license="See the RelBench dataset page (license of the original source)",
        metric="roc_auc" if task_type == "binary" else "mae",
        task_type="binary" if task_type == "binary" else "regression",
        split="official",
        load=lambda options: _load(dataset, task, options),
        description=f"{dataset}/{task} ({task_type}), official temporal split",
    )


TASKS = [
    _spec(dataset, task, task_type)
    for dataset, tasks in _TASKS.items()
    for task, task_type in tasks.items()
]
