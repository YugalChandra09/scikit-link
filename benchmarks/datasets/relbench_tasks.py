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
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.datasets._base import (
    DatasetUnavailableError,
    LoadOptions,
    ParquetTables,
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


# Free-text columns (hundreds of bytes per row) are left out for every method:
# they hold most of the bytes of these databases (10.8 of the 11 GB of
# rel-amazon's reviews), no method here reads text, and as categories with
# one value per row they only invite memorizing identifiers. RelBench's own
# LightGBM baseline does not read raw text either.
FREE_TEXT: dict[str, dict[str, tuple[str, ...]]] = {
    "rel-amazon": {
        "review": ("review_text", "summary"),
        "product": ("title", "description"),
    },
    "rel-stack": {
        "comments": ("Text",),
        "postHistory": ("Text",),
        "posts": ("Body", "Title"),
        "users": ("AboutMe",),
    },
    "rel-trial": {
        "eligibilities": ("criteria",),
        "outcomes": ("description",),
        "studies": (
            "brief_title",
            "official_title",
            "detailed_descriptions",
            "brief_summaries",
        ),
    },
    "rel-hm": {"article": ("detail_desc",)},
}

# Names of the entity itself are left out for every method too: they are not
# attributes but other spellings of its primary key, and as categories they
# let a model memorize individual drivers (driverRef alone took 30 to 46 % of
# the gradient boosting importance on rel-f1, measured on val, not test).
NAMES: dict[str, dict[str, tuple[str, ...]]] = {
    "rel-f1": {"drivers": ("driverRef", "code", "forename", "surname")},
}


def _left_out(dataset: str) -> dict[str, tuple[str, ...]]:
    """Columns left out of a dataset: :data:`FREE_TEXT` plus :data:`NAMES`."""
    tables = FREE_TEXT.get(dataset, {}).keys() | NAMES.get(dataset, {}).keys()
    return {
        t: FREE_TEXT.get(dataset, {}).get(t, ()) + NAMES.get(dataset, {}).get(t, ())
        for t in sorted(tables)
    }


def _write_db(loaded: Any, dataset: str, cache_dir: Path) -> Any:
    """Write a RelBench 3 database as Parquet files ready for the harness.

    The files hold what ``loaded.get_db()`` gives minus :func:`_left_out`:
    rows up to the test timestamp (inclusive, as RelBench's ``upto``) and
    foreign keys to rows removed by that cut set to null (as RelBench's
    ``validate_and_correct_db``). DuckDB streams them from the hosted files,
    so no table, and no text, is ever held in memory; later loads only check
    the marker file, which records the source files' sizes and modification
    times so a refreshed download is prepared again. Returns RelBench-shaped
    table metadata whose entries carry ``path`` instead of ``df``.
    """
    import json
    from types import SimpleNamespace

    import duckdb
    import pyarrow.parquet as pq

    dropped = _left_out(dataset)
    test = loaded.test_timestamp
    specs = loaded.manifest.tables
    stats = {name: (loaded.db_dir / f"{name}.parquet").stat() for name in sorted(specs)}
    tag = {
        "source": str(loaded.db_dir.resolve()),
        "files": {name: [st.st_size, st.st_mtime_ns] for name, st in stats.items()},
        "test_timestamp": str(test),
        "dropped": {k: list(v) for k, v in sorted(dropped.items())},
    }
    folder = Path(cache_dir) / "relbench" / dataset
    marker = folder / "prepared.json"
    paths = {name: folder / f"{name}.parquet" for name in specs}
    # Each file is written under a name of this process and moved into place,
    # the marker last: a concurrent run never reads a half-written file, and
    # two runs that prepare at once only write the same content twice.
    partial = f".tmp-{os.getpid()}"
    if not (marker.exists() and json.loads(marker.read_text()) == tag):
        folder.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        con = duckdb.connect()

        def source(name: str) -> str:
            path = str(loaded.db_dir / f"{name}.parquet").replace("'", "''")
            where = ""
            if specs[name].time_col is not None:
                where = f" WHERE \"{specs[name].time_col}\" <= TIMESTAMP '{test}'"
            return f"FROM read_parquet('{path}'){where}"

        kept_rows = {}
        for name in specs:
            row = con.execute(f"SELECT count(*) {source(name)}").fetchone()
            assert row is not None
            kept_rows[name] = int(row[0])
        for name, spec in specs.items():
            names = pq.ParquetFile(loaded.db_dir / f"{name}.parquet").schema_arrow.names
            columns = []
            for column in names:
                if column in dropped.get(name, ()):
                    continue
                parent = spec.fkeys.get(column)
                if parent is None:
                    columns.append(f'"{column}"')
                else:
                    columns.append(
                        f'CASE WHEN "{column}" >= {kept_rows[parent]} THEN NULL '
                        f'ELSE "{column}" END AS "{column}"'
                    )
            tmp = paths[name].with_name(paths[name].name + partial)
            target = str(tmp).replace("'", "''")
            con.execute(
                f"COPY (SELECT {', '.join(columns)} {source(name)}) "
                f"TO '{target}' (FORMAT parquet)"
            )
            os.replace(tmp, paths[name])
        con.close()
        tmp = marker.with_name(marker.name + partial)
        tmp.write_text(json.dumps(tag))
        os.replace(tmp, marker)
    return SimpleNamespace(
        table_dict={
            name: SimpleNamespace(
                path=paths[name],
                pkey_col=spec.pkey,
                time_col=spec.time_col,
                fkey_col_to_pkey_table=dict(spec.fkeys),
            )
            for name, spec in specs.items()
        }
    )


def _open(
    dataset: str, task_name: str, download: bool, cache_dir: Path
) -> tuple[Any, Any]:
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
            return _write_db(loaded, dataset, cache_dir), loaded.load_task(task_name)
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

    db, task = _open(dataset, task_name, options.download, options.cache_dir)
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
    paths: dict[str, Path] = {}
    primary_keys: dict[str, str | None] = {}
    relationships: list[tuple[str, str, str, str]] = []
    time_columns: dict[str, str] = {}
    dropped = _left_out(dataset)
    for name, table in db.table_dict.items():
        if getattr(table, "path", None) is not None:
            paths[name] = table.path  # Prepared by _write_db, text already out.
        else:
            # RelBench 1 databases are pandas frames that still hold the text.
            text = [c for c in dropped.get(name, ()) if c in table.df.columns]
            tables[name] = table.df.drop(columns=text) if text else table.df
        primary_keys[name] = table.pkey_col
        if table.time_col is not None:
            time_columns[name] = table.time_col
    for name, table in db.table_dict.items():
        for column, parent in table.fkey_col_to_pkey_table.items():
            parent_key = db.table_dict[parent].pkey_col
            relationships.append((name, column, parent, parent_key))
    return TaskData(
        tables=ParquetTables(paths) if paths else tables,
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
            "RelBench: official train/val/test tables; models are tuned and "
            "early stopped on val, refitted as the refit regime note says and "
            "scored on test.",
            "RelBench: rows are visible when their timestamp is strictly before "
            "the sample's cutoff (sklink's rule), for every method.",
            *(
                [
                    f"RelBench: {kind} left out for every method: "
                    + ", ".join(
                        f"{t}.{c}" for t, cols in sorted(left.items()) for c in cols
                    )
                    + "."
                    for kind, left in (
                        ("free-text columns", FREE_TEXT.get(dataset, {})),
                        (
                            "names of the entity (spellings of its key)",
                            NAMES.get(dataset, {}),
                        ),
                    )
                    if left
                ]
            ),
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
