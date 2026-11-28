"""Data structures shared by the dataset loaders."""

from __future__ import annotations

import os
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from sklink import Database

__all__ = [
    "DatasetUnavailableError",
    "FeatureBuilder",
    "LoadOptions",
    "ParquetTables",
    "TaskData",
    "TaskSpec",
    "kaggle_download",
    "read_table",
    "table_shape",
]

TaskType = Literal["binary", "regression"]
SplitKind = Literal["kfold", "official", "temporal"]


class DatasetUnavailableError(RuntimeError):
    """The data of a dataset is not in the cache and cannot be obtained."""


class FeatureBuilder(Protocol):
    """Turns population rows into a flat table, learning only in ``fit``."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Learn vocabularies or feature definitions from training rows."""
        ...

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return one row of features per row of ``X``, in order."""
        ...


@dataclass(frozen=True)
class LoadOptions:
    """How to obtain the data of a dataset.

    Parameters
    ----------
    cache_dir : Path
        Folder with the raw files of every dataset, one subfolder each.
    download : bool
        Whether a loader may download missing files with the user's
        credentials.
    extra : mapping
        Dataset-specific options (``--dataset-option key=value``).
    """

    cache_dir: Path
    download: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


class ParquetTables(Mapping[str, "pd.DataFrame"]):
    """Tables kept as Parquet files and read into pandas only when asked for.

    Methods that work on pandas frames (the entity table of ``entity_only``,
    Featuretools) read the tables they use; :meth:`TaskData.get_database`
    hands the paths to :class:`sklink.Database`, which reads them column by
    column without a pandas copy.
    """

    def __init__(self, paths: Mapping[str, Path]) -> None:
        self.paths = dict(paths)
        self._frames: dict[str, pd.DataFrame] = {}

    def __getitem__(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            import pandas as pd

            self._frames[name] = pd.read_parquet(self.paths[name])
        return self._frames[name]

    def __iter__(self) -> Any:
        return iter(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def shape(self, name: str) -> tuple[int, int]:
        """Rows and columns of a table, from the Parquet metadata."""
        import pyarrow.parquet as pq

        meta = pq.ParquetFile(self.paths[name]).metadata
        return meta.num_rows, meta.num_columns


def table_shape(tables: Mapping[str, Any], name: str) -> tuple[int, int]:
    """Rows and columns of one table, without reading a Parquet table."""
    if isinstance(tables, ParquetTables):
        return tables.shape(name)
    frame = tables[name]
    return len(frame), frame.shape[1]


@dataclass
class TaskData:
    """Everything a benchmark run needs for one (dataset, task).

    ``tables``, ``primary_keys``, ``relationships`` and ``time_columns``
    describe the same cleaned data the :class:`sklink.Database` holds, so that
    every method sees identical inputs. ``X`` is the population table: the
    entity key, the cutoff column when ``time`` is set, and sample features.

    Parameters
    ----------
    tables : dict of str to DataFrame, or ParquetTables
        Raw (cleaned) tables, without the label. With :class:`ParquetTables`
        the database is built from the files.
    primary_keys : dict of str to str or None
        Primary key of every table.
    relationships : list of (child, child_column, parent, parent_column)
        Foreign keys.
    time_columns : dict of str to str
        Time column of the tables whose rows appear over time.
    X : DataFrame
        Population table.
    y : ndarray
        Label of every row of ``X``.
    entity, key, time : str
        Entity table, key column of ``X`` and cutoff column of ``X`` (or None).
    official : tuple of ndarray or None
        ``(train, valid, test)`` row positions of an official split.
    manual : callable or None
        Factory of the hand-written feature builder of this dataset.
    manual_reference : str or None
        Public solution the hand-written features follow.
    notes : list of str
        Protocol notes specific to this dataset (cleaning, corrections).
    database : Database or None
        Prebuilt database; built from the tables when ``None``.
    column_types, exclude : dict
        Passed to :class:`sklink.Database`.
    prediction_columns : (str, str, str) or None
        Entity, time and target column names of the official prediction table
        (RelBench leaderboard format); ``None`` when the task has none.
    """

    tables: Mapping[str, pd.DataFrame]
    primary_keys: dict[str, str | None]
    relationships: list[tuple[str, str, str, str]]
    time_columns: dict[str, str]
    X: pd.DataFrame
    y: np.ndarray
    entity: str
    key: str
    time: str | None = None
    official: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    manual: Callable[[TaskData], FeatureBuilder] | None = None
    manual_reference: str | None = None
    notes: list[str] = field(default_factory=list)
    database: Database | None = None
    column_types: dict[str, dict[str, Any]] = field(default_factory=dict)
    exclude: dict[str, list[str]] = field(default_factory=dict)
    prediction_columns: tuple[str, str, str] | None = None

    def get_database(self) -> Database:
        """Return the :class:`sklink.Database`, building it on first use."""
        if self.database is None:
            from sklink import Database

            tables: Mapping[str, Any] = self.tables
            if isinstance(tables, ParquetTables):
                tables = {name: str(path) for name, path in tables.paths.items()}
            self.database = Database(
                tables,
                primary_keys=self.primary_keys,
                relationships=[
                    (f"{child}.{child_col}", f"{parent}.{parent_col}")
                    for child, child_col, parent, parent_col in self.relationships
                ],
                time_columns=self.time_columns or None,
                column_types=self.column_types or None,
                exclude=self.exclude or None,
                # Rows whose parent is outside the data (for example, Kaggle test
                # applicants) are unreachable and therefore harmless.
                orphans="ignore",
            )
        return self.database


@dataclass(frozen=True)
class TaskSpec:
    """Static description of a (dataset, task) and how to load it.

    Parameters
    ----------
    dataset, task : str
        Names used on the command line and in the results file name.
    display_name : str
        Human-readable name for the documentation site.
    source, url, license : str
        Where the data comes from and under which terms. Data is never
        redistributed by this repository.
    metric : str
        Metric name from :data:`benchmarks.schema.METRICS`.
    task_type : {"binary", "regression"}
        Learning task.
    split : {"kfold", "official", "temporal"}
        Evaluation protocol.
    load : callable
        ``load(options) -> TaskData``.
    description : str
        One line for ``--list``.
    label_horizon : str or None, default=None
        For a ``temporal`` split, how far after its cutoff the label of a
        sample looks (``"90D"``); passed to
        :class:`sklink.model_selection.TemporalCutoffSplit` so that training
        labels never overlap the test period. ``None`` means the label is
        known at the cutoff.
    """

    dataset: str
    task: str
    display_name: str
    source: str
    url: str
    license: str
    metric: str
    task_type: TaskType
    split: SplitKind
    load: Callable[[LoadOptions], TaskData]
    description: str
    label_horizon: str | None = None


def read_table(folder: Path, name: str, **read_csv: Any) -> pd.DataFrame:
    """Read ``<name>.parquet`` from ``folder``, else ``<name>.csv`` or ``.asc``.

    The separator of a text file (``,``, ``;`` or a tab) is detected from its
    header.
    The first read of a CSV writes a Parquet copy next to it (when PyArrow is
    installed), which later runs read much faster.

    Parameters
    ----------
    folder : Path
        Folder of the dataset in the cache.
    name : str
        File name without extension.
    **read_csv
        Passed to :func:`pandas.read_csv`.

    Returns
    -------
    table : DataFrame
    """
    import importlib.util

    import pandas as pd

    parquet = folder / f"{name}.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    for suffix in (".csv", ".asc"):
        path = folder / f"{name}{suffix}"
        if path.exists():
            if "sep" not in read_csv:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    header = handle.readline()
                read_csv["sep"] = max(",;\t", key=header.count)
            frame = pd.read_csv(path, low_memory=False, **read_csv)
            if importlib.util.find_spec("pyarrow") is not None:
                # Written under another name first: an interrupted write must not
                # leave a truncated cache that later runs would read.
                partial = parquet.with_name(parquet.name + ".partial")
                frame.to_parquet(partial, index=False)
                os.replace(partial, parquet)
            return frame
    raise DatasetUnavailableError(
        f"Missing table {name!r}: expected {name}.parquet, {name}.csv or "
        f"{name}.asc in {folder}."
    )


def kaggle_download(competition: str, folder: Path) -> None:
    """Download and unzip the files of a Kaggle competition.

    Uses the user's own Kaggle credentials (``~/.kaggle/kaggle.json`` or the
    ``KAGGLE_USERNAME``/``KAGGLE_KEY`` variables) through the ``kaggle``
    package. The competition rules must have been accepted on the website.

    Parameters
    ----------
    competition : str
        Competition slug.
    folder : Path
        Destination folder.
    """
    import importlib.util

    if importlib.util.find_spec("kaggle") is None:
        raise DatasetUnavailableError(
            "Downloading needs the Kaggle API (run with `--with kaggle`, see "
            "benchmarks/README.md)."
        )
    try:
        # Importing the package already authenticates in some kaggle versions.
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except OSError as error:
        raise DatasetUnavailableError(
            "No Kaggle credentials: put your API token in ~/.kaggle/kaggle.json "
            "or set KAGGLE_USERNAME and KAGGLE_KEY."
        ) from error
    folder.mkdir(parents=True, exist_ok=True)
    api.competition_download_files(competition, path=os.fspath(folder), quiet=False)
    for archive in folder.glob("*.zip"):
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(folder)
