"""Elo Merchant Category Recommendation (Kaggle, 2019): loyalty score, RMSE.

The data cannot be redistributed. Accept the competition rules on Kaggle, then
either run with ``--download`` (uses your own Kaggle API token) or unzip the
competition files into ``<cache>/elo-merchant-category-recommendation/``.

Only ``train`` has labels (the private leaderboard is not available), so the
protocol is a 5-fold cross-validation on it, repeated over seeds. Transactions
of the unlabeled ``test`` cards are dropped when loading, since no sample can
reach them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from benchmarks._aggregate import aggregate, one_hot, vocabularies
from benchmarks.datasets._base import (
    DatasetUnavailableError,
    LoadOptions,
    TaskData,
    TaskSpec,
    kaggle_download,
    read_table,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["TASKS", "EloManualFeatures"]

COMPETITION = "elo-merchant-category-recommendation"
KEY = "card_id"
_TRANSACTIONS = {
    "historical_transactions": "hist_",
    "new_merchant_transactions": "new_",
}
_FILES = ("train", *_TRANSACTIONS, "merchants")
#: Integer codes of categories (cities, states, merchant categories, sectors).
_CODES = ("city_id", "state_id", "merchant_category_id", "subsector_id")
REFERENCE = (
    "Aggregations per card over both transaction tables in the style of the "
    "public kernels of the competition, e.g. Chau Ngoc Huynh (2019), My first "
    "kernel (3.699), https://www.kaggle.com/code/chauhuynh/my-first-kernel-3-699, "
    "and the month-lag and authorized-flag features of the top public "
    "solutions. Reimplemented in benchmarks/datasets/elo.py."
)
NOTES = [
    "Elo: the private leaderboard is unavailable, so scores come from 5-fold "
    "cross-validation on train; the target outliers (about -33) are kept.",
    "Elo: for every method, authorized_flag and category_1 (Y/N) become 1/0, "
    "dates are parsed, merchants with a repeated merchant_id keep their first "
    "row and infinite merchant averages are set to missing. For sklink, the "
    "integer codes city_id, state_id, merchant_category_id and subsector_id "
    "of the transactions are declared categorical.",
    "Elo manual features (corrected for rule 2): the category vocabularies are "
    "learned on the training cards of each split, not on train+test.",
]

_NUMERIC = {
    "purchase_amount": ["sum", "mean", "max", "min", "std"],
    "installments": ["sum", "mean", "max", "min", "std"],
    "month_lag": ["min", "max", "mean", "std"],
    "authorized_flag": ["sum", "mean"],
    "category_1": ["sum", "mean"],
    "merchant_id": ["nunique"],
    "merchant_category_id": ["nunique"],
    "city_id": ["nunique"],
    "state_id": ["nunique"],
    "subsector_id": ["nunique"],
    "purchase_month": ["nunique"],
    "purchase_date": ["min", "max"],
}


class EloManualFeatures:
    """Per-card aggregations of the historical and new transactions.

    For each transaction table: moments of amounts, installments and month
    lags, the share of authorized transactions and of ``category_1``, the
    number of distinct merchants, categories, cities, states, sectors and
    months, the first and last purchase, one-hot means of ``category_2`` and
    ``category_3``, statistics of the monthly totals (per ``month_lag``), and,
    for the historical table, separate aggregations of the authorized and
    refused transactions. Then ratios between new and historical activity and
    the card's own columns. Category vocabularies are learned in ``fit`` from
    the training cards' rows only.

    Parameters
    ----------
    data : TaskData
        The Elo task.
    """

    def __init__(self, data: TaskData) -> None:
        self.data = data

    def _rows(self, table: str, ids: pd.Series) -> pd.DataFrame:
        frame = self.data.tables[table]
        return frame[frame[KEY].isin(ids)]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Learn the category vocabularies of the training cards' rows."""
        ids = X[KEY]
        self.vocab_ = {
            table: vocabularies(self._rows(table, ids), ["category_2", "category_3"])
            for table in _TRANSACTIONS
        }
        return self

    def _table(self, table: str, prefix: str, ids: pd.Series) -> pd.DataFrame:
        import pandas as pd

        rows = self._rows(table, ids).copy()
        rows["purchase_month"] = rows["purchase_date"].dt.to_period("M")
        encoded = one_hot(rows, self.vocab_[table])
        indicators = [c for c in encoded.columns if c not in rows.columns]
        spec = {**_NUMERIC, **{c: ["mean"] for c in indicators}}
        spec["purchase_amount"] = [*spec["purchase_amount"], "size"]
        totals = aggregate(encoded, KEY, spec, prefix)
        name = prefix.upper()
        span = totals[f"{name}PURCHASE_DATE_MAX"] - totals[f"{name}PURCHASE_DATE_MIN"]
        totals[f"{name}PURCHASE_SPAN_DAYS"] = span.dt.days
        parts = [totals]

        monthly = (
            rows.groupby([KEY, "month_lag"], sort=False)["purchase_amount"]
            .agg(["sum", "size"])
            .reset_index()
        )
        parts.append(
            aggregate(
                monthly,
                KEY,
                {"sum": ["mean", "std", "max"], "size": ["mean", "std"]},
                f"{prefix}monthly_",
            )
        )
        if prefix == "hist_":
            for flag, name in ((1, "auth_"), (0, "refused_")):
                subset = rows[rows["authorized_flag"] == flag]
                parts.append(
                    aggregate(
                        subset,
                        KEY,
                        {"purchase_amount": ["size", "sum", "mean", "max"]},
                        f"{prefix}{name}",
                    )
                )
        return pd.concat(parts, axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Card columns, per-card aggregates and their ratios."""
        import pandas as pd

        ids = X[KEY].drop_duplicates()
        cards = X[[KEY]].merge(self.data.tables["cards"], on=KEY, how="left")
        children = pd.concat(
            [self._table(t, p, ids) for t, p in _TRANSACTIONS.items()], axis=1
        )
        features = cards.join(children, on=KEY).drop(columns=KEY)
        for column in features.columns:
            if column.endswith(("_SIZE", "_SUM")) and "MONTHLY" not in column:
                features[column] = features[column].fillna(0.0)
        hist, new = "HIST_PURCHASE_AMOUNT", "NEW_PURCHASE_AMOUNT"
        features["NEW_HIST_COUNT_RATIO"] = features[f"{new}_SIZE"] / features[
            f"{hist}_SIZE"
        ].replace(0.0, np.nan)
        features["NEW_HIST_SUM_RATIO"] = features[f"{new}_SUM"] / features[
            f"{hist}_SUM"
        ].replace(0.0, np.nan)
        first = features["HIST_PURCHASE_DATE_MIN"]
        features["DAYS_ACTIVE_TO_FIRST_PURCHASE"] = (
            first - features["first_active_month"]
        ).dt.days
        numeric = features.select_dtypes("number").columns
        features[numeric] = features[numeric].replace([np.inf, -np.inf], np.nan)
        features.index = X.index
        return features


def _flag(values: pd.Series) -> pd.Series:
    """``Y``/``N`` as 1/0; anything else is an error, not a silent cast."""
    mapped = values.map({"Y": 1.0, "N": 0.0})
    if mapped.isna().any() and not values[mapped.isna()].isna().all():
        raise ValueError(f"Column {values.name!r} holds values other than Y and N.")
    return mapped


def _load(options: LoadOptions) -> TaskData:
    import pandas as pd

    folder = options.cache_dir / COMPETITION
    missing = [f for f in _FILES if not _present(folder, f)]
    if missing and options.download:
        kaggle_download(COMPETITION, folder)
    elif missing:
        raise DatasetUnavailableError(
            f"Elo files {missing} not found in {folder}. Accept the rules at "
            f"https://www.kaggle.com/c/{COMPETITION}, then rerun with "
            "--download or unzip the competition files there."
        )
    cards = read_table(folder, "train")
    cards["first_active_month"] = pd.to_datetime(
        cards["first_active_month"], format="%Y-%m"
    )
    y = cards.pop("target").to_numpy(dtype=float)
    tables = {"cards": cards}
    for name in _TRANSACTIONS:
        frame = read_table(folder, name)
        frame = frame[frame[KEY].isin(cards[KEY])].reset_index(drop=True)
        frame["authorized_flag"] = _flag(frame["authorized_flag"])
        frame["category_1"] = _flag(frame["category_1"])
        frame["purchase_date"] = pd.to_datetime(frame["purchase_date"])
        tables[name] = frame
    merchants = read_table(folder, "merchants").drop_duplicates(
        "merchant_id", keep="first"
    )
    numeric = merchants.select_dtypes("number").columns
    merchants[numeric] = merchants[numeric].replace([np.inf, -np.inf], np.nan)
    tables["merchants"] = merchants.reset_index(drop=True)
    relationships = []
    for name in _TRANSACTIONS:
        relationships.append((name, KEY, "cards", KEY))
        relationships.append((name, "merchant_id", "merchants", "merchant_id"))
    return TaskData(
        tables=tables,
        primary_keys={
            "cards": KEY,
            "historical_transactions": None,
            "new_merchant_transactions": None,
            "merchants": "merchant_id",
        },
        relationships=relationships,
        time_columns={},
        X=cards[[KEY]].copy(),
        y=y,
        entity="cards",
        key=KEY,
        manual=EloManualFeatures,
        manual_reference=REFERENCE,
        notes=list(NOTES),
        column_types={
            name: dict.fromkeys(_CODES, "categorical") for name in _TRANSACTIONS
        },
    )


def _present(folder: Path, name: str) -> bool:
    return any((folder / f"{name}{s}").exists() for s in (".csv", ".parquet"))


TASKS = [
    TaskSpec(
        dataset="elo",
        task="loyalty",
        display_name="Elo Merchant Category Recommendation",
        source="Kaggle competition (Elo, 2019)",
        url=f"https://www.kaggle.com/c/{COMPETITION}",
        license="Kaggle competition rules (accept on Kaggle; no redistribution)",
        metric="rmse",
        task_type="regression",
        split="kfold",
        load=_load,
        description="4 tables, 201,917 cards; target = loyalty score",
    )
]
