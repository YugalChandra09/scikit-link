"""Home Credit Default Risk (Kaggle, 2018): 7 tables, default, ROC AUC.

The data cannot be redistributed. Accept the competition rules on Kaggle, then
either run with ``--download`` (uses your own Kaggle API token) or unzip the
competition files into ``<cache>/home-credit-default-risk/``.

Only ``application_train`` has labels (the private leaderboard is not
available), so the protocol is a stratified 5-fold cross-validation on it,
repeated over seeds. Child rows of the unlabeled ``application_test``
applicants are dropped when loading, since no sample can reach them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from benchmarks._aggregate import aggregate, categorical_columns, one_hot, vocabularies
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

__all__ = ["TASKS", "HomeCreditManualFeatures"]

COMPETITION = "home-credit-default-risk"
KEY = "SK_ID_CURR"
_FILES = {
    "application": "application_train",
    "bureau": "bureau",
    "bureau_balance": "bureau_balance",
    "previous_application": "previous_application",
    "POS_CASH_balance": "POS_CASH_balance",
    "installments_payments": "installments_payments",
    "credit_card_balance": "credit_card_balance",
}
_SENTINEL = 365243
_PREV_DAYS = (
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
)
REFERENCE = (
    "Aguiar, A. (2018). LightGBM with Simple Features. Kaggle kernel, Home "
    "Credit Default Risk, https://www.kaggle.com/code/jsaguiar/"
    "lightgbm-with-simple-features (private LB ~0.79). Reimplemented in "
    "benchmarks/datasets/home_credit.py."
)
NOTES = [
    "Home Credit: the private leaderboard is unavailable, so scores come from "
    "stratified k-fold cross-validation on application_train.",
    "Home Credit: DAYS_* values 365243 (a sentinel for missing) are set to "
    "missing for every method, as in the public kernels.",
    "Home Credit manual features (corrected for rule 2): the kernel one-hot "
    "encodes categories on train+test; here vocabularies are learned on the "
    "training rows of each split. The kernel drops 4 rows with CODE_GENDER "
    "'XNA'; here every method sees all rows. Application categoricals are "
    "passed to the GBDT as native categoricals instead of one-hot columns, "
    "and infinite ratios are set to missing.",
]

_BUREAU_NUM = {
    "DAYS_CREDIT": ["min", "max", "mean", "var"],
    "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
    "DAYS_CREDIT_UPDATE": ["mean"],
    "CREDIT_DAY_OVERDUE": ["max", "mean"],
    "AMT_CREDIT_MAX_OVERDUE": ["mean"],
    "AMT_CREDIT_SUM": ["max", "mean", "sum"],
    "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
    "AMT_CREDIT_SUM_OVERDUE": ["mean"],
    "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
    "AMT_ANNUITY": ["max", "mean"],
    "CNT_CREDIT_PROLONG": ["sum"],
    "MONTHS_BALANCE_MIN": ["min"],
    "MONTHS_BALANCE_MAX": ["max"],
    "MONTHS_BALANCE_SIZE": ["mean", "sum"],
}
_PREV_NUM = {
    "AMT_ANNUITY": ["min", "max", "mean"],
    "AMT_APPLICATION": ["min", "max", "mean"],
    "AMT_CREDIT": ["min", "max", "mean"],
    "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
    "AMT_DOWN_PAYMENT": ["min", "max", "mean"],
    "AMT_GOODS_PRICE": ["min", "max", "mean"],
    "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
    "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
    "DAYS_DECISION": ["min", "max", "mean"],
    "CNT_PAYMENT": ["mean", "sum"],
}
_POS_NUM = {
    "MONTHS_BALANCE": ["max", "mean", "size"],
    "SK_DPD": ["max", "mean"],
    "SK_DPD_DEF": ["max", "mean"],
}
_INSTAL_NUM = {
    "NUM_INSTALMENT_VERSION": ["nunique"],
    "DPD": ["max", "mean", "sum"],
    "DBD": ["max", "mean", "sum"],
    "PAYMENT_PERC": ["max", "mean", "sum", "var"],
    "PAYMENT_DIFF": ["max", "mean", "sum", "var"],
    "AMT_INSTALMENT": ["max", "mean", "sum"],
    "AMT_PAYMENT": ["min", "max", "mean", "sum"],
    "DAYS_ENTRY_PAYMENT": ["max", "mean", "sum"],
}


class HomeCreditManualFeatures:
    """The aggregation recipe of the "LightGBM with Simple Features" kernel.

    Numeric min/max/mean/sum/var per child table, means of one-hot
    categories, credit/income style ratios, active/closed splits of
    ``bureau`` and approved/refused splits of ``previous_application``.
    Category vocabularies are learned in ``fit`` from the rows of the
    training applicants only.

    Parameters
    ----------
    data : TaskData
        The Home Credit task.
    """

    def __init__(self, data: TaskData) -> None:
        self.data = data

    def _rows(self, table: str, ids: pd.Series) -> pd.DataFrame:
        frame = self.data.tables[table]
        return frame[frame[KEY].isin(ids)]

    def _balance(self, bureau: pd.DataFrame) -> pd.DataFrame:
        balance = self.data.tables["bureau_balance"]
        return balance[balance["SK_ID_BUREAU"].isin(bureau["SK_ID_BUREAU"])]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Learn one-hot vocabularies on the training applicants' rows."""
        ids = X[KEY]
        self.vocab_: dict[str, dict[str, list[object]]] = {}
        bureau = self._rows("bureau", ids)
        self.vocab_["bureau_balance"] = vocabularies(self._balance(bureau), ["STATUS"])
        for table in (
            "bureau",
            "previous_application",
            "POS_CASH_balance",
            "installments_payments",
            "credit_card_balance",
        ):
            rows = self._rows(table, ids)
            self.vocab_[table] = vocabularies(rows, categorical_columns(rows))
        return self

    def _encoded(
        self, table: str, rows: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str]]:
        encoded = one_hot(rows, self.vocab_[table])
        return encoded, [c for c in encoded.columns if c not in rows.columns]

    def _bureau(self, ids: pd.Series) -> list[pd.DataFrame]:
        bureau = self._rows("bureau", ids)
        balance, balance_cat = self._encoded("bureau_balance", self._balance(bureau))
        spec = {"MONTHS_BALANCE": ["min", "max", "size"]}
        spec.update({c: ["mean"] for c in balance_cat})
        balance_agg = aggregate(balance, "SK_ID_BUREAU", spec, "")
        bureau, bureau_cat = self._encoded("bureau", bureau)
        bureau = bureau.join(balance_agg, on="SK_ID_BUREAU").drop(
            columns="SK_ID_BUREAU"
        )
        cat_spec = {c: ["mean"] for c in bureau_cat}
        cat_spec.update({f"{c}_MEAN".upper(): ["mean"] for c in balance_cat})
        parts = [aggregate(bureau, KEY, {**_BUREAU_NUM, **cat_spec}, "BURO_")]
        for status, prefix in (("Active", "ACTIVE_"), ("Closed", "CLOSED_")):
            column = f"CREDIT_ACTIVE_{status}"
            subset = (
                bureau[bureau[column] == 1] if column in bureau else bureau.iloc[:0]
            )
            parts.append(aggregate(subset, KEY, _BUREAU_NUM, prefix))
        return parts

    def _previous(self, ids: pd.Series) -> list[pd.DataFrame]:
        prev, prev_cat = self._encoded(
            "previous_application", self._rows("previous_application", ids)
        )
        prev["APP_CREDIT_PERC"] = prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]
        cat_spec = {c: ["mean"] for c in prev_cat}
        parts = [aggregate(prev, KEY, {**_PREV_NUM, **cat_spec}, "PREV_")]
        for status, prefix in (("Approved", "APPROVED_"), ("Refused", "REFUSED_")):
            column = f"NAME_CONTRACT_STATUS_{status}"
            subset = prev[prev[column] == 1] if column in prev else prev.iloc[:0]
            parts.append(aggregate(subset, KEY, _PREV_NUM, prefix))
        return parts

    def _pos(self, ids: pd.Series) -> list[pd.DataFrame]:
        pos, pos_cat = self._encoded(
            "POS_CASH_balance", self._rows("POS_CASH_balance", ids)
        )
        spec = {**_POS_NUM, **{c: ["mean"] for c in pos_cat}}
        agg = aggregate(pos, KEY, spec, "POS_")
        agg["POS_COUNT"] = pos.groupby(KEY).size()
        return [agg]

    def _installments(self, ids: pd.Series) -> list[pd.DataFrame]:
        ins, ins_cat = self._encoded(
            "installments_payments", self._rows("installments_payments", ids)
        )
        ins["PAYMENT_PERC"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"]
        ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
        ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
        ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
        spec = {**_INSTAL_NUM, **{c: ["mean"] for c in ins_cat}}
        agg = aggregate(ins, KEY, spec, "INSTAL_")
        agg["INSTAL_COUNT"] = ins.groupby(KEY).size()
        return [agg]

    def _credit_card(self, ids: pd.Series) -> list[pd.DataFrame]:
        cc, _ = self._encoded(
            "credit_card_balance", self._rows("credit_card_balance", ids)
        )
        cc = cc.drop(columns="SK_ID_PREV")
        spec = {c: ["min", "max", "mean", "sum", "var"] for c in cc.columns if c != KEY}
        agg = aggregate(cc, KEY, spec, "CC_")
        agg["CC_COUNT"] = cc.groupby(KEY).size()
        return [agg]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Application features, ratios and per-applicant aggregates."""
        import pandas as pd

        ids = X[KEY].drop_duplicates()
        app = X[[KEY]].merge(self.data.tables["application"], on=KEY, how="left")
        app["DAYS_EMPLOYED_PERC"] = app["DAYS_EMPLOYED"] / app["DAYS_BIRTH"]
        app["INCOME_CREDIT_PERC"] = app["AMT_INCOME_TOTAL"] / app["AMT_CREDIT"]
        app["INCOME_PER_PERSON"] = app["AMT_INCOME_TOTAL"] / app["CNT_FAM_MEMBERS"]
        app["ANNUITY_INCOME_PERC"] = app["AMT_ANNUITY"] / app["AMT_INCOME_TOTAL"]
        app["PAYMENT_RATE"] = app["AMT_ANNUITY"] / app["AMT_CREDIT"]
        parts = [
            *self._bureau(ids),
            *self._previous(ids),
            *self._pos(ids),
            *self._installments(ids),
            *self._credit_card(ids),
        ]
        children = pd.concat(parts, axis=1)
        features = app.join(children, on=KEY).drop(columns=KEY)
        numeric = features.select_dtypes("number").columns
        features[numeric] = features[numeric].replace([np.inf, -np.inf], np.nan)
        features.index = X.index
        return features


def _load(options: LoadOptions) -> TaskData:
    folder = options.cache_dir / COMPETITION
    missing = [f for f in _FILES.values() if not _present(folder, f)]
    if missing and options.download:
        kaggle_download(COMPETITION, folder)
    elif missing:
        raise DatasetUnavailableError(
            f"Home Credit files {missing} not found in {folder}. Accept the rules "
            f"at https://www.kaggle.com/c/{COMPETITION}, then rerun with "
            "--download or unzip the competition files there."
        )
    tables = {name: read_table(folder, file) for name, file in _FILES.items()}
    application = tables["application"]
    application["DAYS_EMPLOYED"] = application["DAYS_EMPLOYED"].replace(
        _SENTINEL, np.nan
    )
    previous = tables["previous_application"]
    for column in _PREV_DAYS:
        previous[column] = previous[column].replace(_SENTINEL, np.nan)
    y = application.pop("TARGET").to_numpy()
    ids = application[KEY]
    for name in (
        "bureau",
        "previous_application",
        "POS_CASH_balance",
        "installments_payments",
        "credit_card_balance",
    ):
        tables[name] = tables[name][tables[name][KEY].isin(ids)].reset_index(drop=True)
    balance = tables["bureau_balance"]
    tables["bureau_balance"] = balance[
        balance["SK_ID_BUREAU"].isin(tables["bureau"]["SK_ID_BUREAU"])
    ].reset_index(drop=True)
    relationships = [
        ("bureau", KEY, "application", KEY),
        ("bureau_balance", "SK_ID_BUREAU", "bureau", "SK_ID_BUREAU"),
        ("previous_application", KEY, "application", KEY),
    ]
    for name in ("POS_CASH_balance", "installments_payments", "credit_card_balance"):
        relationships.append((name, "SK_ID_PREV", "previous_application", "SK_ID_PREV"))
        relationships.append((name, KEY, "application", KEY))
    return TaskData(
        tables=tables,
        primary_keys={
            "application": KEY,
            "bureau": "SK_ID_BUREAU",
            "bureau_balance": None,
            "previous_application": "SK_ID_PREV",
            "POS_CASH_balance": None,
            "installments_payments": None,
            "credit_card_balance": None,
        },
        relationships=relationships,
        time_columns={},
        X=application[[KEY]].copy(),
        y=y,
        entity="application",
        key=KEY,
        manual=HomeCreditManualFeatures,
        manual_reference=REFERENCE,
        notes=list(NOTES),
    )


def _present(folder: Path, name: str) -> bool:
    return any((folder / f"{name}{s}").exists() for s in (".csv", ".parquet"))


TASKS = [
    TaskSpec(
        dataset="home_credit",
        task="default",
        display_name="Home Credit Default Risk",
        source="Kaggle competition (Home Credit Group, 2018)",
        url=f"https://www.kaggle.com/c/{COMPETITION}",
        license="Kaggle competition rules (accept on Kaggle; no redistribution)",
        metric="roc_auc",
        task_type="binary",
        split="kfold",
        load=_load,
        description="7 tables, 307,511 applicants; TARGET = payment difficulties",
    )
]
