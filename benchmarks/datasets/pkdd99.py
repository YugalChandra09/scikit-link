"""PKDD'99 Financial (Berka) from the CTU relational repository: loan default.

Put one file per table in ``<cache>/pkdd99/``: ``account``, ``card``,
``client``, ``disp``, ``district``, ``loan``, ``order`` and ``trans``, as
``.csv`` exports of the ``financial`` database of the CTU Prague Relational
Learning Repository, or the original ``.asc`` files of the PKDD'99 Discovery
Challenge (separator ``;``). See ``benchmarks/README.md``.

The task is the classic one: predict whether a loan ends badly (status ``B``
or ``D``) from what was known on the day it was granted. Each sample is the
loan's account with the loan date as cutoff, so transactions and cards after
that date are invisible to every method. ``order``, ``disp`` and ``client``
have no dates and are used as given, like in the literature.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Self

import numpy as np

from benchmarks._aggregate import (
    SAMPLE,
    aggregate,
    attach_samples,
    one_hot,
    vocabularies,
)
from benchmarks.datasets._base import (
    DatasetUnavailableError,
    LoadOptions,
    TaskData,
    TaskSpec,
    read_table,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["TASKS", "Pkdd99ManualFeatures"]

FOLDER = "pkdd99"
_TABLES = ("account", "card", "client", "disp", "district", "loan", "order", "trans")
REFERENCE = (
    "Classic transaction aggregations of the PKDD'99 financial data, after "
    "Berka, P. (2000). Guide to the Financial Data Set, PKDD 2000 Discovery "
    "Challenge, and the aggregation-based propositionalization of Krogel, M.-A. "
    "and Wrobel, S. (2001). Transformation-based learning using multirelational "
    "aggregation. ILP 2001. Reimplemented in benchmarks/datasets/pkdd99.py."
)
NOTES = [
    "PKDD'99: one sample per loan (682), label = status B or D; the loan "
    "date is the cutoff, so only transactions and cards before it are used.",
    "PKDD'99: order, disp and client tables have no dates and are used as "
    "given by every method.",
]
_WINDOWS_DAYS = (90, 180, 365)


def _dates(values: pd.Series) -> pd.Series:
    """Parse ``YYMMDD`` integers (original files) or ISO dates (CTU exports)."""
    import pandas as pd

    text = values.astype("string").str.strip()
    if text.dropna().str.fullmatch(r"\d{6}(\s.*)?").all():
        return pd.to_datetime("19" + text.str.slice(0, 6), format="%Y%m%d")
    return pd.to_datetime(text)


def _client(frame: pd.DataFrame) -> pd.DataFrame:
    """Gender and birth date from ``birth_number`` (month + 50 for women).

    The CTU export already has ``gender`` and ``birth_date`` columns instead;
    then only the dates are parsed.
    """
    import pandas as pd

    if "birth_number" not in frame:
        if "birth_date" in frame:
            frame["birth_date"] = _dates(frame["birth_date"])
        return frame
    number = frame.pop("birth_number").astype("string").str.strip().str.slice(0, 6)
    year = number.str.slice(0, 2).astype(int)
    month = number.str.slice(2, 4).astype(int)
    day = number.str.slice(4, 6).astype(int)
    frame["gender"] = np.where(month > 50, "F", "M")
    frame["birth_date"] = pd.to_datetime(
        {"year": 1900 + year, "month": month.where(month <= 50, month - 50), "day": day}
    )
    return frame


def _district(frame: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd

    frame = frame.rename(columns={"A1": "district_id"})
    for column in frame.columns:
        if re.fullmatch(r"A\d+", column) and column not in ("A2", "A3"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


class Pkdd99ManualFeatures:
    """Hand-written loan features: account, owner, district and transactions.

    Per sample (transactions strictly before the loan date): counts, sums and
    moments of amounts and balances, overall and per transaction type,
    operation and ``k_symbol``; recent-window activity; the last balance and
    the number of negative balances; standing orders per ``k_symbol``; owner
    age and gender; district demographics; card type; account age.

    Parameters
    ----------
    data : TaskData
        The PKDD'99 task.
    """

    def __init__(self, data: TaskData) -> None:
        self.data = data

    def _population(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.reset_index(drop=True).copy()
        frame[SAMPLE] = np.arange(len(frame))
        return frame

    def _trans(self, population: pd.DataFrame) -> pd.DataFrame:
        data = self.data
        return attach_samples(
            population, data.key, data.time, data.tables["trans"], "account_id", "date"
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Learn the vocabularies of the training accounts' rows."""
        population = self._population(X)
        trans = self._trans(population)
        self.trans_vocab_ = vocabularies(trans, ["type", "operation", "k_symbol"])
        orders = self.data.tables["order"]
        orders = orders[orders["account_id"].isin(X[self.data.key])]
        self.order_vocab_ = vocabularies(orders, ["k_symbol"])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the features of every sample."""
        import pandas as pd

        data = self.data
        tables = data.tables
        population = self._population(X)
        cutoff = population.set_index(SAMPLE)[data.time]

        account = population[[SAMPLE, data.key]].merge(
            tables["account"], on="account_id", how="left"
        )
        account = account.merge(tables["district"], on="district_id", how="left")
        account = account.set_index(SAMPLE)
        own = pd.DataFrame(index=account.index)
        own["account_frequency"] = account["frequency"]
        own["account_age_days"] = (cutoff - account["date"]).dt.days
        for column in [c for c in account.columns if re.fullmatch(r"A\d+", c)]:
            if column not in ("A2", "A3"):
                own[f"district_{column}"] = account[column]
        own["district_region"] = account.get("A3")

        disp = attach_samples(population, data.key, None, tables["disp"], "account_id")
        owners = disp[disp["type"].astype("string").str.upper() == "OWNER"]
        owners = owners.merge(tables["client"], on="client_id", how="left")
        owners = owners.drop_duplicates(SAMPLE).set_index(SAMPLE)
        own["n_disponents"] = disp.groupby(SAMPLE).size()
        if "gender" in owners:
            own["owner_gender"] = owners["gender"]
        if "birth_date" in owners:
            own["owner_age_years"] = (cutoff - owners["birth_date"]).dt.days / 365.25
        card = tables["card"].rename(columns={"type": "card_type"})
        cards = disp.merge(card[["disp_id", "card_type", "issued"]], on="disp_id")
        cards = cards[cards["issued"] < cards[SAMPLE].map(cutoff)]
        cards = cards.sort_values("issued").drop_duplicates(SAMPLE, keep="last")
        own["card_type"] = cards.set_index(SAMPLE)["card_type"]
        own["has_card"] = own["card_type"].notna().astype(float)

        trans = self._trans(population)
        trans["signed"] = np.where(
            trans["type"].astype("string") == "VYDAJ", -trans["amount"], trans["amount"]
        )
        moments = ["count", "sum", "mean", "std", "min", "max"]
        parts = [
            own,
            aggregate(
                trans,
                SAMPLE,
                {"amount": moments, "balance": ["mean", "std", "min", "max"]},
                "trans_",
            ),
        ]
        last = trans.sort_values(["date", "trans_id"]).drop_duplicates(
            SAMPLE, keep="last"
        )
        extra = pd.DataFrame(
            {
                "trans_last_balance": last.set_index(SAMPLE)["balance"],
                "trans_n_negative_balance": (trans["balance"] < 0)
                .groupby(trans[SAMPLE])
                .sum(),
                "trans_n_months": trans["date"]
                .dt.to_period("M")
                .groupby(trans[SAMPLE])
                .nunique(),
            }
        )
        parts.append(extra)
        encoded = one_hot(trans, self.trans_vocab_, nan_column=False)
        for column, values in self.trans_vocab_.items():
            for value in values:
                indicator = f"{column}_{value}"
                rows = encoded[encoded[indicator] == 1]
                parts.append(
                    aggregate(
                        rows,
                        SAMPLE,
                        {"amount": ["count", "sum", "mean"]},
                        f"{indicator}_",
                    )
                )
        age = (trans[SAMPLE].map(cutoff) - trans["date"]).dt.days
        for days in _WINDOWS_DAYS:
            recent = trans[age <= days]
            parts.append(
                aggregate(
                    recent,
                    SAMPLE,
                    {"signed": ["count", "sum"], "balance": ["mean", "min"]},
                    f"trans_{days}d_",
                )
            )

        orders = attach_samples(
            population, data.key, None, tables["order"], "account_id"
        )
        parts.append(
            aggregate(orders, SAMPLE, {"amount": ["count", "sum", "mean"]}, "order_")
        )
        encoded = one_hot(orders, self.order_vocab_, nan_column=False)
        indicators = [c for c in encoded.columns if c.startswith("k_symbol_")]
        for indicator in indicators:
            rows = encoded[encoded[indicator] == 1]
            parts.append(
                aggregate(rows, SAMPLE, {"amount": ["sum"]}, f"order_{indicator}_")
            )

        features = pd.concat(parts, axis=1).reindex(np.arange(len(population)))
        counts = [c for c in features.columns if c.endswith(("_COUNT", "_SUM"))]
        features[counts] = features[counts].fillna(0.0)
        features.index = X.index
        return features


def _load(options: LoadOptions) -> TaskData:
    folder = options.cache_dir / FOLDER
    if not folder.exists():
        raise DatasetUnavailableError(
            f"PKDD'99 files not found in {folder}. Export the 'financial' database "
            "of the CTU Relational Learning Repository (or download the original "
            "PKDD'99 .asc files) there; see benchmarks/README.md."
        )
    tables = {name: read_table(folder, name) for name in _TABLES}
    tables["district"] = _district(tables["district"])
    tables["client"] = _client(tables["client"])
    for table, column in (
        ("account", "date"),
        ("loan", "date"),
        ("trans", "date"),
        ("card", "issued"),
    ):
        tables[table][column] = _dates(tables[table][column])
    for table in ("trans", "order"):
        frame = tables[table]
        for column in frame.columns:
            if frame[column].dtype.kind not in "biufmM":
                frame[column] = (
                    frame[column].astype("string").str.strip().replace("", None)
                )
    # Partner bank and account numbers are identifiers, not quantities.
    tables["trans"] = tables["trans"].drop(columns=["bank", "account"], errors="ignore")
    tables["order"] = tables["order"].drop(
        columns=["bank_to", "account_to"], errors="ignore"
    )

    loan = tables.pop("loan").sort_values("loan_id").reset_index(drop=True)
    y = loan["status"].astype("string").str.strip().isin(["B", "D"]).to_numpy(int)
    X = loan[["account_id", "date", "amount", "duration", "payments"]].rename(
        columns={
            "date": "cutoff",
            "amount": "loan_amount",
            "duration": "loan_duration",
            "payments": "loan_payments",
        }
    )
    return TaskData(
        tables=tables,
        primary_keys={
            "account": "account_id",
            "card": "card_id",
            "client": "client_id",
            "disp": "disp_id",
            "district": "district_id",
            "order": "order_id",
            "trans": "trans_id",
        },
        relationships=[
            ("account", "district_id", "district", "district_id"),
            ("client", "district_id", "district", "district_id"),
            ("disp", "client_id", "client", "client_id"),
            ("disp", "account_id", "account", "account_id"),
            ("card", "disp_id", "disp", "disp_id"),
            ("order", "account_id", "account", "account_id"),
            ("trans", "account_id", "account", "account_id"),
        ],
        time_columns={"trans": "date", "card": "issued"},
        X=X,
        y=y,
        entity="account",
        key="account_id",
        time="cutoff",
        manual=Pkdd99ManualFeatures,
        manual_reference=REFERENCE,
        notes=list(NOTES),
    )


TASKS = [
    TaskSpec(
        dataset="pkdd99",
        task="loan_default",
        display_name="PKDD'99 Financial (Berka)",
        source="CTU Prague Relational Learning Repository, PKDD'99 Discovery Challenge",
        url="https://relational.fel.cvut.cz/dataset/Financial",
        license="Released for research with the PKDD'99 Discovery Challenge; "
        "see the repository page",
        metric="roc_auc",
        task_type="binary",
        split="kfold",
        load=_load,
        description="8 tables, 682 loans; bad loan = status B or D",
    )
]
