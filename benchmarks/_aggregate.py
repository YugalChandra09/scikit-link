"""Small pandas helpers for the hand-written flattening recipes.

They follow the style of public Kaggle kernels: one-hot indicators of
categories, then ``groupby().agg()`` per child table. Vocabularies are always
passed in, because they are learned in ``fit`` from training rows only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "SAMPLE",
    "aggregate",
    "attach_samples",
    "categorical_columns",
    "one_hot",
    "top_categories",
    "vocabularies",
]

#: Column that numbers the rows of the population inside the recipes.
SAMPLE = "__sample__"


def categorical_columns(frame: pd.DataFrame, skip: Sequence[str] = ()) -> list[str]:
    """Columns that are neither numeric, boolean nor datetime.

    Parameters
    ----------
    frame : DataFrame
        Any table.
    skip : sequence of str
        Columns to leave out, such as keys.

    Returns
    -------
    columns : list of str
    """
    import pandas as pd

    return [
        column
        for column in frame.columns
        if column not in skip
        and not pd.api.types.is_numeric_dtype(frame[column])
        and not pd.api.types.is_bool_dtype(frame[column])
        and not pd.api.types.is_datetime64_any_dtype(frame[column])
        and not pd.api.types.is_timedelta64_dtype(frame[column])
    ]


def top_categories(values: pd.Series, max_categories: int | None = None) -> list[Any]:
    """Most frequent non-missing values, most frequent first.

    Parameters
    ----------
    values : Series
        Values seen in the training rows.
    max_categories : int or None
        Keep at most this many.

    Returns
    -------
    categories : list
    """
    counts = values.dropna().value_counts(sort=False)
    order = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    kept = [value for value, _ in order]
    return kept if max_categories is None else kept[:max_categories]


def vocabularies(
    frame: pd.DataFrame, columns: Sequence[str], max_categories: int | None = None
) -> dict[str, list[Any]]:
    """:func:`top_categories` of several columns."""
    return {c: top_categories(frame[c], max_categories) for c in columns}


def one_hot(
    frame: pd.DataFrame,
    vocab: Mapping[str, Sequence[Any]],
    *,
    nan_column: bool = True,
) -> pd.DataFrame:
    """Replace categorical columns by 0/1 indicator columns.

    Values outside the vocabulary get zeros everywhere, as with an encoder
    fitted on the training rows.

    Parameters
    ----------
    frame : DataFrame
        Rows of a child table.
    vocab : mapping of column to categories
        Learned vocabularies.
    nan_column : bool, default=True
        Add a ``<column>_nan`` indicator, like ``pd.get_dummies(dummy_na=True)``.

    Returns
    -------
    frame : DataFrame
        ``frame`` without the encoded columns, plus ``<column>_<value>``
        indicators.
    """
    import pandas as pd

    pieces: dict[str, np.ndarray] = {}
    for column, categories in vocab.items():
        values = frame[column]
        for category in categories:
            hits = (values == category).to_numpy(dtype=bool, na_value=False)
            pieces[f"{column}_{category}"] = hits.astype(np.float32)
        if nan_column:
            pieces[f"{column}_nan"] = values.isna().to_numpy(dtype=np.float32)
    rest = frame.drop(columns=list(vocab))
    return pd.concat([rest, pd.DataFrame(pieces, index=frame.index)], axis=1)


def aggregate(
    frame: pd.DataFrame,
    by: str,
    spec: Mapping[str, Sequence[str]],
    prefix: str,
) -> pd.DataFrame:
    """Group rows and apply named aggregations, kernel style.

    Parameters
    ----------
    frame : DataFrame
        Rows to aggregate.
    by : str
        Grouping column (an entity key or :data:`SAMPLE`).
    spec : mapping of column to list of str
        Pandas aggregation names (``"min"``, ``"mean"``, ``"var"``, ...) per
        column. Columns missing from ``frame`` are skipped.
    prefix : str
        Prefix of the output names: ``<prefix><COLUMN>_<AGG>`` in upper case.

    Returns
    -------
    features : DataFrame
        Indexed by the values of ``by``.
    """
    named = {
        f"{prefix}{column}_{func}".upper(): (column, func)
        for column, funcs in spec.items()
        if column in frame.columns
        for func in funcs
    }
    return frame.groupby(by, sort=False).agg(**named)


def attach_samples(
    population: pd.DataFrame,
    key: str,
    time: str | None,
    child: pd.DataFrame,
    child_key: str,
    child_time: str | None = None,
) -> pd.DataFrame:
    """Rows of a child table that each sample may see, tagged with :data:`SAMPLE`.

    In static mode (``time`` is None) every child row of the sample's entity is
    kept. Otherwise only the rows strictly before the sample's cutoff are kept,
    as with :class:`sklink.feature_extraction.RelationalFeaturizer` in temporal
    mode.

    Parameters
    ----------
    population : DataFrame
        Must contain ``SAMPLE``, ``key`` and, in temporal mode, ``time``.
    key, time : str
        Key and cutoff columns of the population.
    child : DataFrame
        Child table.
    child_key : str
        Column of ``child`` that refers to ``key``.
    child_time : str or None
        Time column of ``child``; required in temporal mode.

    Returns
    -------
    rows : DataFrame
        One row per (sample, visible child row).
    """
    cutoff = "__cutoff__"
    columns = [SAMPLE, key] if time is None else [SAMPLE, key, time]
    left = population[columns].rename(columns={key: child_key, time: cutoff})
    rows = left.merge(child, on=child_key, how="inner")
    if time is None:
        return rows
    if child_time is None:
        raise ValueError("Temporal mode needs the time column of the child table.")
    return rows[rows[child_time] < rows[cutoff]].drop(columns=cutoff)
