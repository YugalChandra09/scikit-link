"""Conversion of user tables into the canonical in-memory column store.

Every table is stored as a mapping of column name to :class:`ColumnData`, a set of
NumPy arrays with an explicit missing-value mask. pandas, Polars and PyArrow are
read through narwhals, so none of them is imported unless the user passes one.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink.exceptions import SchemaError

__all__ = ["ColumnData", "RawColumn", "encode_column", "read_table"]

_NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class RawColumn:
    """A column as read from the user's table, before semantic encoding."""

    values: np.ndarray
    missing: np.ndarray
    hint: str  # "numeric", "boolean", "datetime", "categorical", "object"
    timezone: str | None = None


@dataclass(frozen=True, eq=False)
class ColumnData:
    """Canonical storage of one column.

    ``values`` depends on ``semantic_type``:

    - ``numeric`` and ``boolean``: ``float64`` with ``NaN`` where missing.
    - ``datetime``: ``int64`` nanoseconds since the epoch (UTC), ``0`` where missing.
    - ``categorical``: ``int64`` codes into ``categories`` (sorted labels),
      ``-1`` where missing.
    - ``id`` and ``text``: normalized raw values (``int64``, ``float64`` or ``str``).
    """

    name: str
    semantic_type: str
    values: np.ndarray
    missing: np.ndarray
    physical_type: str
    categories: np.ndarray | None = None
    timezone: str | None = None

    @property
    def has_missing(self) -> bool:
        """Whether any value is missing."""
        return bool(self.missing.any())

    def as_float(self) -> npt.NDArray[np.float64]:
        """Values as ``float64`` with ``NaN`` for missing.

        Categorical columns return their codes; datetimes return seconds since
        the epoch.
        """
        if self.semantic_type in {"numeric", "boolean"}:
            return self.values
        if self.semantic_type == "datetime":
            out = self.values.astype(np.float64) / _NS_PER_SECOND
        elif self.semantic_type == "categorical":
            out = self.values.astype(np.float64)
        else:
            raise SchemaError(
                f"Column {self.name!r} ({self.semantic_type}) has no numeric view."
            )
        out[self.missing] = np.nan
        return out

    def take(self, index: np.ndarray) -> "ColumnData":
        """Return the column with rows reordered by ``index``."""
        return ColumnData(
            self.name,
            self.semantic_type,
            self.values[index],
            self.missing[index],
            self.physical_type,
            self.categories,
            self.timezone,
        )

    @property
    def nbytes(self) -> int:
        """Memory used by the arrays."""
        total = self.values.nbytes + self.missing.nbytes
        if self.categories is not None:
            total += self.categories.nbytes
        return int(total)


# --------------------------------------------------------------------------- read
def _read_parquet(path: str | os.PathLike[str]) -> dict[str, RawColumn]:
    import duckdb

    relation = duckdb.read_parquet(str(Path(path)))
    arrays = relation.fetchnumpy()
    # DuckDB returns masked arrays for columns with nulls; np.asarray would drop
    # the mask and turn every null into an arbitrary value.
    return {
        name: _raw_from_array(
            name, arr if isinstance(arr, np.ma.MaskedArray) else np.asarray(arr)
        )
        for name, arr in arrays.items()
    }


def _raw_from_array(name: str, array: Any) -> RawColumn:
    if isinstance(array, np.ma.MaskedArray):
        missing = np.ma.getmaskarray(array).copy()
        values = array.filled(array.fill_value if array.dtype.kind != "O" else None)
        values = np.asarray(array.data)
    else:
        values = np.asarray(array)
        missing = np.zeros(values.shape[0] if values.ndim else 0, dtype=bool)
    if values.ndim != 1:
        raise SchemaError(
            f"Column {name!r} must be one-dimensional, got shape {values.shape}."
        )
    kind = values.dtype.kind
    if kind == "f":
        missing = missing | np.isnan(values)
        return RawColumn(values, missing, "numeric")
    if kind in "iu":
        return RawColumn(values, missing, "numeric")
    if kind == "b":
        return RawColumn(values, missing, "boolean")
    if kind == "M":
        missing = missing | np.isnat(values)
        return RawColumn(values, missing, "datetime")
    if kind in "US":
        return RawColumn(values.astype(str).astype(object), missing, "categorical")
    if kind == "O":
        missing = missing | np.array([_is_null(v) for v in values], dtype=bool)
        return RawColumn(values, missing, "object")
    raise SchemaError(f"Column {name!r} has unsupported dtype {values.dtype}.")


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)  # NaN, NaT, pandas.NA raise or are not equal
    except (TypeError, ValueError):
        return True


def _read_frame(table: Any, name: str) -> dict[str, RawColumn]:
    import narwhals as nw

    try:
        frame = nw.from_native(table, eager_only=True)
    except TypeError:
        raise TypeError(
            f"Table {name!r} has unsupported type {type(table).__name__}. Pass a "
            "pandas, Polars or PyArrow table, a mapping of column name to array, "
            "or the path of a Parquet file."
        ) from None
    columns: dict[str, RawColumn] = {}
    for column, series in zip(frame.columns, frame.iter_columns(), strict=True):
        dtype = series.dtype
        missing = np.asarray(series.is_null().to_numpy(), dtype=bool)
        values = series.to_numpy()
        timezone = None
        if dtype == nw.Datetime:
            timezone = getattr(dtype, "time_zone", None)
            if timezone is not None:
                series = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
                values = series.to_numpy()
            values = np.asarray(values).astype("datetime64[ns]")
            columns[column] = RawColumn(
                values, missing | np.isnat(values), "datetime", timezone
            )
            continue
        if dtype == nw.Date:
            values = np.asarray(values).astype("datetime64[ns]")
            columns[column] = RawColumn(values, missing | np.isnat(values), "datetime")
            continue
        if dtype in (nw.String, nw.Categorical, nw.Enum):
            columns[column] = RawColumn(
                np.asarray(values, dtype=object), missing, "categorical"
            )
            continue
        if dtype == nw.Boolean:
            out = np.zeros(len(missing), dtype=bool)
            present = ~missing
            out[present] = np.asarray(values, dtype=object)[present].astype(bool)
            columns[column] = RawColumn(out, missing, "boolean")
            continue
        raw = _raw_from_array(column, values)
        columns[column] = RawColumn(raw.values, raw.missing | missing, raw.hint)
    return columns


def read_table(table: Any, name: str) -> dict[str, RawColumn]:
    """Read any supported table into raw NumPy columns."""
    if isinstance(table, str | os.PathLike):
        return _read_parquet(table)
    if isinstance(table, Mapping):
        columns = {str(k): _raw_from_array(str(k), v) for k, v in table.items()}
    else:
        columns = _read_frame(table, name)
    lengths = {len(c.values) for c in columns.values()}
    if len(lengths) > 1:
        raise SchemaError(f"Columns of table {name!r} have different lengths.")
    if not columns:
        raise SchemaError(f"Table {name!r} has no columns.")
    return columns


# ------------------------------------------------------------------------- encode
def _object_kind(name: str, values: np.ndarray, missing: np.ndarray) -> str:
    present = values[~missing]
    if present.size == 0:
        return "categorical"
    kinds = set()
    for value in present:
        if isinstance(value, bool | np.bool_):
            kinds.add("boolean")
        elif isinstance(value, int | float | np.integer | np.floating):
            kinds.add("numeric")
        elif isinstance(value, str):
            kinds.add("categorical")
        else:
            kinds.add(type(value).__name__)
        if len(kinds) > 1:
            break
    if len(kinds) != 1:
        raise SchemaError(
            f"Column {name!r} mixes values of different types ({sorted(kinds)}). "
            "Convert it to a single type before building the Database."
        )
    return kinds.pop()


def normalize_key_values(name: str, raw: RawColumn) -> np.ndarray:
    """Return key values as ``int64``, ``float64`` or ``str`` with nulls filled."""
    values, missing = raw.values, raw.missing
    hint = raw.hint if raw.hint != "object" else _object_kind(name, values, missing)
    if hint == "numeric":
        numbers = np.asarray(values[~missing] if values.dtype.kind == "O" else values)
        numbers = numbers.astype(np.float64) if numbers.dtype.kind == "O" else numbers
        full = np.zeros(
            len(values), dtype=np.float64 if numbers.dtype.kind == "f" else np.int64
        )
        if values.dtype.kind == "O":
            full[~missing] = numbers
        else:
            full = np.where(missing, 0, values).astype(full.dtype)
        present = full[~missing]
        integral = np.all(np.mod(present, 1) == 0) and np.all(np.abs(present) < 2**53)
        if full.dtype.kind == "f" and integral:
            full = full.astype(np.int64)
        return full
    if hint == "categorical":
        out = np.where(missing, "", values).astype(str)
        return out
    if hint == "boolean":
        return np.where(missing, False, values).astype(np.int64)
    if hint == "datetime":
        return np.where(missing, 0, values.astype("datetime64[ns]").view(np.int64))
    raise SchemaError(f"Key column {name!r} has unsupported values ({hint}).")


def encode_column(name: str, raw: RawColumn, semantic_type: str | None) -> ColumnData:
    """Encode a raw column with its semantic type (inferred when ``None``)."""
    values, missing = raw.values, raw.missing
    hint = raw.hint
    physical = str(values.dtype) if hint != "categorical" else "string"
    if hint == "object":
        hint = _object_kind(name, values, missing)
        # NumPy needs object arrays for nullable values; name the type the
        # values have, as Arrow-backed inputs of the same data do.
        if hint == "boolean":
            physical = "bool"
        elif hint == "categorical":
            physical = "string"
        elif hint == "numeric":
            present = values[~missing].tolist()
            integral = all(isinstance(v, int | np.integer) for v in present)
            physical = "int64" if integral and not missing.any() else "float64"
    target = semantic_type or hint
    if target == "id":
        keys = normalize_key_values(name, raw)
        return ColumnData(name, "id", keys, missing, str(keys.dtype))
    if target == "text":
        return ColumnData(
            name, "text", np.asarray(values, dtype=object), missing, physical
        )
    if target in {"numeric", "boolean"}:
        if hint not in {"numeric", "boolean"}:
            raise SchemaError(
                f"Column {name!r} holds {hint} values and cannot be {target}."
            )
        out = np.full(len(values), np.nan, dtype=np.float64)
        present = ~missing
        out[present] = np.asarray(values[present], dtype=np.float64)
        return ColumnData(name, target, out, missing, physical)
    if target == "datetime":
        if hint != "datetime":
            raise SchemaError(
                f"Column {name!r} holds {hint} values and cannot be datetime."
            )
        ns = values.astype("datetime64[ns]").view(np.int64).copy()
        ns[missing] = 0
        return ColumnData(name, "datetime", ns, missing, physical, None, raw.timezone)
    if target == "categorical":
        present = ~missing
        labels = values[present]
        if hint == "numeric" and labels.dtype.kind == "O":
            labels = labels.astype(np.float64)
        if hint == "boolean":
            labels = labels.astype(bool)
        if labels.dtype.kind == "f" and np.all(np.mod(labels, 1) == 0):
            labels = labels.astype(np.int64)
        categories, inverse = np.unique(labels, return_inverse=True)
        codes = np.full(len(values), -1, dtype=np.int64)
        codes[present] = inverse
        if categories.dtype.kind == "U":
            categories = categories.astype(object)
        return ColumnData(name, "categorical", codes, missing, physical, categories)
    raise SchemaError(f"Unknown semantic type {target!r} for column {name!r}.")
