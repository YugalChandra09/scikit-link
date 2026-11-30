"""Conversion of user tables into the canonical in-memory column store.

Every table is stored as a mapping of column name to :class:`ColumnData`, a set of
NumPy arrays with an explicit missing-value mask. pandas, Polars and PyArrow are
read through narwhals, so none of them is imported unless the user passes one.
"""

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink.exceptions import SchemaError
from sklink.utils._dates import to_nanoseconds

__all__ = ["ColumnData", "RawColumn", "encode_column", "read_table"]


@dataclass(frozen=True)
class RawColumn:
    """A column as read from the user's table, before semantic encoding."""

    values: np.ndarray
    missing: np.ndarray
    hint: str  # "numeric", "boolean", "datetime", "categorical", "object"
    timezone: str | None = None
    #: The values are known categories, so they are never read as free text:
    #: a categorical input type (pandas ``Categorical``, Polars ``Categorical``
    #: or ``Enum``, Arrow dictionaries, also in Parquet files) or a column
    #: stored as categorical that is read again.
    declared_categorical: bool = False
    # A Python sequence can mix integer and floating scalars. NumPy promotes
    # those to a common dtype before we know whether this column is a key.
    key_input: list[Any] | tuple[Any, ...] | None = None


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

    def __post_init__(self) -> None:
        # A database is immutable and its arrays are shared with every model,
        # session and cache entry: store read-only views, which leave the
        # caller's own arrays writable.
        for field in ("values", "missing", "categories"):
            array = getattr(self, field)
            if array is not None and array.flags.writeable:
                view = array.view()
                view.flags.writeable = False
                object.__setattr__(self, field, view)
        missing = self.missing
        if missing.ndim == 1 and missing.strides != (0,) and not missing.any():
            # A column without missing values stores no mask: a read-only
            # view of one ``False`` reads the same and takes no memory.
            object.__setattr__(
                self, "missing", np.broadcast_to(np.False_, missing.shape)
            )

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Unpickled arrays are writable again.
        self.__dict__.update(state)
        self.__post_init__()

    @property
    def has_missing(self) -> bool:
        """Whether any value is missing."""
        return bool(self.missing.any())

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
class _LazyColumns(Mapping[str, RawColumn]):
    """Columns of a table, each read when it is first asked for.

    A table is encoded one column at a time, so that the raw copy of only one
    column (or of a small group, see :class:`_ParquetColumns`) is held at
    once, never that of the whole table. Each access reads the column again:
    ask for it once.
    """

    def __init__(self, names: list[str], read: Any) -> None:
        self._names = names
        self._read = read

    def __getitem__(self, name: str) -> RawColumn:
        if name not in self._names:
            raise KeyError(name)
        return self._read(name)  # type: ignore[no-any-return]

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


# Raw bytes per group of Parquet columns read together: one scan per column is
# slow on wide files, one for the whole file is the memory this reading saves.
_PARQUET_GROUP_BYTES = 64 * 2**20
# Bytes per value of a column read as Python objects (strings and the like):
# the pointer and the object.
_OBJECT_VALUE_BYTES = 64


class _ParquetColumns(_LazyColumns):
    """Columns of a Parquet file, read in groups as they are asked for.

    Every read goes through a private DuckDB connection that keeps the order
    of the rows, so that columns read by separate scans stay aligned, and
    checks that the file did not change in between.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        import duckdb

        self._file = str(Path(path))
        self._stat = _file_state(self._file)
        self._connection = duckdb.connect(config={"preserve_insertion_order": True})
        relation = self._connection.read_parquet(self._file)
        names = list(relation.columns)
        self._n_rows = int(relation.shape[0])
        # At most 8 bytes per fixed-width value, more for Python objects.
        self._value_bytes = {
            name: 8
            if str(kind).split("(")[0] in _FIXED_WIDTH_TYPES
            else _OBJECT_VALUE_BYTES
            for name, kind in zip(names, relation.types, strict=True)
        }
        self._declared = _dictionary_columns(self._file)
        self._pending: dict[str, RawColumn] = {}
        self._unread = list(names)
        super().__init__(names, self._take)

    def _take(self, name: str) -> RawColumn:
        if name in self._pending:
            return self._pending.pop(name)
        if name not in self._unread:
            self._unread.append(name)  # asked again: read it again
        start = self._unread.index(name)
        group: list[str] = []
        used = 0
        for column in self._unread[start:]:
            used += self._value_bytes[column] * self._n_rows
            if group and used > _PARQUET_GROUP_BYTES:
                break
            group.append(column)
        del self._unread[start : start + len(group)]
        quoted = ", ".join('"' + c.replace('"', '""') + '"' for c in group)
        arrays = self._connection.read_parquet(self._file).project(quoted).fetchnumpy()
        if _file_state(self._file) != self._stat or any(
            len(arrays[c]) != self._n_rows for c in group
        ):
            raise SchemaError(f"Parquet file {self._file!r} changed while it was read.")
        for column in group:
            array = arrays.pop(column)
            # DuckDB returns masked arrays for columns with nulls; np.asarray
            # would drop the mask and turn every null into an arbitrary value.
            raw = _raw_from_array(
                column,
                array if isinstance(array, np.ma.MaskedArray) else np.asarray(array),
            )
            if column in self._declared:
                raw = replace(raw, declared_categorical=True)
            self._pending[column] = raw
        return self._pending.pop(name)


def _dictionary_columns(file: str) -> frozenset[str]:
    """Columns that the Arrow schema of a Parquet file stores as categories.

    pandas ``Categorical`` and Polars ``Categorical`` or ``Enum`` columns are
    written as Arrow dictionaries; DuckDB reads them as plain strings, so the
    schema is read with PyArrow when it is installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return frozenset()
    try:
        schema = pq.read_schema(file)
    except (OSError, pa.ArrowException):
        return frozenset()
    return frozenset(f.name for f in schema if pa.types.is_dictionary(f.type))


# DuckDB types read as fixed-width NumPy arrays; any other (strings, lists,
# blobs) as an object array.
_FIXED_WIDTH_TYPES = frozenset(
    {
        "BOOLEAN", "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT",
        "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DATE",
        "TIMESTAMP", "TIMESTAMP_NS", "TIMESTAMP_MS", "TIMESTAMP_S",
        "TIMESTAMP WITH TIME ZONE", "DECIMAL",
    }
)  # fmt: skip


def _file_state(file: str) -> tuple[int, int]:
    stat = Path(file).stat()
    return stat.st_size, stat.st_mtime_ns


def _read_parquet(path: str | os.PathLike[str]) -> Mapping[str, RawColumn]:
    return _ParquetColumns(path)


def _raw_from_array(name: str, array: Any) -> RawColumn:
    if isinstance(array, np.ma.MaskedArray):
        missing = np.ma.getmaskarray(array).copy()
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
        return RawColumn(
            values,
            missing,
            "numeric",
            key_input=array if isinstance(array, list | tuple) else None,
        )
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
    return dict(_frame_columns(table, name))


def _frame_columns(table: Any, name: str) -> Mapping[str, RawColumn]:
    import narwhals as nw

    try:
        frame = nw.from_native(table, eager_only=True)
    except TypeError:
        raise TypeError(
            f"Table {name!r} has unsupported type {type(table).__name__}. Pass a "
            "pandas, Polars or PyArrow table, a mapping of column name to array, "
            "or the path of a Parquet file."
        ) from None
    return _LazyColumns(
        list(frame.columns),
        lambda column: _frame_column(nw, column, frame.get_column(column)),
    )


def _frame_column(nw: Any, column: str, series: Any) -> RawColumn:
    """One column of a narwhals frame as a raw column."""
    dtype = series.dtype
    missing = np.asarray(series.is_null().to_numpy(), dtype=bool)
    values = series.to_numpy()
    timezone = None
    if dtype == nw.Datetime:
        timezone = getattr(dtype, "time_zone", None)
        if timezone is not None:
            series = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
            values = series.to_numpy()
        # Keep the unit of the input: it is the physical type Database.table
        # gives back. Encoding converts to nanoseconds.
        values = np.asarray(values)
        if values.dtype.kind != "M":
            values = values.astype("datetime64[ns]")
        return RawColumn(values, missing | np.isnat(values), "datetime", timezone)
    if dtype == nw.Date:
        values = np.asarray(values)
        if values.dtype.kind != "M":
            values = values.astype("datetime64[D]")
        return RawColumn(values, missing | np.isnat(values), "datetime")
    if dtype.is_integer() and missing.any():
        # to_numpy turns nullable integers into floats; keep their type.
        values = series.fill_null(0).to_numpy()
        return RawColumn(np.asarray(values), missing, "numeric")
    if dtype in (nw.String, nw.Categorical, nw.Enum):
        declared = dtype in (nw.Categorical, nw.Enum)
        return RawColumn(
            np.asarray(values, dtype=object), missing, "categorical", None, declared
        )
    if dtype == nw.Boolean:
        out = np.zeros(len(missing), dtype=bool)
        present = ~missing
        out[present] = np.asarray(values, dtype=object)[present].astype(bool)
        return RawColumn(out, missing, "boolean")
    raw = _raw_from_array(column, values)
    return replace(raw, missing=raw.missing | missing)


def read_table(table: Any, name: str) -> Mapping[str, RawColumn]:
    """Read any supported table into raw NumPy columns.

    The columns of a Parquet file or a data frame are read as they are asked
    for (see :class:`_LazyColumns`).
    """
    if isinstance(table, str | os.PathLike):
        columns: Mapping[str, RawColumn] = _read_parquet(table)
    elif isinstance(table, Mapping):
        columns = {
            str(k): v if isinstance(v, RawColumn) else _raw_from_array(str(k), v)
            for k, v in table.items()
        }
        lengths = {len(c.values) for c in columns.values()}
        if len(lengths) > 1:
            raise SchemaError(f"Columns of table {name!r} have different lengths.")
    else:
        # Parquet files and data frames hold columns of one length.
        columns = _frame_columns(table, name)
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


# Free text: strings that are long on average and nearly all distinct, such as
# reviews, descriptions or messages. As categories they would each name about
# one row, so they would only add slow features that cannot generalize.
# The thresholds sit far from labels (short or repeated) and from text (long
# and nearly always distinct), so that tables of other sizes or later
# snapshots of the same data infer the same type.
# A floor on the distinct values keeps the labels of small tables, such as
# a few shipping methods that many orders reach, categorical.
_TEXT_SAMPLE = 1000
_TEXT_MIN_LENGTH = 30
_TEXT_MIN_DISTINCT = 0.9
_TEXT_MIN_VALUES = 100


def _is_free_text(values: np.ndarray, missing: np.ndarray) -> bool:
    """Whether present string values read as free text rather than categories.

    Free text averages ``_TEXT_MIN_LENGTH`` characters or more and has at
    least ``_TEXT_MIN_VALUES`` distinct values, ``_TEXT_MIN_DISTINCT`` of the
    present ones.

    The mean length comes from an evenly spaced sample, so that short labels
    cost little; only long values are counted in full.
    """
    present = np.flatnonzero(~missing)
    if len(present) < _TEXT_MIN_VALUES:
        return False
    at = np.linspace(0, len(present) - 1, min(len(present), _TEXT_SAMPLE))
    sample = values[present[at.astype(np.int64)]]
    if np.mean([len(value) for value in sample]) < _TEXT_MIN_LENGTH:
        return False
    distinct = len(set(values[present].tolist()))
    return distinct >= max(_TEXT_MIN_VALUES, _TEXT_MIN_DISTINCT * len(present))


def _datetime_ns(name: str, values: np.ndarray) -> npt.NDArray[np.int64]:
    """Datetimes as ``int64`` nanoseconds, or a ``SchemaError`` out of range."""
    try:
        return to_nanoseconds(values).view(np.int64)
    except OverflowError:
        raise SchemaError(
            f"Column {name!r} holds datetimes outside the nanosecond range "
            "(years 1678 to 2261) that scikit-link stores. Replace far-future "
            "or far-past sentinel dates with missing values."
        ) from None


def _object_key_numbers(name: str, present: np.ndarray) -> np.ndarray:
    """Choose an exact numeric representation for the nonmissing object scalars."""
    range_error = f"Key column {name!r} has an integer outside int64. Use string keys."
    if all(isinstance(v, int | np.integer) for v in present):
        try:
            return present.astype(np.int64)
        except OverflowError:
            raise SchemaError(range_error) from None

    needs_integer = False
    for value in present:
        if isinstance(value, int | np.integer):
            integer = int(value)
            if not -(2**63) <= integer < 2**63:
                raise SchemaError(range_error)
            if integer != float(integer):
                needs_integer = True
        elif isinstance(value, np.longdouble) and float(value) != value:
            needs_integer = True
    if needs_integer:
        for value in present:
            if isinstance(value, float | np.floating) and not (
                -(2**63) <= value < 2**63 and int(value) == value
            ):
                raise SchemaError(
                    f"Key column {name!r} mixes integers and floats that cannot "
                    "share an exact numeric representation. Use string keys."
                )
        return present.astype(np.int64)
    return present.astype(np.float64)


def normalize_key_values(name: str, raw: RawColumn) -> np.ndarray:
    """Return key values as ``int64``, ``float64`` or ``str`` with nulls filled."""
    values, missing = raw.values, raw.missing
    if raw.key_input is not None:
        values = np.asarray(raw.key_input, dtype=object)
    hint = raw.hint if raw.hint != "object" else _object_kind(name, values, missing)
    if hint == "numeric":
        if values.dtype.kind == "O":
            numbers = _object_key_numbers(name, values[~missing])
            full = np.zeros(len(values), dtype=numbers.dtype)
            full[~missing] = numbers
        else:
            full = np.where(missing, 0, values)
        if full.dtype.kind in "iu":
            if full.dtype.kind == "u" and int(full.max(initial=0)) >= 2**63:
                raise SchemaError(
                    f"Key column {name!r} has an integer outside int64. "
                    "Use string keys."
                )
            return full.astype(np.int64, copy=False)
        full = full.astype(np.float64, copy=False)
        present = full[~missing]
        if np.all(np.abs(present) < 2**53) and np.all(np.mod(present, 1) == 0):
            return full.astype(np.int64)
        return full
    if hint == "categorical":
        out = np.where(missing, "", values).astype(str)
        return out
    if hint == "boolean":
        return np.where(missing, False, values).astype(np.int64)
    if hint == "datetime":
        return np.where(missing, 0, _datetime_ns(name, values))
    raise SchemaError(f"Key column {name!r} has unsupported values ({hint}).")


_EXACT_FLOAT_LIMIT = 2**53


def _check_exact_in_float(name: str, values: np.ndarray, table: str | None) -> None:
    """Refuse integers that ``float64`` would round, unless declared numeric."""
    if values.dtype.kind in "iu":
        if values.dtype.itemsize < 8 or values.size == 0:
            return
        # Integer comparisons: through float64, 2**53 + 1 would pass.
        too_large = bool(np.any(values > _EXACT_FLOAT_LIMIT))
        if values.dtype.kind == "i":
            too_large |= bool(np.any(values < -_EXACT_FLOAT_LIMIT))
    elif values.dtype.kind == "O":
        too_large = any(
            isinstance(v, int | np.integer)
            and not isinstance(v, bool | np.bool_)
            and abs(int(v)) > _EXACT_FLOAT_LIMIT
            for v in values.tolist()
        )
    else:
        return
    if too_large:
        where = f"{table}.{name}" if table is not None else repr(name)
        raise SchemaError(
            f"Column {where} holds integers beyond 2**53 in absolute value, which "
            "float64 cannot represent exactly. Declare it 'id' or 'categorical' "
            "in column_types to keep the values exact, or 'numeric' to accept "
            "float64 rounding."
        )


def encode_column(
    name: str, raw: RawColumn, semantic_type: str | None, table: str | None = None
) -> ColumnData:
    """Encode a raw column with its semantic type (inferred when ``None``).

    ``table`` only names the column in error messages.
    """
    values, missing = raw.values, raw.missing
    hint = raw.hint
    physical = str(values.dtype) if hint != "categorical" else "string"
    if hint == "categorical" and values.dtype.kind == "O":
        # Categorical frame columns (pandas Categorical) may hold numbers or
        # booleans: keep them as such, so that labels and outputs keep the type.
        kind = _object_kind(name, values, missing)
        if kind in {"numeric", "boolean"}:
            present = values[~missing]
            dtype = bool if kind == "boolean" else np.float64
            converted = np.zeros(len(values), dtype=dtype)
            converted[~missing] = np.asarray(present.tolist(), dtype=dtype)
            if kind == "numeric" and np.all(np.mod(converted[~missing], 1) == 0):
                converted = converted.astype(np.int64)
            values = converted
            physical = str(values.dtype)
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
            physical = "int64" if integral else "float64"
    target = semantic_type or hint
    if (
        semantic_type is None
        and target == "categorical"
        and not raw.declared_categorical
        and values.dtype.kind == "O"
        and _is_free_text(values, missing)
    ):
        target = "text"
    if target == "id":
        keys = normalize_key_values(name, raw)
        return ColumnData(name, "id", keys, missing, str(keys.dtype))
    if target == "text":
        text = np.asarray(values, dtype=object)
        if missing.any():
            # One marker for missing values, whatever the input used (NA, NaN).
            text = text.copy()
            text[missing] = None
        return ColumnData(name, "text", text, missing, physical)
    if target in {"numeric", "boolean"}:
        if hint not in {"numeric", "boolean"}:
            raise SchemaError(
                f"Column {name!r} holds {hint} values and cannot be {target}."
            )
        present = ~missing
        if semantic_type is None and target == "numeric":
            _check_exact_in_float(name, values[present], table)
        out = np.full(len(values), np.nan, dtype=np.float64)
        out[present] = np.asarray(values[present], dtype=np.float64)
        return ColumnData(name, target, out, missing, physical)
    if target == "datetime":
        if hint != "datetime":
            raise SchemaError(
                f"Column {name!r} holds {hint} values and cannot be datetime."
            )
        ns = _datetime_ns(name, values).copy()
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


# ------------------------------------------------------------------------- decode
def _physical_dtype(data: ColumnData) -> np.dtype[Any] | None:
    """NumPy dtype the column had when it was read, ``None`` for strings."""
    if data.physical_type == "string":
        return None
    try:
        return np.dtype(data.physical_type)
    except TypeError:
        return None


def physical_values(data: ColumnData) -> np.ndarray:
    """Return the values of a column in the type they had when read.

    The result is always a new array, never a view into the storage. Values at
    missing positions are placeholders; ``data.missing`` tells which they are.
    Strings come back as an ``object`` array, except normalized ``str`` keys,
    which keep their fixed-width ``<U`` dtype.
    """
    values, missing = data.values, data.missing
    physical = _physical_dtype(data)
    if data.semantic_type in {"numeric", "boolean"}:
        fallback = np.dtype(np.float64 if data.semantic_type == "numeric" else bool)
        dtype = (
            physical if physical is not None and physical.kind in "biuf" else fallback
        )
        out = np.zeros(len(values), dtype=dtype)
        present = ~missing
        if dtype.kind == "b":
            out[present] = values[present] != 0
        else:
            out[present] = values[present]
        return out
    if data.semantic_type == "datetime":
        ns = values.view("datetime64[ns]")
        if physical is not None and physical.kind == "M":
            return ns.astype(physical)
        return ns.copy()
    if data.semantic_type == "categorical":
        categories = data.categories
        assert categories is not None
        if categories.size:
            labels = categories[np.where(missing, 0, values)]
        else:
            labels = np.full(len(values), None, dtype=object)
        if physical is None or physical.kind not in "biufM" or not categories.size:
            return labels.astype(object)
        return labels.astype(physical)
    if data.semantic_type == "id":
        return values.copy()
    return np.array(values, dtype=object)


def decode_column(data: ColumnData) -> np.ndarray:
    """Return a column as one NumPy array with its missing values filled.

    Floats hold ``NaN`` and datetimes ``NaT`` where missing. Numeric columns
    whose integer or boolean type cannot hold a missing value become
    ``float64`` with ``NaN``; other columns with missing values become
    ``object`` arrays with ``None``. The result is a new array.
    """
    out = physical_values(data)
    missing = data.missing
    if not missing.any():
        return out
    if out.dtype.kind == "f":
        out[missing] = np.nan
        return out
    if out.dtype.kind == "M":
        out[missing] = np.array("NaT", dtype=out.dtype)
        return out
    if data.semantic_type == "numeric":
        values = data.values.copy()
        values[missing] = np.nan
        return values
    filled = out.astype(object)
    filled[missing] = None
    return filled


def _is_string(data: ColumnData, values: np.ndarray) -> bool:
    return values.dtype.kind == "U" or (
        values.dtype.kind == "O" and data.physical_type == "string"
    )


def _to_pandas(columns: Mapping[str, ColumnData]) -> Any:
    import pandas as pd

    frame = pd.DataFrame({name: decode_column(data) for name, data in columns.items()})
    for name, data in columns.items():
        if data.timezone is not None:
            frame[name] = frame[name].dt.tz_localize("UTC").dt.tz_convert(data.timezone)
    return frame


def _to_polars(columns: Mapping[str, ColumnData]) -> Any:
    import polars as pl

    series = []
    for name, data in columns.items():
        values = physical_values(data)
        if values.dtype.kind in "OU":
            dtype = pl.String if _is_string(data, values) else None
            column = pl.Series(name, values.tolist(), dtype=dtype)
        else:
            column = pl.Series(name, values)
        if data.timezone is not None:
            column = column.dt.replace_time_zone("UTC").dt.convert_time_zone(
                data.timezone
            )
        if data.has_missing:
            column = column.scatter(np.flatnonzero(data.missing), None)
        series.append(column)
    return pl.DataFrame(series)


def _to_pyarrow(columns: Mapping[str, ColumnData]) -> Any:
    import pyarrow as pa

    arrays = {}
    for name, data in columns.items():
        values = physical_values(data)
        kind = values.dtype.kind
        if kind in "OU":
            arrow_type = pa.string() if _is_string(data, values) else None
        elif kind == "M" and data.timezone is not None:
            unit = np.datetime_data(values.dtype)[0]
            arrow_type = pa.timestamp(unit, tz=data.timezone)
        else:
            arrow_type = pa.from_numpy_dtype(values.dtype)
        mask = data.missing.copy() if data.has_missing else None
        arrays[name] = pa.array(values, type=arrow_type, mask=mask)
    return pa.table(arrays)


def export_columns(columns: Mapping[str, ColumnData], output: str) -> Any:
    """Convert stored columns to a resolved, importable ``output`` format.

    ``output`` is ``numpy``, ``pandas``, ``polars`` or ``pyarrow``. Nothing in
    the result shares memory with the storage.
    """
    if output == "numpy":
        out = {}
        for name, data in columns.items():
            values = decode_column(data)
            out[name] = values.astype(object) if values.dtype.kind == "U" else values
        return out
    if output == "pandas":
        return _to_pandas(columns)
    if output == "polars":
        return _to_polars(columns)
    return _to_pyarrow(columns)
