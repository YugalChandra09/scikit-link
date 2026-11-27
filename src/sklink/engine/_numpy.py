"""In-memory reference backend built on NumPy.

Every path is walked with integer index arrays: a one-to-many hop expands each
(group, row) pair into the row's children through the database's CSR index, a
many-to-one hop gathers the parent row. Pairs stay sorted by group, so
aggregations are segment reductions. Results do not depend on the physical row
order of the input tables because the database stores them in key order.
"""

import datetime as dt
import hashlib
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from sklink.database import Database
from sklink.database._columns import ColumnData
from sklink.engine._cache import cached
from sklink.engine._protocol import (
    ChildBlock,
    FeatureBlock,
    Population,
    ResolvedPopulation,
    Visibility,
)
from sklink.exceptions import SchemaError
from sklink.expressions import (
    Aggregate,
    Attribute,
    Condition,
    Expression,
    Path,
    SampleFeature,
)
from sklink.expressions._validate import check_condition
from sklink.primitives import KernelContext, get_kernel, get_primitive

__all__ = ["NumpyBackend", "NumpySession"]

_NS = 1_000_000_000
_EPOCH = dt.datetime(1970, 1, 1)


class NumpyBackend:
    """Reference in-memory backend (``"numpy"``)."""

    name = "numpy"

    def open(self, database: Database, *, n_threads: int = 1) -> "NumpySession":
        """Open a session; the NumPy backend needs no resources."""
        return NumpySession(database)


def _to_ns(value: dt.datetime) -> int:
    if value.tzinfo is not None:
        value = value.astimezone(dt.UTC).replace(tzinfo=None)
    return int((value - _EPOCH) // dt.timedelta(microseconds=1)) * 1000


class NumpySession:
    """Evaluation session on one database. Thread-safe and stateless."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def close(self) -> None:
        """Nothing to release."""

    def __enter__(self) -> "NumpySession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------- population
    def resolve_population(
        self, entity: str, population: Population, visibility: Visibility
    ) -> ResolvedPopulation:
        """Map samples to entity rows and to distinct (row, cutoff) groups."""
        rows = self.db._lookup_entity(entity, list(population.keys), population.missing)
        cutoff = population.cutoff if visibility.time else None
        if visibility.time and cutoff is None:
            raise SchemaError("Temporal mode needs a cutoff for every sample.")
        if cutoff is None:
            group_row, sample_to_group = np.unique(rows, return_inverse=True)
            group_cutoff = None
        else:
            stacked = np.stack([rows, cutoff.astype(np.int64)], axis=1)
            uniq, sample_to_group = np.unique(stacked, axis=0, return_inverse=True)
            group_row, group_cutoff = uniq[:, 0].copy(), uniq[:, 1].copy()
        # The entity is part of the token: row positions alone collide between
        # entities, and visibility depends on the entity's time column.
        digest = hashlib.blake2b(digest_size=16)
        digest.update(entity.encode())
        digest.update(group_row.tobytes())
        if group_cutoff is not None:
            digest.update(group_cutoff.tobytes())
        return ResolvedPopulation(
            entity=entity,
            sample_to_group=sample_to_group.reshape(-1).astype(np.int64),
            group_row=group_row.astype(np.int64),
            group_cutoff=group_cutoff,
            unknown=group_row < 0,
            token=digest.hexdigest(),
        )

    # ------------------------------------------------------------ traversal
    def _visible(
        self,
        table: str,
        rows: np.ndarray,
        groups: np.ndarray,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> npt.NDArray[np.bool_] | None:
        if not visibility.time:
            return None
        time_column = self.db.schema.table(table).time_column
        if time_column is None:
            return None
        assert resolved.group_cutoff is not None
        data = self.db._column(table, time_column)
        times = data.values[rows]
        cut = resolved.group_cutoff[groups]
        ok = times <= cut if visibility.include_cutoff else times < cut
        return ok & ~data.missing[rows]  # type: ignore[no-any-return]

    def _reach(
        self, path: Path, resolved: ResolvedPopulation, visibility: Visibility
    ) -> tuple[np.ndarray, np.ndarray]:
        # The backend name keeps other backends' entries for the same path apart.
        key = ("numpy.reach", self.db.fingerprint, path, resolved.token, visibility)
        return cached(key, lambda: self._walk(path, resolved, visibility))

    def _walk(
        self, path: Path, resolved: ResolvedPopulation, visibility: Visibility
    ) -> tuple[np.ndarray, np.ndarray]:
        groups = np.flatnonzero(resolved.group_row >= 0).astype(np.int64)
        rows = resolved.group_row[groups]
        keep = self._visible(resolved.entity, rows, groups, resolved, visibility)
        if keep is not None:
            groups, rows = groups[keep], rows[keep]
        for hop in path.hops:
            if hop.direction == "to_many":
                offsets, order = self.db._children_index(hop.relationship)
                starts = offsets[rows]
                counts = offsets[rows + 1] - starts
                total = int(counts.sum())
                groups = np.repeat(groups, counts)
                first = np.repeat(np.cumsum(counts) - counts, counts)
                within = np.arange(total, dtype=np.int64) - first
                rows = order[np.repeat(starts, counts) + within]
            else:
                parents = self.db._parent_index(hop.relationship)[rows]
                linked = parents >= 0
                groups, rows = groups[linked], parents[linked]
            keep = self._visible(hop.target, rows, groups, resolved, visibility)
            if keep is not None:
                groups, rows = groups[keep], rows[keep]
        # The result is cached and shared between callers: never writable.
        groups.flags.writeable = False
        rows.flags.writeable = False
        return groups, rows

    # ----------------------------------------------------------- conditions
    def _condition_mask(
        self, table: str, condition: Condition, rows: np.ndarray
    ) -> npt.NDArray[np.bool_]:
        data = self.db._column(table, condition.column)
        check_condition(
            condition, self.db.schema.table(table).column(condition.column), table
        )
        missing = data.missing[rows]
        if condition.op == "is_null":
            return missing  # type: ignore[no-any-return]
        if condition.op == "not_null":
            return ~missing  # type: ignore[no-any-return]
        values = (
            condition.value
            if isinstance(condition.value, tuple)
            else (condition.value,)
        )
        if data.semantic_type in {"categorical", "id", "text"}:
            if data.semantic_type == "categorical":
                assert data.categories is not None
                codes = [_category_code(data.categories, v) for v in values]
                present = np.asarray([c for c in codes if c >= 0], dtype=np.int64)
                hit = np.isin(data.values[rows], present)
            else:
                hit = np.isin(data.values[rows], np.asarray(values))
            if condition.op == "!=":
                hit = ~hit
            return hit & ~missing  # type: ignore[no-any-return]
        if data.semantic_type == "datetime":
            column = data.values[rows]
            targets: list[Any] = [
                _to_ns(v) if isinstance(v, dt.datetime) else v for v in values
            ]
        else:
            column = data.values[rows]
            targets = list(values)
        if condition.op == "in":
            hit = np.isin(column, np.asarray(targets, dtype=column.dtype))
        else:
            target = targets[0]
            hit = {
                "==": np.equal,
                "!=": np.not_equal,
                "<": np.less,
                "<=": np.less_equal,
                ">": np.greater,
                ">=": np.greater_equal,
            }[condition.op](column, target)
        return hit & ~missing  # type: ignore[no-any-return]

    def _window_mask(
        self,
        table: str,
        duration: dt.timedelta,
        groups: np.ndarray,
        rows: np.ndarray,
        resolved: ResolvedPopulation,
    ) -> npt.NDArray[np.bool_]:
        time_column = self.db.schema.table(table).time_column
        if time_column is None or resolved.group_cutoff is None:
            raise SchemaError(
                f"A window on {table!r} needs a time column and temporal mode."
            )
        data = self.db._column(table, time_column)
        # Integer microseconds: float seconds lose nanoseconds beyond ~104 days.
        length = (duration // dt.timedelta(microseconds=1)) * 1000
        start = resolved.group_cutoff[groups] - length
        return (data.values[rows] >= start) & ~data.missing[rows]  # type: ignore[no-any-return]

    # ------------------------------------------------------------ evaluation
    def evaluate(
        self,
        expressions: Sequence[Expression],
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> FeatureBlock:
        """Evaluate expressions; one value per sample, in the order of ``X``."""
        group_values, group_masks, categories = self.evaluate_groups(
            expressions, resolved, visibility
        )
        index = resolved.sample_to_group
        return FeatureBlock(
            values={k: v[index] for k, v in group_values.items()},
            masks={k: m[index] for k, m in group_masks.items()},
            categories=categories,
        )

    def evaluate_groups(
        self,
        expressions: Sequence[Expression],
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Like :meth:`evaluate` but one value per group."""
        values: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        by_path: dict[Path, list[Expression]] = defaultdict(list)
        for expression in expressions:
            if isinstance(expression, SampleFeature):
                raise SchemaError(
                    f"{expression.name} is a column of X, not of the database."
                )
            by_path[expression.path].append(expression)
        for path, items in by_path.items():
            groups, rows = self._reach(path, resolved, visibility)
            table = path.last_table(resolved.entity)
            filters: dict[tuple[tuple[Condition, ...], object], np.ndarray | None] = {}
            for expression in items:
                key = expression.name
                if isinstance(expression, Attribute):
                    v, m, cats = self._attribute(
                        table, expression.column, groups, rows, resolved.n_groups
                    )
                else:
                    assert isinstance(expression, Aggregate)
                    selector = (expression.where, expression.window)
                    if selector not in filters:
                        filters[selector] = self._selection(
                            table, expression, groups, rows, resolved
                        )
                    v, m, cats = self._aggregate(
                        table, expression, groups, rows, filters[selector], resolved
                    )
                values[key], masks[key] = v, m
                if cats is not None:
                    categories[key] = cats
        return values, masks, categories

    def _selection(
        self,
        table: str,
        expression: Aggregate,
        groups: np.ndarray,
        rows: np.ndarray,
        resolved: ResolvedPopulation,
    ) -> np.ndarray | None:
        mask: np.ndarray | None = None
        for condition in expression.where:
            hit = self._condition_mask(table, condition, rows)
            mask = hit if mask is None else mask & hit
        if expression.window is not None:
            hit = self._window_mask(
                table, expression.window.duration, groups, rows, resolved
            )
            mask = hit if mask is None else mask & hit
        return mask

    def _attribute(
        self,
        table: str,
        column: str,
        groups: np.ndarray,
        rows: np.ndarray,
        n_groups: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        data = self.db._column(table, column)
        out = np.full(n_groups, np.nan)
        missing = np.ones(n_groups, dtype=bool)
        out[groups] = _numeric_view(data, rows)
        missing[groups] = data.missing[rows]
        out[missing] = np.nan
        return (
            out,
            missing,
            data.categories if data.semantic_type == "categorical" else None,
        )

    def _aggregate(
        self,
        table: str,
        expression: Aggregate,
        groups: np.ndarray,
        rows: np.ndarray,
        selection: np.ndarray | None,
        resolved: ResolvedPopulation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        primitive = get_primitive(expression.primitive)
        kernel = get_kernel(expression.primitive, "numpy")
        all_groups = groups
        if expression.window is not None and primitive.name == "proportion":
            window_only = self._window_mask(
                table, expression.window.duration, groups, rows, resolved
            )
            all_groups = groups[window_only]
        if selection is not None:
            groups, rows = groups[selection], rows[selection]
        cutoff = None
        if resolved.group_cutoff is not None:
            cutoff = resolved.group_cutoff.astype(np.float64) / _NS
        context = KernelContext(all_group=all_groups, cutoff_seconds=cutoff)
        params = dict(expression.params)
        categories = None
        if expression.column is None:
            out, missing = kernel(groups, None, resolved.n_groups, params, context)
        else:
            data = self.db._column(table, expression.column)
            present = ~data.missing[rows]
            g, r = groups[present], rows[present]
            if data.semantic_type in {"id", "text"}:
                _, codes = np.unique(data.values[r], return_inverse=True)
                column = codes.astype(np.float64)
            else:
                column = _numeric_view(data, r)
            out, missing = kernel(g, column, resolved.n_groups, params, context)
            if primitive.result_type(data.semantic_type) == "categorical":
                categories = data.categories
        out = np.asarray(out, dtype=np.float64)
        missing = np.asarray(missing, dtype=bool)
        out[missing] = np.nan
        return out, missing, categories

    # ----------------------------------------------------------- tree support
    def child_block(
        self,
        path: Path,
        columns: Sequence[str],
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> ChildBlock:
        """Rows reached through ``path`` grouped by group, with some columns."""
        groups, rows = self._reach(path, resolved, visibility)
        table = path.last_table(resolved.entity)
        counts = np.bincount(groups, minlength=resolved.n_groups)
        offsets = np.zeros(resolved.n_groups + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        values: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        for column in columns:
            data = self.db._column(table, column)
            values[column] = _numeric_view(data, rows)
            masks[column] = data.missing[rows]
            if data.categories is not None:
                categories[column] = data.categories
        return ChildBlock(offsets, groups, rows, values, masks, categories)

    def column_stats(
        self,
        path: Path,
        column: str,
        resolved: ResolvedPopulation,
        visibility: Visibility,
        *,
        kind: Literal["top_k", "values"],
        k: int | None = None,
    ) -> np.ndarray:
        """Statistics over the rows reachable from the population only.

        ``"top_k"`` returns the ``k`` most frequent labels of a categorical
        column (ties broken by label order). ``"values"`` returns the non-missing
        values as ``float64``.
        """
        _, rows = self._reach(path, resolved, visibility)
        data = self.db._column(path.last_table(resolved.entity), column)
        present = rows[~data.missing[rows]]
        if kind == "values":
            return _numeric_view(data, present)
        if kind == "top_k":
            if data.semantic_type != "categorical":
                raise SchemaError(f"Column {column!r} is not categorical.")
            assert data.categories is not None
            counts = np.bincount(data.values[present], minlength=len(data.categories))
            order = np.lexsort((np.arange(len(counts)), -counts))
            order = order[counts[order] > 0]
            if k is not None:
                order = order[:k]
            return data.categories[order]
        raise ValueError(f"Unknown statistics kind {kind!r}.")


def _numeric_view(data: ColumnData, rows: np.ndarray) -> npt.NDArray[np.float64]:
    if data.semantic_type in {"numeric", "boolean"}:
        view: npt.NDArray[np.float64] = data.values[rows]
        return view
    out: npt.NDArray[np.float64]
    if data.semantic_type == "categorical":
        out = data.values[rows].astype(np.float64)
    elif data.semantic_type == "datetime":
        out = data.values[rows].astype(np.float64) / _NS
    else:
        raise SchemaError(
            f"Column {data.name!r} of type {data.semantic_type} has no numeric value."
        )
    out[data.missing[rows]] = np.nan
    return out


def _category_code(categories: np.ndarray, value: object) -> int:
    for position, label in enumerate(categories):
        if isinstance(label, str) != isinstance(value, str):
            continue
        if label == value:
            return position
    return -1
