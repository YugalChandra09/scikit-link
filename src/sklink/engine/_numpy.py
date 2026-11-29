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
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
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
from sklink.primitives import KernelContext, Primitive, get_kernel, get_primitive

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
        group_row = group_row.astype(np.int64, copy=False)
        # The entity is part of the token: row positions alone collide between
        # entities, and visibility depends on the entity's time column. Lengths
        # and the temporal flag delimit the parts, so that n groups with
        # cutoffs never hash like 2n groups without.
        entity_bytes = entity.encode()
        digest = hashlib.blake2b(digest_size=16)
        digest.update(len(entity_bytes).to_bytes(8, "little"))
        digest.update(entity_bytes)
        digest.update(len(group_row).to_bytes(8, "little"))
        digest.update(b"T" if group_cutoff is not None else b"S")
        digest.update(group_row.tobytes())
        if group_cutoff is not None:
            group_cutoff = group_cutoff.astype(np.int64, copy=False)
            digest.update(group_cutoff.tobytes())
        return ResolvedPopulation(
            entity=entity,
            sample_to_group=sample_to_group.reshape(-1).astype(np.int64),
            group_row=group_row,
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
                # Translate each output position to its position in the CSR
                # order. Compute the displacement once per parent; repeating
                # starts and within-parent offsets separately costs O(total)
                # extra integers at each hop.
                displacement = starts - (np.cumsum(counts) - counts)
                positions = np.repeat(displacement, counts)
                positions += np.arange(total, dtype=np.int64)
                rows = order[positions]
                del positions
            else:
                parents = self.db._parent_index(hop.relationship)[rows]
                parents = parents.astype(np.int64, copy=False)
                linked = parents >= 0
                groups, rows = groups[linked], parents[linked]
            keep = self._visible(hop.target, rows, groups, resolved, visibility)
            if keep is not None:
                groups, rows = groups[keep], rows[keep]
        # The result is cached and shared between callers: never writable.
        groups.flags.writeable = False
        rows.flags.writeable = False
        return groups, rows

    # ------------------------------------------------------------- lookups
    def _lookup(
        self,
        path: Path,
        lookup: Path,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> tuple[str, npt.NDArray[np.int64]]:
        """Row reached by the to_one hops of ``lookup`` from each row of ``path``.

        Aligned with the rows of :meth:`_reach` for ``path``: ``-1`` where a
        hop has no parent row (an orphan or a missing key) or, in temporal
        mode, where the parent row is not visible at the group's cutoff. A
        lookup gathers one row per row, so it never reads rows that the hops of
        the path did not lead to from the same sample. Cached like
        :meth:`_reach`: every category condition on the same lookup shares it.
        """
        key = (
            "numpy.lookup",
            self.db.fingerprint,
            path,
            lookup,
            resolved.token,
            visibility,
        )
        return cached(key, lambda: self._follow(path, lookup, resolved, visibility))

    def _follow(
        self,
        path: Path,
        lookup: Path,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> tuple[str, npt.NDArray[np.int64]]:
        groups, rows = self._reach(path, resolved, visibility)
        current = path.last_table(resolved.entity)
        out = np.asarray(rows, dtype=np.int64)
        for hop in lookup.hops:
            parents = self.db._parent_index(hop.relationship)
            out = np.where(out >= 0, parents[np.maximum(out, 0)], -1).astype(np.int64)
            current = hop.target
            linked = np.flatnonzero(out >= 0)
            keep = self._visible(
                current, out[linked], groups[linked], resolved, visibility
            )
            if keep is not None:
                out[linked[~keep]] = -1
        # Shared through the cache, like the rows of _reach: never writable.
        out.flags.writeable = False
        return current, out

    # ----------------------------------------------------------- conditions
    def _condition_mask(
        self,
        path: Path,
        condition: Condition,
        rows: np.ndarray,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> npt.NDArray[np.bool_]:
        """Rows of ``path`` (as :meth:`_reach` returns them) that pass."""
        if not condition.lookup.hops:
            table = path.last_table(resolved.entity)
            return self._column_condition(table, condition, rows)
        target, reached = self._lookup(path, condition.lookup, resolved, visibility)
        # A row without a visible parent row has a missing value there.
        linked = reached >= 0
        out = np.full(len(rows), condition.op == "is_null")
        out[linked] = self._column_condition(target, condition, reached[linked])
        return out

    def _column_condition(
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
                # Finding the codes of many labels costs more than matching
                # them, and many expressions repeat a condition: the codes
                # are cached (a few integers per condition). The rows then
                # read one flag per category at their code; missing rows
                # (code -1) read the last flag and are cleared below.
                present = cached(
                    (
                        "numpy.category_codes",
                        self.db.fingerprint,
                        table,
                        condition.column,
                        values,
                    ),
                    partial(_present_codes, data.categories, values),
                )
                flags = np.zeros(max(len(data.categories), 1), dtype=bool)
                flags[present] = True
                hit = flags[data.values[rows]]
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
        """Like :meth:`evaluate` but one value per group.

        Values and masks are cached per expression, keyed by the database
        fingerprint, the implementation of its primitive, the population's
        groups (its token) and the visibility. They and the categories are
        read-only. Nothing learned in ``fit`` is part of them: models that map
        categories to their own vocabularies do it afterwards. Expressions are
        computed grouped by their conditions and window, so when several are
        invalid, which one raises first is not specified.
        """
        values: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        names = [expression.name for expression in expressions]
        by_path: dict[Path, list[tuple[Expression, str]]] = defaultdict(list)
        for expression, name in zip(expressions, names, strict=True):
            if isinstance(expression, SampleFeature):
                raise SchemaError(f"{name} is a column of X, not of the database.")
            by_path[expression.path].append((expression, name))
        for path, items in by_path.items():
            evaluator = _PathEvaluator(self, path, resolved, visibility)
            # Expressions with the same conditions and window one after the
            # other: the rows they select are taken once and then released.
            selectors: dict[object, list[tuple[Expression, str]]] = defaultdict(list)
            for expression, name in items:
                selectors[_selector(expression)].append((expression, name))
            for expression, key in (
                item for same in selectors.values() for item in same
            ):
                # Values depend only on the data, the expression, the kernel
                # that computes it and the groups (the token): a repeated
                # predict, or another model of a meta-estimator that asks for
                # the same expression on the same population, reads them back
                # instead of aggregating again.
                implementation = (
                    _Implementation.of(expression.primitive)
                    if isinstance(expression, Aggregate)
                    else None
                )
                cache_key = (
                    "numpy.values",
                    self.db.fingerprint,
                    expression,
                    implementation,
                    resolved.token,
                    visibility,
                )
                v, m, cats = cached(
                    cache_key, partial(evaluator.evaluate, expression, implementation)
                )
                values[key], masks[key] = v, m
                if cats is not None:
                    categories[key] = cats
        # In the order of ``expressions``, whatever order they were computed in.
        values = {n: values[n] for n in names}
        masks = {n: masks[n] for n in names}
        categories = {n: categories[n] for n in names if n in categories}
        return values, masks, categories

    def _selection(
        self,
        table: str,
        expression: Aggregate,
        groups: np.ndarray,
        rows: np.ndarray,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> np.ndarray | None:
        mask: np.ndarray | None = None
        for condition in expression.where:
            hit = self._condition_mask(
                expression.path, condition, rows, resolved, visibility
            )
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
        selection: tuple[np.ndarray, np.ndarray] | None,
        resolved: ResolvedPopulation,
        implementation: "_Implementation",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        primitive, kernel = implementation.primitive, implementation.kernel
        all_groups = groups
        if expression.window is not None and primitive.name == "proportion":
            window_only = self._window_mask(
                table, expression.window.duration, groups, rows, resolved
            )
            all_groups = groups[window_only]
        if selection is not None:
            groups, rows = selection
        cutoff = None
        if resolved.group_cutoff is not None:
            cutoff = resolved.group_cutoff.astype(np.float64) / _NS
        context = KernelContext(all_group=all_groups, cutoff_seconds=cutoff)
        params = dict(expression.params)
        categories = None
        if expression.column is None:
            context = self._with_row_seconds(context, primitive, table, rows)
            out, missing = kernel(groups, None, resolved.n_groups, params, context)
        else:
            data = self.db._column(table, expression.column)
            present = ~data.missing[rows]
            g, r = groups[present], rows[present]
            context = self._with_row_seconds(context, primitive, table, r)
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

    def _with_row_seconds(
        self,
        context: KernelContext,
        primitive: Primitive,
        table: str,
        rows: np.ndarray,
    ) -> KernelContext:
        """Add the time of each aggregated row for primitives that require time.

        Only in temporal mode and on a table with a time column: the rows are
        then visible at their group's cutoff, so none is missing a time.
        """
        time_column = self.db.schema.table(table).time_column
        if (
            not primitive.requires_time
            or context.cutoff_seconds is None
            or time_column is None
        ):
            return context
        times = self.db._column(table, time_column)
        # The visibility filter excludes missing event times. Keep integer
        # nanoseconds for order comparisons, even when two times round to
        # the same float64 Unix second.
        nanoseconds = times.values[rows]
        seconds = nanoseconds.astype(np.float64)
        seconds /= _NS
        return replace(context, row_seconds=seconds, row_time_ns=nanoseconds)

    # ----------------------------------------------------------- tree support
    def child_block(
        self,
        path: Path,
        columns: Sequence[str],
        resolved: ResolvedPopulation,
        visibility: Visibility,
        *,
        lookup: Path | None = None,
    ) -> ChildBlock:
        """Rows reached through ``path`` grouped by group, with some columns.

        With ``lookup``, the columns are those of the row each row reaches by
        its to_one hops, missing where there is no visible such row.
        """
        groups, rows = self._reach(path, resolved, visibility)
        table = path.last_table(resolved.entity)
        counts = np.bincount(groups, minlength=resolved.n_groups)
        offsets = np.zeros(resolved.n_groups + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        values: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        target, reached = table, rows
        if lookup is not None and lookup.hops:
            target, reached = self._lookup(path, lookup, resolved, visibility)
        linked = reached >= 0
        for column in columns:
            data = self.db._column(target, column)
            if reached is not rows:
                value = np.full(len(rows), np.nan)
                value[linked] = _numeric_view(data, reached[linked])
                missing = np.ones(len(rows), dtype=bool)
                missing[linked] = data.missing[reached[linked]]
            else:
                value, missing = _numeric_view(data, rows), data.missing[rows]
            values[column], masks[column] = value, missing
            if data.categories is not None:
                categories[column] = _read_only(data.categories)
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
        lookup: Path | None = None,
    ) -> np.ndarray:
        """Statistics over the rows reachable from the population only.

        ``"top_k"`` returns the ``k`` most frequent labels of a categorical
        column (ties broken by label order). ``"values"`` returns the non-missing
        values as ``float64``. With ``lookup``, the column is one of the row
        each reachable row reaches by its to_one hops, counted once per row.
        """
        _, rows = self._reach(path, resolved, visibility)
        table = path.last_table(resolved.entity)
        if lookup is not None and lookup.hops:
            table, rows = self._lookup(path, lookup, resolved, visibility)
            rows = rows[rows >= 0]
        data = self.db._column(table, column)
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


class _PathEvaluator:
    """Evaluate expressions of one path, reaching its rows only when needed.

    Expressions with the same conditions and window share their row selection.
    """

    def __init__(
        self,
        session: NumpySession,
        path: Path,
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> None:
        self.session = session
        self.path = path
        self.resolved = resolved
        self.visibility = visibility
        self.table = path.last_table(resolved.entity)
        self._reached: tuple[np.ndarray, np.ndarray] | None = None
        # The groups and rows that pass the last selector asked for, taken
        # once for the expressions that share it (evaluate_groups asks for
        # them one after the other).
        self._selector: object = None
        self._selected: tuple[np.ndarray, np.ndarray] | None = None

    def evaluate(
        self, expression: Expression, implementation: "_Implementation | None"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Values, missing mask and categories of ``expression``, read-only."""
        session, resolved = self.session, self.resolved
        if self._reached is None:
            self._reached = session._reach(self.path, resolved, self.visibility)
        groups, rows = self._reached
        if isinstance(expression, Attribute):
            v, m, cats = session._attribute(
                self.table, expression.column, groups, rows, resolved.n_groups
            )
        else:
            assert isinstance(expression, Aggregate)
            assert implementation is not None
            selector = _selector(expression)
            if selector != self._selector:
                self._selected = None  # release the rows of the last selector
                mask = session._selection(
                    self.table, expression, groups, rows, resolved, self.visibility
                )
                self._selector = selector
                self._selected = None if mask is None else (groups[mask], rows[mask])
            v, m, cats = session._aggregate(
                self.table,
                expression,
                groups,
                rows,
                self._selected,
                resolved,
                implementation,
            )
        # Shared through the cache with every caller: never writable. The
        # categories are the database's own labels: callers get a read-only
        # view of them.
        v.flags.writeable = False
        m.flags.writeable = False
        return v, m, None if cats is None else _read_only(cats)


def _selector(expression: Expression) -> object:
    """Conditions and window of an aggregate: the rows it selects."""
    if isinstance(expression, Aggregate):
        return (expression.where, expression.window)
    return None


class _Implementation:
    """The primitive and kernel registered for a name, compared by identity.

    Part of the cache key of aggregate values, so that values computed by a
    kernel are never read back once ``register_primitive(overwrite=True)``
    replaces it. The key holds both objects, so their ids are not reused while
    the entry lives.
    """

    __slots__ = ("kernel", "primitive")

    def __init__(
        self,
        primitive: Primitive,
        kernel: Callable[..., tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.primitive = primitive
        self.kernel = kernel

    @classmethod
    def of(cls, name: str) -> "_Implementation":
        """Return the current implementation of primitive ``name``."""
        return cls(get_primitive(name), get_kernel(name, "numpy"))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _Implementation)
            and other.primitive is self.primitive
            and other.kernel is self.kernel
        )

    def __hash__(self) -> int:
        return hash((id(self.primitive), id(self.kernel)))


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return a view of ``array`` that cannot be written to."""
    view = array.view()
    view.flags.writeable = False
    return view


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


def _present_codes(
    categories: np.ndarray, values: Sequence[object]
) -> npt.NDArray[np.int64]:
    """Codes of the ``values`` found in ``categories``, read-only."""
    codes = _category_codes(categories, values)
    present = np.asarray([c for c in codes if c >= 0], dtype=np.int64)
    present.flags.writeable = False
    return present


def _category_codes(categories: np.ndarray, values: Sequence[object]) -> list[int]:
    """Position of each of ``values`` in the sorted ``categories``, ``-1`` if absent.

    A condition may name thousands of labels of a column with as many
    categories, so a binary search finds each label. In an array of one
    NumPy type a label it does not find is absent; in an object array, or
    for labels that do not compare with the categories, it is looked for by
    a scan. A string never matches a number (``"1"`` is not ``1``); equal
    labels of other types (``True`` and ``1``) match, at the first position,
    as ``==``.
    """
    kind = categories.dtype.kind
    final = kind in "biufU"
    needles: list[object] = list(values)
    if kind == "U":
        # Only strings can match, searched as strings to keep the array as is.
        is_str = [isinstance(v, str) for v in needles]
        found = [v for v, ok in zip(needles, is_str, strict=True) if ok]
        hits = iter(np.searchsorted(categories, np.asarray(found, dtype=str)).tolist())
        positions = [next(hits) if ok else len(categories) for ok in is_str]
    else:
        try:
            positions = np.searchsorted(
                categories, np.asarray(needles, dtype=object)
            ).tolist()
        except TypeError:
            positions, final = [len(categories)] * len(needles), False
    codes = []
    for value, position in zip(needles, positions, strict=True):
        if position < len(categories):
            label = categories[position]
            if isinstance(label, str) == isinstance(value, str) and label == value:
                codes.append(position)
                continue
        codes.append(-1 if final else _category_code(categories, value))
    return codes


def _category_code(categories: np.ndarray, value: object) -> int:
    for position, label in enumerate(categories):
        if isinstance(label, str) != isinstance(value, str):
            continue
        if label == value:
            return position
    return -1
