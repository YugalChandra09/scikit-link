"""Training data of a relational tree, computed once per fit.

The expensive work happens here, before any node is grown: evaluating the
unconditioned expressions for every training sample, binning them, and
materializing the related rows of every one-to-many path with their condition
columns already binned. A forest builds this once and shares it, read-only,
between its trees.
"""

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink._base import RelationalMixin, encode_labels, lookup_keywords
from sklink.database import ColumnSchema, Database, TableSchema
from sklink.engine import ResolvedPopulation, Session, Visibility
from sklink.expressions import (
    Expression,
    Path,
    SampleFeature,
    enumerate_lookups,
    enumerate_paths,
)
from sklink.tree._binning import bin_values, code_dtype, make_edges
from sklink.utils.validation import ValidatedX

__all__ = [
    "AggColumn",
    "BaseFeature",
    "CondColumn",
    "Family",
    "TrainingData",
    "build_training_data",
    "take_rows",
]


@dataclass(frozen=True, eq=False)
class BaseFeature:
    """A candidate feature with a fixed value per sample."""

    expression: Expression
    categorical: bool
    edges: np.ndarray  # numeric thresholds (empty for categorical)
    vocabulary: np.ndarray  # categorical labels (empty for numeric)


@dataclass(frozen=True, eq=False)
class AggColumn:
    """A numeric column aggregated with ``sum`` and ``mean`` under conditions."""

    name: str
    values: npt.NDArray[np.float64]  # 0 where missing
    present: npt.NDArray[np.bool_]
    mean_edges: np.ndarray
    sum_edges: np.ndarray


@dataclass(frozen=True, eq=False)
class CondColumn:
    """A column on which conditions are learned.

    A column of the last table of a path or, with a non-empty ``lookup``, of
    the row each of its rows reaches by those many-to-one hops.
    """

    name: str
    categorical: bool
    codes: npt.NDArray[np.unsignedinteger[Any]]  # per row; ``n_codes``: missing/unused
    n_codes: int
    edges: np.ndarray  # numeric: thresholds; categorical: labels
    # Numeric values of every row, held once: for a column of the last table,
    # the aggregated column of the same values (``source``); for a lookup
    # column, which is not aggregated, the sorted distinct values of the rows
    # (``levels``, NaN last) and the index of each row's (``level_codes``), as
    # many rows share the row they look up.
    source: AggColumn | None = None
    lookup: Path = field(default_factory=Path)
    levels: npt.NDArray[np.float64] | None = None
    level_codes: npt.NDArray[np.unsignedinteger[Any]] | None = None

    def raw(self, rows: np.ndarray) -> npt.NDArray[np.float64]:
        """Numeric values of the rows ``rows``, NaN where missing."""
        if self.source is None:
            assert self.levels is not None
            assert self.level_codes is not None
            out: npt.NDArray[np.float64] = self.levels[self.level_codes[rows]]
            return out
        return np.where(self.source.present[rows], self.source.values[rows], np.nan)

    def distinct(self) -> npt.NDArray[np.float64]:
        """Sorted distinct numeric values of all rows."""
        if self.source is None:
            assert self.levels is not None
            return self.levels[:-1]
        present = self.source.values[self.source.present]
        return np.unique(present[~np.isnan(present)])


@dataclass(frozen=True, eq=False)
class Family:
    """Rows reached through one path for every training sample."""

    path: Path
    total_rows: npt.NDArray[np.float64]
    cond: list[CondColumn]
    aggs: list[AggColumn]
    count_edges: np.ndarray
    proportion_edges: np.ndarray
    offsets: npt.NDArray[
        np.int64
    ]  # rows of sample ``i`` are ``offsets[i]:offsets[i+1]``


@dataclass(frozen=True, eq=False)
class TrainingData:
    """Everything the tree builder needs, aligned with the training samples."""

    n_samples: int
    base: list[BaseFeature]
    values: npt.NDArray[np.float64]  # (n_samples, n_base), categorical as codes
    codes: npt.NDArray[np.unsignedinteger[Any]]  # (n_samples, n_base)
    missing_codes: npt.NDArray[np.int64]  # (n_base,)
    families: list[Family] = field(default_factory=list)
    entity: str | None = None
    visibility: Visibility = field(default_factory=Visibility)

    @property
    def n_groups(self) -> int:
        """Candidate groups sampled by ``max_features``.

        Every base feature is a group, and so is every path with the rows it
        counts and every column it aggregates under conditions.
        """
        return len(self.base) + sum(1 + len(f.aggs) for f in self.families)


def _expand_rows(
    offsets: np.ndarray, sample_to_group: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Row of every (sample, related row) pair and its sample, sorted by sample."""
    counts = (offsets[1:] - offsets[:-1])[sample_to_group]
    total = int(counts.sum())
    row_sample = np.repeat(np.arange(len(sample_to_group), dtype=np.int64), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    within = np.arange(total, dtype=np.int64) - first
    block_rows = np.repeat(offsets[:-1][sample_to_group], counts) + within
    return row_sample, block_rows


def build_training_data(
    estimator: RelationalMixin,
    validated: ValidatedX,
    database: Database | None,
    session: Session | None,
    resolved: ResolvedPopulation | None,
    *,
    max_relationship_depth: int,
    primitives: Any,
    max_bins: int,
    max_condition_bins: int,
    max_categories: int,
    max_conditions: int,
    max_lookup_depth: int = 0,
    sample_weight: np.ndarray | None = None,
) -> TrainingData:
    """Evaluate, bin and materialize everything a tree needs for ``fit``.

    ``validated`` holds only the samples with positive weight, so that rows of
    weight zero leave no trace in what is learned. Quantiles of per-sample
    values are weighted by ``sample_weight``; candidate cuts of condition
    columns are quantiles of the related rows the samples reach. Condition
    columns include those that the rows of a path look up up to
    ``max_lookup_depth`` many-to-one hops away (see
    :func:`~sklink.expressions.enumerate_lookups`).
    """
    sample_matrix, sample_categorical = estimator._sample_matrix(validated)
    base_expressions: list[Expression] = [
        SampleFeature(n) for n in validated.feature_names
    ]
    columns = [sample_matrix[:, j] for j in range(sample_matrix.shape[1])]
    categorical = list(sample_categorical)
    vocabularies = [
        estimator._sample_categories.get(n, np.empty(0, dtype=object))
        if c
        else np.empty(0)
        for n, c in zip(validated.feature_names, sample_categorical, strict=True)
    ]
    families: list[Family] = []
    visibility = estimator._visibility()
    if database is not None:
        assert session is not None
        assert resolved is not None
        catalog = estimator._build_catalog(
            session,
            database,
            resolved,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            max_categories=0,
            category_primitives=(),
        )
        types = estimator._output_types(database, catalog)
        values, masks, cats = session.evaluate_groups(catalog, resolved, visibility)
        index = resolved.sample_to_group
        for expression, kind in zip(catalog, types, strict=True):
            name = expression.name
            column = values[name][index]
            if kind == "categorical":
                db_labels = cats[name]
                present_codes = np.unique(values[name][~masks[name]]).astype(np.int64)
                vocab = (
                    np.sort(db_labels[present_codes])
                    if present_codes.size
                    else db_labels[:0]
                )
                remap = encode_labels(
                    db_labels, np.zeros(len(db_labels), dtype=bool), vocab
                )
                coded = np.full(len(column), np.nan)
                ok = ~np.isnan(column)
                coded[ok] = remap[column[ok].astype(np.int64)]
                column = coded
                vocabularies.append(vocab)
                categorical.append(True)
            else:
                vocabularies.append(np.empty(0))
                categorical.append(False)
            base_expressions.append(expression)
            columns.append(column)
        if max_conditions > 0:
            families = _families(
                estimator,
                database,
                session,
                resolved,
                visibility,
                max_relationship_depth=max_relationship_depth,
                max_bins=max_bins,
                max_condition_bins=max_condition_bins,
                max_categories=max_categories,
                max_lookup_depth=max_lookup_depth,
                sample_weight=sample_weight,
            )
    n = validated.n_samples
    n_base = len(base_expressions)
    value_matrix = np.column_stack(columns) if columns else np.empty((n, 0))
    code_columns: list[np.ndarray] = []
    missing_codes = np.empty(n_base, dtype=np.int64)
    base: list[BaseFeature] = []
    for j, expression in enumerate(base_expressions):
        column = value_matrix[:, j]
        if categorical[j]:
            vocab = vocabularies[j]
            code_columns.append(
                np.where(np.isnan(column), len(vocab), column).astype(np.int64)
            )
            missing_codes[j] = len(vocab)
            base.append(BaseFeature(expression, True, np.empty(0), vocab))
        else:
            edges = make_edges(column, max_bins, sample_weight)
            code_columns.append(bin_values(column, edges))
            missing_codes[j] = len(edges) + 1
            base.append(BaseFeature(expression, False, edges, np.empty(0)))
    # High-cardinality categories or a large max_bins need more than 16 bits.
    dtype = code_dtype(int(missing_codes.max(initial=0)) + 1)
    codes = np.empty((n, n_base), dtype=dtype)
    for j, code in enumerate(code_columns):
        codes[:, j] = code
    return TrainingData(
        n_samples=n,
        base=base,
        values=value_matrix,
        codes=codes,
        missing_codes=missing_codes,
        families=families,
        entity=estimator.entity if database is not None else None,
        visibility=visibility,
    )


def _families(
    estimator: RelationalMixin,
    database: Database,
    session: Session,
    resolved: ResolvedPopulation,
    visibility: Visibility,
    *,
    max_relationship_depth: int,
    max_bins: int,
    max_condition_bins: int,
    max_categories: int,
    max_lookup_depth: int,
    sample_weight: np.ndarray | None,
) -> list[Family]:
    assert estimator.entity is not None
    schema = database.schema
    outer_bins = max(2, min(max_bins, 64))
    families: list[Family] = []
    for path in enumerate_paths(
        schema,
        entity=estimator.entity,
        max_relationship_depth=max_relationship_depth,
        allow_reverse_paths=visibility.allow_reverse_paths,
    ):
        if path.is_to_one:
            continue
        table = schema.table(path.last_table(estimator.entity))
        usable = _condition_columns(table)
        lookups = [
            (lookup, columns)
            for lookup in enumerate_lookups(
                schema,
                path,
                entity=estimator.entity,
                max_relationship_depth=max_relationship_depth,
                max_lookup_depth=max_lookup_depth,
                allow_reverse_paths=visibility.allow_reverse_paths,
            )
            if (
                columns := _condition_columns(
                    schema.table(lookup.last_table(table.name))
                )
            )
        ]
        if not usable and not lookups:
            continue
        block = session.child_block(
            path, [c.name for c in usable], resolved, visibility
        )
        row_sample, block_rows = _expand_rows(block.offsets, resolved.sample_to_group)
        total_rows = np.bincount(row_sample, minlength=resolved.n_samples).astype(
            np.float64
        )
        cond: list[CondColumn] = []
        aggs: list[AggColumn] = []
        for lookup, columns in [(Path(), usable), *lookups]:
            if lookup.hops:
                block = session.child_block(
                    path, [c.name for c in columns], resolved, visibility, lookup=lookup
                )
            for column in columns:
                values = block.columns[column.name]
                missing = block.masks[column.name]
                if column.semantic_type in {"categorical", "boolean"}:
                    if column.semantic_type == "categorical":
                        labels = session.column_stats(
                            path,
                            column.name,
                            resolved,
                            visibility,
                            kind="top_k",
                            k=max_categories,
                            **lookup_keywords(lookup),
                        )
                        db_labels = block.categories[column.name]
                        rank = encode_labels(
                            db_labels, np.zeros(len(db_labels), dtype=bool), labels
                        )
                        rank = np.where(np.isnan(rank), len(labels), rank).astype(
                            np.int64
                        )
                        codes_all = np.full(len(values), len(labels), dtype=np.int64)
                        ok = ~missing
                        codes_all[ok] = rank[values[ok].astype(np.int64)]
                    else:
                        labels = np.asarray([False, True], dtype=object)
                        codes_all = np.where(missing, 2, values).astype(np.int64)
                    if len(labels) == 0:
                        continue
                    cond.append(
                        CondColumn(
                            column.name,
                            True,
                            codes_all[block_rows].astype(code_dtype(len(labels) + 1)),
                            len(labels),
                            labels,
                            lookup=lookup,
                        )
                    )
                    continue
                reachable = values[~missing]
                agg: AggColumn | None = None
                levels: np.ndarray | None = None
                level_codes: np.ndarray | None = None
                if lookup.hops:
                    # Conditions only: aggregating a looked-up column would need
                    # a name for it, and a longer path already aggregates it.
                    levels, level_codes = _levels(values, missing, block_rows)
                else:
                    row_values = np.where(missing, 0.0, values)[block_rows]
                    present = ~missing[block_rows]
                    sums = np.bincount(
                        row_sample, weights=row_values, minlength=resolved.n_samples
                    )
                    agg = AggColumn(
                        column.name,
                        row_values,
                        present,
                        make_edges(reachable, outer_bins),
                        np.unique(
                            np.append(make_edges(sums, outer_bins, sample_weight), 0.0)
                        ),
                    )
                    aggs.append(agg)
                edges = make_edges(
                    reachable,
                    _lookup_condition_bins(max_condition_bins)
                    if lookup.hops
                    else max_condition_bins,
                )
                if edges.size:
                    codes = bin_values(np.where(missing, np.nan, values), edges)
                    cond.append(
                        CondColumn(
                            column.name,
                            False,
                            codes[block_rows],
                            len(edges) + 1,
                            edges,
                            agg,
                            lookup,
                            levels,
                            level_codes,
                        )
                    )
        if not cond:
            continue
        max_count = float(total_rows.max()) if total_rows.size else 0.0
        small = np.arange(int(min(max_count, 16)), dtype=np.float64) + 0.5
        count_edges = np.unique(
            np.concatenate((small, make_edges(total_rows, outer_bins, sample_weight)))
        )
        offsets = np.concatenate(([0], np.cumsum(total_rows))).astype(np.int64)
        proportion_edges = np.arange(1, outer_bins, dtype=np.float64) / outer_bins
        families.append(
            Family(
                path,
                total_rows,
                cond,
                aggs,
                count_edges,
                proportion_edges,
                offsets,
            )
        )
    return families


def _lookup_condition_bins(max_condition_bins: int) -> int:
    """Candidate cuts of a numeric lookup column before refinement.

    A quarter of ``max_condition_bins`` (at least 2): every lookup column adds
    conditions to its family's scan, and refinement still moves the chosen cut
    to the exact best value.
    """
    return max(2, max_condition_bins // 4)


def _levels(
    values: np.ndarray, missing: np.ndarray, block_rows: np.ndarray
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.unsignedinteger[Any]]]:
    """Sorted distinct values of the rows ``block_rows`` and each row's index.

    Missing values are the last level, NaN.
    """
    present = ~missing & ~np.isnan(values)
    distinct, inverse = np.unique(values[present], return_inverse=True)
    block_codes = np.full(len(values), len(distinct), dtype=np.int64)
    block_codes[present] = inverse
    row_codes = block_codes[block_rows]
    # Keep only the values of rows that some sample reaches.
    used = np.zeros(len(distinct) + 1, dtype=bool)
    used[row_codes] = True
    used[-1] = True
    remap = np.cumsum(used) - 1
    levels = np.append(distinct, np.nan)[used]
    return levels, remap[row_codes].astype(code_dtype(len(levels)))


def _condition_columns(table: TableSchema) -> list[ColumnSchema]:
    """Feature columns of ``table`` on which conditions can be learned."""
    return [
        c
        for c in table.feature_columns()
        if c.semantic_type in {"numeric", "categorical", "boolean"}
    ]


def take_rows(validated: ValidatedX, rows: np.ndarray) -> ValidatedX:
    """Keep the samples ``rows`` of ``validated``, in that order."""
    return replace(
        validated,
        n_samples=len(rows),
        keys=None if validated.keys is None else [k[rows] for k in validated.keys],
        key_missing=None
        if validated.key_missing is None
        else validated.key_missing[rows],
        cutoff=None if validated.cutoff is None else validated.cutoff[rows],
        features=[
            replace(raw, values=raw.values[rows], missing=raw.missing[rows])
            for raw in validated.features
        ],
    )
