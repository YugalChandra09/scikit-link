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
    Condition,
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
    "rank_categories",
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
    """A numeric column aggregated with ``sum`` and ``mean`` under conditions.

    Values are held per row or, for a column with few distinct values such as
    one of a parent table that many rows reach, as the distinct values and the
    index of each row's (``level_codes``).
    """

    name: str
    values: npt.NDArray[np.float64]  # per row or per level, 0 where missing
    present: npt.NDArray[np.bool_]  # per row or per level
    mean_edges: np.ndarray
    sum_edges: np.ndarray
    level_codes: npt.NDArray[np.unsignedinteger[Any]] | None = None

    def take(self, rows: np.ndarray) -> npt.NDArray[np.float64]:
        """Return the values of the rows ``rows``, 0 where missing."""
        at = rows if self.level_codes is None else self.level_codes[rows]
        out: npt.NDArray[np.float64] = self.values[at]
        return out

    def take_present(self, rows: np.ndarray) -> npt.NDArray[np.bool_]:
        """Return whether the rows ``rows`` have a value."""
        at = rows if self.level_codes is None else self.level_codes[rows]
        out: npt.NDArray[np.bool_] = self.present[at]
        return out

    def raw(self, rows: np.ndarray) -> npt.NDArray[np.float64]:
        """Return the values of the rows ``rows``, NaN where missing."""
        at = rows if self.level_codes is None else self.level_codes[rows]
        out: npt.NDArray[np.float64] = np.where(
            self.present[at], self.values[at], np.nan
        )
        return out


@dataclass(frozen=True, eq=False)
class RowCategories:
    """Database category of every row of a column, before it is ranked."""

    codes: npt.NDArray[np.unsignedinteger[Any]]  # per row; ``len(labels)``: missing
    labels: np.ndarray  # database labels
    max_bins: int  # candidate cuts of the ranks
    # Every distinct (sample, category) pair of the rows and the entity of its
    # sample, which count the entities that reach each category under any
    # sample weights.
    pair_samples: npt.NDArray[np.signedinteger[Any]]
    pair_codes: npt.NDArray[np.signedinteger[Any]]
    pair_entities: npt.NDArray[np.signedinteger[Any]]
    # Entities that reach each category when every sample weighs (the usual
    # case of a boosting iteration): counted once, not at every ranking.
    reached_all: npt.NDArray[np.int64] | None = None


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
    # A categorical column whose categories are ranked by the mean target of
    # the rows that have them: its numeric values are ranks, and a cut on them
    # is the set of categories on one side (see ``ranked_condition``).
    # ``ranked`` holds the labels in rank order, ``categories`` what ranks
    # them again on other sample weights (see :func:`rank_categories`).
    ranked: np.ndarray | None = None
    categories: RowCategories | None = None
    # Conditions of ``ranked_condition`` by side and cut: a condition on many
    # categories is costly to build, and nodes ask for the same cuts again.
    _conditions: dict[tuple[str, int], Condition] = field(
        default_factory=dict, init=False, repr=False
    )

    def ranked_condition(self, op: str, threshold: float) -> Condition:
        """Return the ``in`` condition equivalent to ``rank <op> threshold``."""
        assert self.ranked is not None
        split = int(np.floor(threshold)) + 1
        condition = self._conditions.get((op, split))
        if condition is None:
            chosen = self.ranked[:split] if op == "<=" else self.ranked[split:]
            values = tuple(v.item() if isinstance(v, np.generic) else v for v in chosen)
            condition = Condition(self.name, "in", values, self.lookup)
            self._conditions[(op, split)] = condition
        return condition

    def raw(self, rows: np.ndarray) -> npt.NDArray[np.float64]:
        """Numeric values of the rows ``rows``, NaN where missing."""
        if self.source is None:
            assert self.levels is not None
            assert self.level_codes is not None
            out: npt.NDArray[np.float64] = self.levels[self.level_codes[rows]]
            return out
        return self.source.raw(rows)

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
    # Mean sample weight per distinct sample (see _distinct_samples): weights
    # divided by it are the same for any scale of the sample weights.
    weight_unit: float = 1.0
    # Same id for samples with the same entity, cutoff and sample features,
    # as repeated rows are (None: every sample is distinct).
    sample_groups: npt.NDArray[np.int64] | None = None
    # Per base feature, the categories that fewer than _RANK_MIN_ENTITIES
    # training entities reach, which best_categorical_split does not order
    # (None for a numeric feature; empty when no two samples share an entity).
    sparse_categories: tuple[npt.NDArray[np.bool_] | None, ...] = ()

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


def _distinct_samples(
    sample_matrix: np.ndarray,
    groups: np.ndarray | None,
    sample_weight: np.ndarray | None,
) -> tuple[npt.NDArray[np.int64], float]:
    """Id of every distinct sample, and the total sample weight per id.

    Two samples are the same when they have the same entity, cutoff and
    sample features, as repeated rows do. Sizes divided by the unit do not
    change when every weight is scaled, and with integer weights they sum,
    over any set of samples, to what repeated rows sum to; without weights or
    repeated rows the unit is 1. ``groups`` is the (entity, cutoff) group of
    every sample.
    """
    n = sample_matrix.shape[0]
    if groups is None:
        key = np.ascontiguousarray(sample_matrix, dtype=np.float64)
    else:
        key = np.ascontiguousarray(
            np.column_stack((sample_matrix, np.asarray(groups, dtype=np.float64))),
            dtype=np.float64,
        )
    if n == 0 or key.shape[1] == 0:
        ids = np.zeros(n, dtype=np.int64)
    else:
        # Rows compare by their bytes, so that missing values are equal.
        rows = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1])))
        ids = np.unique(rows.ravel(), return_inverse=True)[1].astype(np.int64)
    distinct = int(ids.max(initial=-1)) + 1
    total = float(n if sample_weight is None else np.sum(sample_weight))
    return ids, total / distinct if total > 0 and distinct > 0 else 1.0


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
    target: np.ndarray | None = None,
) -> TrainingData:
    """Evaluate, bin and materialize everything a tree needs for ``fit``.

    ``validated`` holds only the samples with positive weight, so that rows of
    weight zero leave no trace in what is learned. Quantiles of per-sample
    values are weighted by ``sample_weight``; candidate cuts of condition
    columns are quantiles of the related rows the samples reach. Condition
    columns include those that the rows of a path look up up to
    ``max_lookup_depth`` many-to-one hops away (see
    :func:`~sklink.expressions.enumerate_lookups`), whose columns are also
    unconditioned base aggregates. With a ``target`` (one value per sample,
    see :func:`~sklink.tree._classes.ranking_target`), a categorical condition
    column with more than ``max_categories`` categories also gets a ranked
    copy whose cuts are sets of categories (see :func:`_ranked_column`).
    """
    sample_matrix, sample_categorical = estimator._sample_matrix(validated)
    sample_groups, unit = _distinct_samples(
        sample_matrix,
        None if resolved is None else resolved.sample_to_group,
        sample_weight,
    )
    # Ranking smooths in rows of unit weight (see _rank).
    rank_weight = (
        np.full(validated.n_samples, 1.0 / unit)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64) / unit
    )
    base_expressions: list[Expression] = [
        SampleFeature(n) for n in validated.feature_names
    ]
    related_columns: list[np.ndarray] = []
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
            max_lookup_depth=max_lookup_depth,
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
            related_columns.append(column)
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
                target=target,
                rank_weight=rank_weight,
            )
    n = validated.n_samples
    n_base = len(base_expressions)
    value_matrix = (
        np.column_stack((sample_matrix, *related_columns))
        if related_columns
        else sample_matrix
    )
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
        weight_unit=unit,
        sample_groups=sample_groups,
        sparse_categories=_sparse_categories(
            resolved, validated, code_columns, base, sample_weight
        ),
    )


def _sparse_categories(
    resolved: ResolvedPopulation | None,
    validated: ValidatedX,
    code_columns: list[np.ndarray],
    base: list[BaseFeature],
    sample_weight: np.ndarray | None,
) -> tuple[npt.NDArray[np.bool_] | None, ...]:
    """``TrainingData.sparse_categories``.

    The samples of one entity at several cutoffs share its rows and, often,
    its target, so a column with one value per entity, such as a name, would
    otherwise give a split that sorts the entities by their target through
    their samples and only memorizes them. Entities, not samples, as
    categories are ranked (``_RANK_MIN_ENTITIES``): an entity counts once,
    among the samples of positive weight, so that integer weights act as
    repeated rows. A key that is not in the entity table is an entity too.
    """
    if resolved is None or not any(feature.categorical for feature in base):
        return ()
    entity = _sample_entity(resolved, validated)
    if sample_weight is not None:
        positive = np.asarray(sample_weight) > 0
        entity = entity[positive]
    else:
        positive = None
    out: list[npt.NDArray[np.bool_] | None] = []
    for feature, code in zip(base, code_columns, strict=True):
        if not feature.categorical:
            out.append(None)
            continue
        # The missing code is the last one; codes in the low part of a pair.
        stride = len(feature.vocabulary) + 1
        kept = code if positive is None else code[positive]
        pairs = np.unique(entity * stride + kept)
        reached = np.bincount(pairs % stride, minlength=stride)[: stride - 1]
        out.append(reached < _RANK_MIN_ENTITIES)
    return tuple(out)


def _sample_entity(
    resolved: ResolvedPopulation, validated: ValidatedX
) -> npt.NDArray[np.int64]:
    """Entity of each sample: its row, or a number per key not in the table.

    Samples without a key (a missing key) count as an entity each.
    """
    rows = resolved.group_row[resolved.sample_to_group]
    entity: npt.NDArray[np.int64] = rows.astype(np.int64)
    unknown = np.flatnonzero(entity < 0)
    if unknown.size == 0:
        return entity
    parts = [
        np.unique(key[unknown], return_inverse=True)[1].reshape(-1)
        for key in validated.keys or []
    ]
    if validated.key_missing is not None:
        missing = validated.key_missing[unknown]
        parts.append(np.where(missing, np.arange(unknown.size), -1))
    if parts:
        ids = np.unique(np.stack(parts, axis=1), axis=0, return_inverse=True)[1]
        ids = ids.reshape(-1).astype(np.int64)
    else:
        ids = np.arange(unknown.size, dtype=np.int64)
    entity[unknown] = int(entity.max(initial=-1)) + 1 + ids
    return entity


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
    target: np.ndarray | None = None,
    rank_weight: np.ndarray | None = None,
) -> list[Family]:
    assert estimator.entity is not None
    schema = database.schema
    outer_bins = max(2, min(max_bins, 64))
    sample_entity = resolved.group_row[resolved.sample_to_group].astype(np.int64)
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
        block = session.child_block(path, [], resolved, visibility)
        row_sample, block_rows = _expand_rows(block.offsets, resolved.sample_to_group)
        total_rows = np.bincount(row_sample, minlength=resolved.n_samples).astype(
            np.float64
        )
        cond: list[CondColumn] = []
        aggs: list[AggColumn] = []
        for lookup, columns in [(Path(), usable), *lookups]:
            for column in columns:
                # One column at a time: a block of every column of a large
                # relationship would hold them all in float64 at once.
                block = session.child_block(
                    path,
                    [column.name],
                    resolved,
                    visibility,
                    **lookup_keywords(lookup),
                )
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
                    if column.semantic_type == "categorical" and target is not None:
                        n_labels = len(db_labels)
                        row_codes = np.where(missing, n_labels, values).astype(
                            code_dtype(n_labels + 1)
                        )[block_rows]
                        ranked = _ranked_column(
                            column.name,
                            lookup,
                            row_codes,
                            db_labels,
                            max_condition_bins,
                            row_sample,
                            target,
                            rank_weight,
                            max_categories=max_categories,
                            sample_entity=sample_entity,
                        )
                        if ranked is not None:
                            cond.append(ranked)
                    continue
                reachable = values[~missing]
                # Sorted once for the edges, the levels and the aggregate.
                distinct = np.unique(reachable[~np.isnan(reachable)])
                agg: AggColumn | None = None
                levels: np.ndarray | None = None
                level_codes: np.ndarray | None = None
                if lookup.hops:
                    # Conditions only: aggregating a looked-up column would need
                    # a name for it, and a longer path already aggregates it.
                    levels, level_codes = _levels(values, missing, block_rows, distinct)
                else:
                    agg = _agg_column(
                        column.name,
                        values,
                        missing,
                        block_rows,
                        row_sample,
                        resolved.n_samples,
                        reachable,
                        distinct,
                        outer_bins,
                        sample_weight,
                    )
                    aggs.append(agg)
                edges = make_edges(
                    reachable,
                    _lookup_condition_bins(max_condition_bins)
                    if lookup.hops
                    else max_condition_bins,
                    distinct=distinct,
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


def _agg_column(
    name: str,
    values: np.ndarray,
    missing: np.ndarray,
    block_rows: np.ndarray,
    row_sample: np.ndarray,
    n_samples: int,
    reachable: np.ndarray,
    distinct: np.ndarray,
    outer_bins: int,
    sample_weight: np.ndarray | None,
) -> AggColumn:
    """Return the aggregated column of the rows ``block_rows`` of a block.

    Held as levels when its distinct values fit two-byte codes and are at most
    a quarter of the rows: a row then takes one or two bytes instead of 9.
    """
    level_codes: np.ndarray | None = None
    n_distinct = len(distinct)
    if len(block_rows) >= 4 * (n_distinct + 1) and n_distinct < np.iinfo(np.uint16).max:
        levels, level_codes = _levels(values, missing, block_rows, distinct)
        present = ~np.isnan(levels)
        stored = np.where(present, levels, 0.0)
        row_values = stored[level_codes]
    else:
        row_values = np.where(missing, 0.0, values)[block_rows]
        present = ~missing[block_rows]
        stored = row_values
    sums = np.bincount(row_sample, weights=row_values, minlength=n_samples)
    return AggColumn(
        name,
        stored,
        present,
        make_edges(reachable, outer_bins, distinct=distinct),
        np.unique(np.append(make_edges(sums, outer_bins, sample_weight), 0.0)),
        level_codes,
    )


_RANK_SMOOTHING = 50.0
# Categories reached by fewer entities are not ranked. Smoothing moves the
# statistic of a rare category towards the mean but keeps it on the side of
# its own samples' targets, so a column whose categories each belong to one
# entity (an identifier) would otherwise sort the training samples by their
# own target and give a split that only memorizes them. Entities, not
# samples: the samples of one entity at several cutoffs share its rows and,
# often, its target.
_RANK_MIN_ENTITIES = 5


def _ranked_column(
    name: str,
    lookup: Path,
    codes: npt.NDArray[np.unsignedinteger[Any]],
    labels: np.ndarray,
    max_bins: int,
    row_sample: np.ndarray,
    target: np.ndarray,
    sample_weight: np.ndarray | None,
    *,
    max_categories: int,
    sample_entity: npt.NDArray[np.int64],
) -> CondColumn | None:
    """Categories of a high-cardinality column ranked by their mean target.

    Only for columns with more categories among the reachable rows than the
    ``max_categories`` that get ``==`` conditions (see :func:`_rank`).
    ``codes`` holds the category of every row, ``len(labels)`` where missing,
    and ``sample_entity`` the entity row of every sample.
    """
    n_labels = len(labels)
    present = np.bincount(codes, minlength=n_labels + 1)[:n_labels]
    if np.count_nonzero(present) <= max_categories:
        return None
    stride = n_labels + 1
    pairs = np.unique(row_sample.astype(np.int64) * stride + codes)
    pair_samples = pairs // stride
    # Samples, categories and entity rows nearly always fit 32 bits, which
    # halves the largest arrays of a ranked column.
    largest = max(len(sample_entity), stride, int(sample_entity.max(initial=0)) + 1)
    dtype = np.int32 if largest < np.iinfo(np.int32).max else np.int64
    categories = RowCategories(
        codes,
        labels,
        max_bins,
        pair_samples.astype(dtype),
        (pairs % stride).astype(dtype),
        sample_entity[pair_samples].astype(dtype),
    )
    every = np.ones(len(pair_samples), dtype=bool)
    categories = replace(categories, reached_all=_reached(categories, every))
    return _rank(name, lookup, categories, row_sample, target, sample_weight)


def _reached(
    categories: RowCategories, positive: npt.NDArray[np.bool_]
) -> npt.NDArray[np.int64]:
    """Distinct entities of the ``positive`` (sample, category) pairs, per category."""
    n_labels = len(categories.labels)
    stride = n_labels + 1
    entity_pairs = np.unique(
        categories.pair_entities[positive].astype(np.int64) * stride
        + categories.pair_codes[positive]
    )
    return np.bincount(entity_pairs % stride, minlength=stride)[:n_labels]


def _rank(
    name: str,
    lookup: Path,
    categories: RowCategories,
    row_sample: np.ndarray,
    target: np.ndarray,
    sample_weight: np.ndarray | None,
) -> CondColumn | None:
    """Condition column of the ranks of the categories by their mean target.

    Each category's statistic is the mean target of the samples of its rows,
    weighted by ``sample_weight`` and shrunk towards the overall mean by
    ``_RANK_SMOOTHING`` rows of weight 1, so that rare categories rank in the
    middle. The weights are in units of ``TrainingData.weight_unit``, so
    that their scale changes nothing. Ties
    are broken by label order. Categories that the samples of positive
    weight of fewer than ``_RANK_MIN_ENTITIES`` distinct entities reach are
    not ranked: their rows are missing. An entity counts once whatever its
    weight, so integer weights rank as repeated rows do. ``None`` when fewer
    than two categories are ranked.
    """
    codes = categories.codes
    n_labels = len(categories.labels)
    y = np.asarray(target, dtype=np.float64)
    if sample_weight is None:
        sample_w = np.ones(y.size)
        weight = np.ones(row_sample.size)
    else:
        sample_w = np.asarray(sample_weight, dtype=np.float64)
        weight = sample_w[row_sample]
    # The missing rows fall in the extra last bin.
    count = np.bincount(codes, weights=weight, minlength=n_labels + 1)[:n_labels]
    positive = sample_w[categories.pair_samples] > 0
    if categories.reached_all is not None and positive.all():
        reached = categories.reached_all
    else:
        reached = _reached(categories, positive)
    present = np.flatnonzero((count > 0) & (reached >= _RANK_MIN_ENTITIES))
    prior = float(np.average(y, weights=sample_w)) if sample_w.sum() > 0 else 0.0
    sums = weight * y[row_sample]
    total = np.bincount(codes, weights=sums, minlength=n_labels + 1)[:n_labels]
    stat = ((total + _RANK_SMOOTHING * prior) / (count + _RANK_SMOOTHING))[present]
    # Twelve significant digits: sums in another row order must not reorder
    # categories whose statistics are equal.
    scale = float(np.max(np.abs(stat), initial=0.0))
    if scale > 0:
        stat = np.round(stat, 12 - int(np.ceil(np.log10(scale))))
    order = present[np.lexsort((present, stat))]
    rank_of = np.full(n_labels + 1, np.nan)
    rank_of[order] = np.arange(order.size, dtype=np.float64)
    ranks = rank_of[codes]  # missing and unranked rows read NaN
    # Rows weigh as much as their sample, as repeated rows would.
    edges = make_edges(ranks, categories.max_bins, weight)
    if edges.size == 0:
        return None
    levels = np.append(np.arange(order.size, dtype=np.float64), np.nan)
    level_codes = np.where(np.isnan(ranks), order.size, ranks).astype(
        code_dtype(order.size + 1)
    )
    return CondColumn(
        name,
        False,
        bin_values(ranks, edges),
        len(edges) + 1,
        edges,
        None,
        lookup,
        levels,
        level_codes,
        ranked=categories.labels[order],
        categories=categories,
    )


def rank_categories(
    data: TrainingData, target: np.ndarray, sample_weight: np.ndarray
) -> TrainingData:
    """Training data whose ranked columns rank their categories on new weights.

    ``target`` and ``sample_weight`` hold one value per training sample, the
    weights in units of ``data.weight_unit`` (or draw counts). A
    forest ranks the categories on the samples drawn for each tree, so that
    the samples a tree leaves out (its out-of-bag samples) do not take part
    in what it learns. Returns ``data`` itself when nothing is ranked.
    """
    families: list[Family] = []
    changed = False
    for family in data.families:
        if not any(c.categories is not None for c in family.cond):
            families.append(family)
            continue
        changed = True
        row_sample = np.repeat(
            np.arange(data.n_samples, dtype=np.int64), np.diff(family.offsets)
        )
        cond: list[CondColumn] = []
        for column in family.cond:
            if column.categories is not None:
                ranked = _rank(
                    column.name,
                    column.lookup,
                    column.categories,
                    row_sample,
                    target,
                    sample_weight,
                )
                if ranked is None:
                    continue
                column = ranked
            cond.append(column)
        families.append(replace(family, cond=cond))
    return replace(data, families=families) if changed else data


def _lookup_condition_bins(max_condition_bins: int) -> int:
    """Candidate cuts of a numeric lookup column before refinement.

    A quarter of ``max_condition_bins`` (at least 2): every lookup column adds
    conditions to its family's scan, and refinement still moves the chosen cut
    to the exact best value.
    """
    return max(2, max_condition_bins // 4)


def _levels(
    values: np.ndarray,
    missing: np.ndarray,
    block_rows: np.ndarray,
    distinct: np.ndarray,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.unsignedinteger[Any]]]:
    """Sorted distinct values of the rows ``block_rows`` and each row's index.

    ``distinct`` holds the sorted distinct present values of the block.
    Missing values are the last level, NaN.
    """
    present = ~missing & ~np.isnan(values)
    block_codes = np.full(len(values), len(distinct), dtype=np.int64)
    block_codes[present] = np.searchsorted(distinct, values[present])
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
