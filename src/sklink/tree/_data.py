"""Training data of a relational tree, computed once per fit.

The expensive work happens here, before any node is grown: evaluating the
unconditioned expressions for every training sample, binning them, and
materializing the related rows of every one-to-many path with their condition
columns already binned. A forest builds this once and shares it, read-only,
between its trees.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink._base import RelationalMixin, encode_labels
from sklink.database import Database
from sklink.engine import ResolvedPopulation, Session, Visibility
from sklink.expressions import Expression, Path, SampleFeature, enumerate_paths
from sklink.tree._binning import bin_values, make_edges
from sklink.utils.validation import ValidatedX

__all__ = [
    "AggColumn",
    "BaseFeature",
    "CondColumn",
    "Family",
    "TrainingData",
    "build_training_data",
]


@dataclass(frozen=True, eq=False)
class BaseFeature:
    """A candidate feature with a fixed value per sample."""

    expression: Expression
    categorical: bool
    edges: np.ndarray  # numeric thresholds (empty for categorical)
    vocabulary: np.ndarray  # categorical labels (empty for numeric)


@dataclass(frozen=True, eq=False)
class CondColumn:
    """A column of the last table of a path on which conditions are learned."""

    name: str
    categorical: bool
    codes: npt.NDArray[np.uint16]  # per row; ``n_codes`` means missing or unused
    n_codes: int
    edges: np.ndarray  # numeric: thresholds; categorical: labels
    values: npt.NDArray[np.float64] | None = None  # numeric: raw value per row


@dataclass(frozen=True, eq=False)
class AggColumn:
    """A numeric column aggregated with ``sum`` and ``mean`` under conditions."""

    name: str
    values: npt.NDArray[np.float64]  # 0 where missing
    present: npt.NDArray[np.bool_]
    mean_edges: np.ndarray
    sum_edges: np.ndarray


@dataclass(frozen=True, eq=False)
class Family:
    """Rows reached through one path for every training sample."""

    path: Path
    row_sample: npt.NDArray[np.int64]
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
    codes: npt.NDArray[np.uint16]  # (n_samples, n_base)
    missing_codes: npt.NDArray[np.int64]  # (n_base,)
    families: list[Family] = field(default_factory=list)
    entity: str | None = None
    visibility: Visibility = field(default_factory=Visibility)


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
) -> TrainingData:
    """Evaluate, bin and materialize everything a tree needs for ``fit``."""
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
            )
    n = validated.n_samples
    n_base = len(base_expressions)
    value_matrix = np.column_stack(columns) if columns else np.empty((n, 0))
    codes = np.empty((n, n_base), dtype=np.uint16)
    missing_codes = np.empty(n_base, dtype=np.int64)
    base: list[BaseFeature] = []
    for j, expression in enumerate(base_expressions):
        column = value_matrix[:, j]
        if categorical[j]:
            vocab = vocabularies[j]
            code = np.where(np.isnan(column), len(vocab), column)
            codes[:, j] = code.astype(np.uint16)
            missing_codes[j] = len(vocab)
            base.append(BaseFeature(expression, True, np.empty(0), vocab))
        else:
            edges = make_edges(column, max_bins)
            codes[:, j] = bin_values(column, edges)
            missing_codes[j] = len(edges) + 1
            base.append(BaseFeature(expression, False, edges, np.empty(0)))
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
        usable = [
            c
            for c in table.feature_columns()
            if c.semantic_type in {"numeric", "categorical", "boolean"}
        ]
        if not usable:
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
        for column in usable:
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
                    )
                    db_labels = block.categories[column.name]
                    rank = encode_labels(
                        db_labels, np.zeros(len(db_labels), dtype=bool), labels
                    )
                    rank = np.where(np.isnan(rank), len(labels), rank).astype(np.int64)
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
                        codes_all[block_rows].astype(np.uint16),
                        len(labels),
                        labels,
                    )
                )
            else:
                reachable = values[~missing]
                raw = np.where(missing, np.nan, values)[block_rows]
                edges = make_edges(reachable, max_condition_bins)
                if edges.size:
                    codes = bin_values(raw, edges)
                    cond.append(
                        CondColumn(
                            column.name, False, codes, len(edges) + 1, edges, raw
                        )
                    )
                row_values = np.where(missing, 0.0, values)[block_rows]
                present = ~missing[block_rows]
                sums = np.bincount(
                    row_sample, weights=row_values, minlength=resolved.n_samples
                )
                aggs.append(
                    AggColumn(
                        column.name,
                        row_values,
                        present,
                        make_edges(reachable, outer_bins),
                        np.unique(np.append(make_edges(sums, outer_bins), 0.0)),
                    )
                )
        if not cond:
            continue
        max_count = float(total_rows.max()) if total_rows.size else 0.0
        small = np.arange(int(min(max_count, 16)), dtype=np.float64) + 0.5
        count_edges = np.unique(
            np.concatenate((small, make_edges(total_rows, outer_bins)))
        )
        offsets = np.concatenate(([0], np.cumsum(total_rows))).astype(np.int64)
        proportion_edges = np.arange(1, outer_bins, dtype=np.float64) / outer_bins
        families.append(
            Family(
                path,
                row_sample,
                total_rows,
                cond,
                aggs,
                count_edges,
                proportion_edges,
                offsets,
            )
        )
    return families
