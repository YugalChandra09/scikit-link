"""Data exchanged between estimators and evaluation backends."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from sklink.database import Database
from sklink.expressions import Expression, Path

__all__ = [
    "Backend",
    "ChildBlock",
    "FeatureBlock",
    "Population",
    "ResolvedPopulation",
    "Session",
    "Visibility",
]


@dataclass(frozen=True)
class Visibility:
    """Which rows a sample may read.

    Parameters
    ----------
    time : bool, default=False
        Temporal mode: rows of tables with a time column are visible only
        before the sample's cutoff. ``False`` is the static default.
    allow_reverse_paths : bool, default=False
        Allow paths that come back down from a shared table to rows of other
        entities.
    include_cutoff : bool, default=False
        In temporal mode, also show rows whose time equals the cutoff.
    """

    time: bool = False
    allow_reverse_paths: bool = False
    include_cutoff: bool = False


@dataclass(frozen=True, eq=False)
class Population:
    """Samples to evaluate: the entity key of each sample and its optional cutoff.

    Parameters
    ----------
    keys : sequence of ndarray
        One array per key column, in the order of the entity's primary key.
    missing : ndarray of bool
        Samples whose key has a missing component.
    cutoff : ndarray of int64 or None
        Cutoff of each sample in nanoseconds since the epoch (UTC).
    """

    keys: Sequence[np.ndarray]
    missing: np.ndarray
    cutoff: np.ndarray | None = None

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self.missing)


@dataclass(frozen=True, eq=False)
class ResolvedPopulation:
    """Samples mapped to distinct (entity row, cutoff) groups.

    Samples with the same entity and cutoff share a group and are computed once.
    ``token`` identifies the entity and the groups (rows and cutoffs, in group
    order): backends key cached values by it, so equal tokens must mean equal
    groups.
    """

    entity: str
    sample_to_group: np.ndarray
    group_row: np.ndarray
    group_cutoff: np.ndarray | None
    unknown: np.ndarray
    token: str

    @property
    def n_groups(self) -> int:
        """Number of distinct groups."""
        return len(self.group_row)

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self.sample_to_group)


@dataclass(frozen=True, eq=False)
class FeatureBlock:
    """Values of several expressions, one row per sample.

    ``values[name]`` is ``float64`` with ``NaN`` where ``masks[name]`` is true.
    Categorical results are integer codes into ``categories[name]``.
    """

    values: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    categories: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class ChildBlock:
    """Rows reached through a path, grouped by group in CSR layout.

    ``offsets[g]:offsets[g + 1]`` are the rows of group ``g``; ``group`` repeats
    that information per row. Column arrays are aligned with the rows:
    ``float64`` values (codes for categorical columns, seconds for datetimes)
    with ``masks`` marking missing values.
    """

    offsets: np.ndarray
    group: np.ndarray
    rows: np.ndarray
    columns: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    categories: dict[str, np.ndarray] = field(default_factory=dict)


class Session(Protocol):
    """An open evaluation context on one database."""

    def resolve_population(
        self, entity: str, population: Population, visibility: Visibility
    ) -> ResolvedPopulation:
        """Map samples to entity rows and distinct groups."""

    def evaluate(
        self,
        expressions: Sequence[Expression],
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> FeatureBlock:
        """Evaluate expressions for every sample.

        A condition with a non-empty :attr:`~sklink.expressions.Condition.lookup`
        reads its column on the row reached by those to_one hops, visible at
        the group's cutoff, and is a missing value where there is none.
        """

    def evaluate_groups(
        self,
        expressions: Sequence[Expression],
        resolved: ResolvedPopulation,
        visibility: Visibility,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Evaluate expressions once per group: values, masks and categories.

        Callers must not write to the returned arrays: a backend may share
        them with other callers through its cache.
        """

    def child_block(
        self,
        path: Path,
        columns: Sequence[str],
        resolved: ResolvedPopulation,
        visibility: Visibility,
        *,
        lookup: Path | None = None,
    ) -> ChildBlock:
        """Rows reached through ``path`` for every group, with some columns.

        With a non-empty ``lookup`` (to_one hops from the last table), the
        columns belong to the row each row reaches through it; rows without a
        visible such row have missing values. The rows and their order do not
        depend on ``lookup``.
        """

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
        """Statistics of a column over the rows reachable from the population.

        With ``lookup``, of a column of the row each reachable row reaches by
        those to_one hops, counted once per reachable row.
        """

    def close(self) -> None:
        """Release resources."""

    def __enter__(self) -> "Session":
        """Enter a ``with`` block; the session closes on exit."""

    def __exit__(self, *exc: object) -> None:
        """Close the session."""


class Backend(Protocol):
    """Factory of sessions; registered under a name."""

    name: str

    def open(self, database: Database, *, n_threads: int = 1) -> Session:
        """Open a session on ``database``."""
