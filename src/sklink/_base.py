"""Machinery shared by every relational estimator.

The mixin turns ``X`` into a resolved population, evaluates expressions through
the engine and encodes categorical values with vocabularies learned in ``fit``.
Estimators keep their own ``__init__`` with explicit parameters, as scikit-learn
requires; this module only holds behavior.
"""

import fnmatch
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink._config import get_config
from sklink._metadata import __version__
from sklink.database import Database, Schema, TableSchema
from sklink.database._columns import RawColumn
from sklink.engine import (
    Population,
    ResolvedPopulation,
    Session,
    Visibility,
    get_backend,
)
from sklink.exceptions import (
    InconsistentVersionWarning,
    LeakageWarning,
    SchemaError,
    SklinkWarning,
    UnknownEntityError,
    VisibilityError,
    _warn,
)
from sklink.expressions import (
    Aggregate,
    Condition,
    Expression,
    Path,
    SampleFeature,
    Window,
    enumerate_expressions,
    enumerate_lookups,
    enumerate_paths,
    output_type,
)
from sklink.primitives import get_primitive
from sklink.utils._dates import to_nanoseconds
from sklink.utils.validation import ValidatedX, check_database, check_relational_X

__all__ = ["RelationalMixin", "VersionedStateMixin", "encode_labels", "lookup_keywords"]


def lookup_keywords(lookup: Path) -> dict[str, Any]:
    """Keyword arguments that pass ``lookup`` to a :class:`Session` method.

    Empty without hops, so that a backend written before lookups existed,
    whose methods take no ``lookup``, keeps working when none is used.
    """
    return {"lookup": lookup} if lookup.hops else {}


def encode_labels(
    values: np.ndarray, missing: np.ndarray, vocabulary: np.ndarray
) -> npt.NDArray[np.float64]:
    """Codes of ``values`` in a sorted ``vocabulary``; ``NaN`` if missing or unknown."""
    out = np.full(len(values), np.nan)
    if vocabulary.size == 0:
        return out
    present = ~missing
    lookup = {label: i for i, label in enumerate(vocabulary.tolist())}
    out[present] = [lookup.get(v, np.nan) for v in values[present].tolist()]
    return out


def _labels(raw: RawColumn) -> np.ndarray:
    """Labels of a sample feature column treated as categorical."""
    present = raw.values[~raw.missing]
    if raw.hint == "object" and any(not isinstance(v, str) for v in present):
        # Mixed objects are compared by their string form, as documented.
        return np.asarray([str(v) for v in raw.values], dtype=object)
    return raw.values


def _is_position(key: Any) -> bool:
    """Whether ``key`` gives any of its columns by integer position.

    ``key`` has already been validated: ``None``, a name, a position or a
    sequence of them (a list, a tuple or an array).
    """
    scalar = key is None or isinstance(key, str | int | np.integer)
    parts = [key] if scalar else list(key)
    return any(
        isinstance(p, int | np.integer) and not isinstance(p, bool) for p in parts
    )


def _sample_kind(raw: RawColumn) -> str:
    if raw.hint in {"numeric", "boolean"}:
        return "numeric"
    if raw.hint == "datetime":
        return "datetime"
    if raw.hint == "object":
        present = raw.values[~raw.missing]
        if all(
            isinstance(v, int | float | bool | np.number | np.bool_) for v in present
        ):
            return "numeric"
    return "categorical"


class VersionedStateMixin:
    """Keep the version of scikit-link in the pickled state of an estimator.

    scikit-learn stamps its version only on its own estimators, so a model of
    this package saved by one version would load silently in another. Goes
    left of ``BaseEstimator``. A state without the version loads silently.
    """

    def __getstate__(self) -> dict[str, Any]:
        state: dict[str, Any] = super().__getstate__()  # type: ignore[assignment]
        return {**state, "_sklink_version": __version__}

    def __setstate__(self, state: dict[str, Any]) -> None:
        saved = state.pop("_sklink_version", None)
        if saved is not None and saved != __version__:
            _warn(
                InconsistentVersionWarning(
                    estimator_name=type(self).__name__,
                    current_version=__version__,
                    original_version=saved,
                ),
                InconsistentVersionWarning,
            )
        super().__setstate__(state)  # type: ignore[misc]


class RelationalMixin(VersionedStateMixin):
    """Helpers for estimators whose ``X`` is a population table.

    Subclasses define the parameters ``database``, ``entity``, ``key``,
    ``time``, ``allow_reverse_paths`` and ``handle_unknown_entity``.
    """

    database: Database | None
    schema_: Schema | None
    entity: str | None
    key: Any
    time: Any
    allow_reverse_paths: bool
    handle_unknown_entity: str

    # ------------------------------------------------------------ validation
    def _check_params_relational(self) -> Database | None:
        if self.handle_unknown_entity not in {"error", "empty"}:
            raise ValueError(
                "handle_unknown_entity must be 'error' or 'empty', got "
                f"{self.handle_unknown_entity!r}."
            )
        if self.database is None:
            return None
        if self.entity is None:
            raise ValueError("entity is required when a database is given.")
        return check_database(self.database, entity=self.entity)

    def _validate_X(self, X: Any, *, reset: bool) -> tuple[ValidatedX, Database | None]:
        database = self._check_params_relational()
        validated = check_relational_X(
            self,
            X,
            reset=reset,
            database=database,
            # In flat mode these must be None; check_relational_X says so.
            entity=self.entity,
            key=self.key,
            time=self.time,
        )
        if not reset and database is not None and self.schema_ is not None:
            missing = self.schema_.missing_from(database.schema)
            if missing:
                raise SchemaError(
                    "The database lacks what the model uses: "
                    + "; ".join(missing)
                    + "."
                )
        return validated, database

    def _visibility(self) -> Visibility:
        return Visibility(
            time=self.time is not None,
            allow_reverse_paths=bool(self.allow_reverse_paths),
        )

    def _warn_visibility(self, database: Database) -> None:
        if self.allow_reverse_paths and self.time is None:
            _warn(
                "allow_reverse_paths=True lets a sample read rows of other entities "
                "through shared tables; without a cutoff (time=...) this can leak "
                "labels between training and test samples.",
                LeakageWarning,
            )
        if self.time is not None:
            assert self.entity is not None
            schema = database.schema
            untimed: set[str] = set()
            for path in enumerate_paths(
                schema,
                entity=self.entity,
                max_relationship_depth=getattr(self, "max_relationship_depth", 1),
                allow_reverse_paths=bool(self.allow_reverse_paths),
            ):
                # Rows reached down a one-to-many hop are filtered by the cutoff
                # when their table has a time column or when the rows they hang
                # from were filtered (the items of an order not yet placed are
                # invisible). Rows reached up a many-to-one hop are filtered
                # only by their own time column.
                filtered = False
                for hop in path.hops:
                    timed = schema.table(hop.target).time_column is not None
                    if hop.direction == "to_many":
                        filtered = filtered or timed
                        if not filtered:
                            untimed.add(hop.target)
                    else:
                        filtered = timed
            if untimed:
                _warn(
                    f"Temporal mode: tables {sorted(untimed)} have no time column and "
                    "are not reached through one, so all their rows are visible at "
                    "every cutoff.",
                    SklinkWarning,
                )

    # ------------------------------------------------------------ population
    def _open(self, database: Database) -> Session:
        threads = get_config()["engine_threads"] or 1
        return get_backend().open(database, n_threads=threads)

    def _resolve(self, session: Session, validated: ValidatedX) -> ResolvedPopulation:
        assert validated.keys is not None
        assert validated.key_missing is not None
        assert self.entity is not None
        population = Population(validated.keys, validated.key_missing, validated.cutoff)
        visibility = self._visibility()
        if visibility.time and validated.cutoff is None:
            raise VisibilityError(
                "This model was fitted in temporal mode; X needs the time column."
            )
        resolved = session.resolve_population(self.entity, population, visibility)
        n_unknown = int(np.count_nonzero(resolved.unknown[resolved.sample_to_group]))
        if n_unknown and self.handle_unknown_entity == "error":
            hint = ""
            if _is_position(self.key):
                # A position points at another column when a meta-estimator
                # passes a subset or a reordering of the columns of X; the
                # keys then look unknown.
                hint = (
                    " The key is given by position, and a meta-estimator that "
                    "selects columns of X, such as BaggingClassifier with "
                    "max_features below 1.0 or bootstrap_features=True, can move "
                    "the key column or leave it out."
                )
            raise UnknownEntityError(
                f"{n_unknown} rows of X have keys that do not exist in table "
                f"{self.entity!r}. Pass handle_unknown_entity='empty' to treat them as "
                f"entities without related rows.{hint}"
            )
        return resolved

    # ------------------------------------------------------- sample features
    def _fit_sample_features(self, validated: ValidatedX) -> None:
        kinds: list[str] = []
        categories: dict[str, np.ndarray] = {}
        for name, raw in zip(validated.feature_names, validated.features, strict=True):
            kind = _sample_kind(raw)
            kinds.append(kind)
            if kind == "categorical":
                labels = _labels(raw)
                categories[name] = np.unique(labels[~raw.missing])
        self._sample_kinds = kinds
        self._sample_categories = categories

    def _sample_matrix(
        self, validated: ValidatedX, *, out: np.ndarray | None = None
    ) -> tuple[np.ndarray, list[bool]]:
        """Encode sample features into a new matrix or a supplied output view."""
        if out is None:
            out = np.empty((validated.n_samples, len(validated.features)))
        is_categorical = []
        if len(validated.features) != len(self._sample_kinds):
            raise ValueError(
                f"X has {len(validated.features)} feature columns, but the "
                f"estimator was fitted with {len(self._sample_kinds)}."
            )
        for j, (name, raw, kind) in enumerate(
            zip(
                validated.feature_names,
                validated.features,
                self._sample_kinds,
                strict=True,
            )
        ):
            if kind == "categorical":
                vocab = self._sample_categories.get(name, np.empty(0, dtype=object))
                out[:, j] = encode_labels(_labels(raw), raw.missing, vocab)
                is_categorical.append(True)
                continue
            if raw.hint == "datetime":
                column = (
                    to_nanoseconds(raw.values).view(np.int64).astype(np.float64) / 1e9
                )
            else:
                try:
                    column = np.asarray(raw.values, dtype=np.float64)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Column {name!r} of X was numeric during fit and is not now."
                    ) from None
            column = np.where(raw.missing, np.nan, column)
            out[:, j] = column
            is_categorical.append(False)
        return out, is_categorical

    # ----------------------------------------------------------- expressions
    def _build_catalog(
        self,
        session: Session,
        database: Database,
        resolved: ResolvedPopulation,
        *,
        max_relationship_depth: int,
        primitives: str | Sequence[str],
        max_categories: int,
        category_primitives: Sequence[str],
        conditional: bool = False,
        windows: Sequence[Any] | None = None,
        max_lookup_depth: int = 0,
    ) -> list[Expression]:
        """Unconditioned expressions plus one-category conditions from vocabularies.

        Category conditions are on the categorical columns of the last table of
        each path and, up to ``max_lookup_depth`` many-to-one hops away, of the
        tables its rows look up (see :func:`~sklink.expressions.enumerate_lookups`).
        With ``conditional``, the numeric columns of the last table are also
        aggregated with ``mean`` and ``sum`` (those of them that a list of
        ``primitives`` names) over the rows of each category of the columns
        whose reachable rows have at most ``max_categories`` categories (a
        complete vocabulary), which bounds the catalog on tables with many
        high-cardinality columns.
        """
        assert self.entity is not None
        schema = database.schema
        visibility = self._visibility()
        temporal = visibility.time
        conditional_primitives = [
            name
            for name in ("mean", "sum")
            if isinstance(primitives, str) or name in primitives
        ]
        conditional = conditional and bool(conditional_primitives)
        base = enumerate_expressions(
            schema,
            entity=self.entity,
            max_relationship_depth=max_relationship_depth,
            primitives=primitives,
            allow_reverse_paths=visibility.allow_reverse_paths,
            temporal=temporal,
            max_lookup_depth=max_lookup_depth,
        )
        extra: list[Expression] = []
        if max_categories > 0:
            for path in enumerate_paths(
                schema,
                entity=self.entity,
                max_relationship_depth=max_relationship_depth,
                allow_reverse_paths=visibility.allow_reverse_paths,
            ):
                if path.is_to_one:
                    continue
                table = schema.table(path.last_table(self.entity))
                numeric = [
                    c.name
                    for c in table.feature_columns()
                    if c.semantic_type == "numeric"
                ]
                lookups = [
                    Path(),
                    *enumerate_lookups(
                        schema,
                        path,
                        entity=self.entity,
                        max_relationship_depth=max_relationship_depth,
                        max_lookup_depth=max_lookup_depth,
                        allow_reverse_paths=visibility.allow_reverse_paths,
                    ),
                ]
                categorical = [
                    (lookup, column)
                    for lookup in lookups
                    for column in schema.table(
                        lookup.last_table(table.name)
                    ).feature_columns()
                    if column.semantic_type == "categorical"
                ]
                for lookup, column in categorical:
                    # One label more tells whether the vocabulary is complete.
                    labels = session.column_stats(
                        path,
                        column.name,
                        resolved,
                        visibility,
                        kind="top_k",
                        k=max_categories + 1 if conditional else max_categories,
                        **lookup_keywords(lookup),
                    ).tolist()
                    complete = len(labels) <= max_categories
                    for label in labels[:max_categories]:
                        condition = (Condition(column.name, "==", label, lookup),)
                        for name in category_primitives:
                            extra.append(Aggregate(name, path, None, condition))
                        if conditional and complete:
                            for other in numeric:
                                extra.extend(
                                    Aggregate(name, path, other, condition)
                                    for name in conditional_primitives
                                )
        catalog = base + extra
        if windows:
            if not temporal:
                raise ValueError(
                    "windows need temporal mode: set time=... on the estimator."
                )
            windowed: list[Expression] = []
            for duration in windows:
                window = Window(duration)
                for expression in catalog:
                    if not isinstance(expression, Aggregate):
                        continue
                    table = schema.table(expression.path.last_table(self.entity))
                    if (
                        table.time_column is None
                        or get_primitive(expression.primitive).requires_time
                    ):
                        continue
                    windowed.append(
                        Aggregate(
                            expression.primitive,
                            expression.path,
                            expression.column,
                            expression.where,
                            window,
                            expression.params,
                        )
                    )
            catalog += windowed
        # FE-05: attributes and aggregates by path depth, then canonical name;
        # conditions and windows must not end up after deeper expressions.
        return sorted(catalog, key=lambda e: (e.path.depth, e.name))

    @staticmethod
    def _filter_catalog(
        catalog: list[Expression],
        entity: str,
        include: Sequence[str] | None,
        exclude: Sequence[str] | None,
    ) -> list[Expression]:
        def matches(expression: Expression, patterns: Sequence[str]) -> bool:
            names = {expression.name}
            names |= (
                set(expression.tables(entity))
                if not isinstance(expression, SampleFeature)
                else set()
            )
            names |= set(expression.relationships())
            return any(fnmatch.fnmatchcase(n, p) for p in patterns for n in names)

        if include is not None:
            catalog = [
                e
                for e in catalog
                if isinstance(e, SampleFeature) or matches(e, include)
            ]
        if exclude is not None:
            catalog = [e for e in catalog if not matches(e, exclude)]
        return catalog

    def _schema_used(
        self, database: Database, expressions: Sequence[Expression]
    ) -> Schema:
        """Part of the schema the fitted model reads: tables, columns, links."""
        assert self.entity is not None
        full = database.schema
        columns: dict[str, set[str]] = {
            self.entity: set(full.table(self.entity).primary_key or ())
        }
        relationships: set[str] = set()
        for expression in expressions:
            if isinstance(expression, SampleFeature):
                continue
            for read in expression.tables(self.entity):
                columns.setdefault(read, set())
            for read, column in expression.columns(self.entity):
                columns[read].add(column)
            relationships |= expression.relationships()
        for name in sorted(relationships):  # set order varies between runs
            rel = full.relationship(name)
            columns.setdefault(rel.child_table, set()).update(rel.child_columns)
            columns.setdefault(rel.parent_table, set()).update(rel.parent_columns)
        tables = []
        for table_name, used in columns.items():
            table = full.table(table_name)
            time_column = table.time_column if self.time is not None else None
            if time_column is not None:
                used.add(time_column)
            tables.append(
                TableSchema(
                    name=table_name,
                    columns=tuple(c for c in table.columns if c.name in used),
                    primary_key=table.primary_key,
                    time_column=time_column,
                    excluded=frozenset(),
                )
            )
        return Schema(tables, [full.relationship(r) for r in sorted(relationships)])

    def _output_types(
        self, database: Database | None, expressions: Sequence[Expression]
    ) -> list[str]:
        schema = database.schema if database is not None else None
        out = []
        for expression in expressions:
            if isinstance(expression, SampleFeature):
                out.append("numeric")
            else:
                out.append(output_type(expression, schema, self.entity))
        return out
