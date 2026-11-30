"""Feature builders shared by every dataset, and the final tabular encoding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from benchmarks._aggregate import categorical_columns, top_categories

if TYPE_CHECKING:
    import pandas as pd

    from benchmarks.datasets import TaskData

__all__ = [
    "DFSFeatures",
    "EntityOnlyFeatures",
    "SklinkFeatures",
    "TabularEncoder",
    "sample_features",
]

OTHER = "__other__"


def sample_features(data: TaskData, X: pd.DataFrame) -> pd.DataFrame:
    """Columns of ``X`` other than the key and the cutoff, kept by every method."""
    drop = [data.key] if data.time is None else [data.key, data.time]
    return X.drop(columns=drop)


class TabularEncoder:
    """Turn a feature table into what every GBDT library accepts.

    Numeric and boolean columns become ``float32``, datetimes become days
    since 1970, and every other column becomes a pandas categorical whose
    categories are the ``max_categories`` most frequent training values plus
    an ``"__other__"`` bucket for the rest and for unseen values. Columns are
    renamed ``f0, f1, ...`` because several libraries reject the characters of
    expression names; the original names are kept in ``feature_names_``.

    Columns with no value in the training rows (such as the standard deviation
    of a child table with one row per sample) carry no information and are left
    out, for every method alike: scikit-learn's histogram GBDT fails on them.
    They are listed in ``empty_``.

    Parameters
    ----------
    max_categories : int, default=250
        Below the 255 bins of scikit-learn's histogram GBDT.
    """

    def __init__(self, max_categories: int = 250) -> None:
        self.max_categories = max_categories

    def fit(self, frame: pd.DataFrame) -> Self:
        """Learn column kinds and vocabularies from the training features."""
        import pandas as pd

        categorical = set(categorical_columns(frame))
        self.kinds_: dict[str, str] = {}
        self.vocab_: dict[str, list[str]] = {}
        self.empty_: list[str] = []
        for column in frame.columns:
            series = frame[column]
            if series.isna().all():
                self.empty_.append(str(column))
            elif column in categorical or isinstance(series.dtype, pd.CategoricalDtype):
                self.kinds_[column] = "categorical"
                values = series.astype("string")
                self.vocab_[column] = [
                    str(v) for v in top_categories(values, self.max_categories)
                ]
            elif pd.api.types.is_datetime64_any_dtype(series):
                self.kinds_[column] = "datetime"
            elif pd.api.types.is_timedelta64_dtype(series):
                self.kinds_[column] = "timedelta"
            else:
                self.kinds_[column] = "numeric"
        self.feature_names_ = [str(c) for c in self.kinds_]
        return self

    @property
    def categorical_(self) -> list[str]:
        """Output names of the categorical columns."""
        return [
            f"f{i}"
            for i, column in enumerate(self.kinds_)
            if self.kinds_[column] == "categorical"
        ]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Encode features with what was learned in ``fit``."""
        import pandas as pd

        out: dict[str, Any] = {}
        for i, (column, kind) in enumerate(self.kinds_.items()):
            series = frame[column]
            if kind == "categorical":
                values = series.astype("string")
                vocab = self.vocab_[column]
                values = values.where(values.isin(vocab) | values.isna(), OTHER)
                out[f"f{i}"] = pd.Categorical(values, categories=[*vocab, OTHER])
            elif kind == "datetime":
                days = (series - pd.Timestamp(0)) / pd.Timedelta(days=1)
                out[f"f{i}"] = days.to_numpy(dtype=np.float32, na_value=np.nan)
            elif kind == "timedelta":
                days = series / pd.Timedelta(days=1)
                out[f"f{i}"] = days.to_numpy(dtype=np.float32, na_value=np.nan)
            else:
                out[f"f{i}"] = series.to_numpy(dtype=np.float32, na_value=np.nan)
        # copy=False: float32 columns are reused, not copied into one block.
        return pd.DataFrame(out, index=frame.index, copy=False)


class EntityOnlyFeatures:
    """Only the columns of the entity table: the lower control.

    Keys and foreign keys of the entity table are left out, as sklink does.

    Parameters
    ----------
    data : TaskData
        The task.
    """

    def __init__(self, data: TaskData, **params: Any) -> None:
        if params:
            raise ValueError(f"entity_only takes no parameters, got {sorted(params)}.")
        self.data = data

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Nothing is learned from data."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Look up the entity row of every sample."""
        data = self.data
        pk = data.primary_keys[data.entity]
        if pk is None:
            raise ValueError(f"The entity table {data.entity!r} has no primary key.")
        table = data.tables[data.entity]
        keys = {pk}
        keys.update(
            child_col
            for child, child_col, _, _ in data.relationships
            if child == data.entity
        )
        rows = X[[data.key]].rename(columns={data.key: pk})
        merged = rows.merge(table, on=pk, how="left", validate="many_to_one")
        merged.index = X.index
        return merged.drop(columns=sorted(keys))


class SklinkFeatures:
    """:class:`sklink.feature_extraction.RelationalFeaturizer` as a builder.

    Parameters
    ----------
    data : TaskData
        The task.
    **params
        Hyperparameters of the featurizer. ``passthrough`` is turned off because
        the harness adds the sample columns of ``X`` to every method alike.
    """

    def __init__(self, data: TaskData, **params: Any) -> None:
        self.data = data
        self.params = params

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Fit the featurizer on the training samples."""
        from sklink.feature_extraction import RelationalFeaturizer

        data = self.data
        self.featurizer_ = RelationalFeaturizer(
            data.get_database(),
            entity=data.entity,
            key=data.key,
            time=data.time,
            passthrough=False,
            **self.params,
        ).fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Evaluate the learned expressions; categorical codes stay categorical."""
        import pandas as pd

        values = self.featurizer_.transform(X)
        names = self.featurizer_.get_feature_names_out()
        mask = self.featurizer_.categorical_features_
        columns: dict[str, Any] = {}
        for j, name in enumerate(names):
            column = values[:, j]
            if mask[j]:
                columns[str(name)] = (
                    pd.Series(column).astype("Int64").astype("category")
                )
            else:
                columns[str(name)] = column
        return pd.DataFrame(columns).set_axis(X.index)


class DFSFeatures:
    """Featuretools Deep Feature Synthesis, depth 2 by default.

    Feature definitions (including the interesting values used by ``where``
    primitives) are built in ``fit`` from the rows reachable from the training
    samples (in temporal mode, only rows before their cutoffs), then computed
    for any rows in ``transform``. Featuretools includes rows whose time equals
    the cutoff by default; here they are excluded, as in sklink and the
    hand-written recipes.

    Parameters
    ----------
    data : TaskData
        The task.
    max_depth : int, default=2
        DFS depth.
    max_interesting_values : int, default=5
        Most frequent values of each categorical column used in ``where``.
    **params
        Passed to :func:`featuretools.dfs` (for example ``agg_primitives``,
        ``where_primitives`` or ``max_features``).
    """

    def __init__(
        self,
        data: TaskData,
        max_depth: int = 2,
        max_interesting_values: int = 5,
        **params: Any,
    ) -> None:
        self.data = data
        self.max_depth = max_depth
        self.max_interesting_values = max_interesting_values
        self.params = params

    # ----------------------------------------------------------- entityset
    def _entityset(self) -> Any:
        import featuretools as ft

        data = self.data
        es = ft.EntitySet(id="benchmark")
        for name, frame in data.tables.items():
            pk = data.primary_keys[name]
            kwargs: dict[str, Any] = {}
            if name in data.time_columns:
                kwargs["time_index"] = data.time_columns[name]
            if pk is None:
                kwargs.update(index=f"{name}__row", make_index=True)
            else:
                kwargs["index"] = pk
            es.add_dataframe(dataframe_name=name, dataframe=frame.copy(), **kwargs)
        for child, child_col, parent, parent_col in data.relationships:
            es.add_relationship(parent, parent_col, child, child_col)
        return es

    def _reachable(self, X: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Rows of each table reachable from the samples through child links.

        In temporal mode, a row of a table with a time column is reachable only
        when its time is before the latest cutoff of the training samples it
        descends from, so that nothing after the training period is learned.
        """
        import pandas as pd

        data = self.data
        pk = data.primary_keys[data.entity]
        entity = data.tables[data.entity]
        if data.time is None:
            latest = pd.Series(pd.NaT, index=pd.unique(X[data.key]))
        else:
            latest = X.groupby(data.key, sort=False)[data.time].max()
        frames = {data.entity: entity[entity[pk].isin(latest.index)]}
        # Latest training cutoff of every reachable row, aligned with its frame.
        limits = {data.entity: frames[data.entity][pk].map(latest)}
        frontier = [data.entity]
        for _ in range(self.max_depth):
            following = []
            for child, child_col, parent, parent_col in data.relationships:
                if parent in frontier and child not in frames:
                    by_key = pd.Series(
                        limits[parent].to_numpy(), index=frames[parent][parent_col]
                    )
                    table = data.tables[child]
                    keep = table[child_col].isin(by_key.index)
                    limit = table.loc[keep, child_col].map(by_key)
                    rows = table[keep]
                    if data.time is not None and child in data.time_columns:
                        visible = rows[data.time_columns[child]] < limit
                        rows, limit = rows[visible], limit[visible]
                    frames[child], limits[child] = rows, limit
                    following.append(child)
            frontier = following
        return frames

    def _cutoff(self, X: pd.DataFrame) -> pd.DataFrame | None:
        import pandas as pd

        if self.data.time is None:
            return None
        return pd.DataFrame(
            {
                "instance_id": X[self.data.key].to_numpy(),
                "time": X[self.data.time].to_numpy(),
            }
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Choose interesting values on training rows and build definitions."""
        import featuretools as ft

        data = self.data
        es = self._entityset()
        values: dict[str, dict[str, list[Any]]] = {}
        for name, frame in self._reachable(X).items():
            columns = categorical_columns(frame, skip=sorted(self._keys(name)))
            values[name] = {
                c: top_categories(frame[c], self.max_interesting_values)
                for c in columns
            }
            values[name] = {c: v for c, v in values[name].items() if v}
            if values[name]:
                es.add_interesting_values(dataframe_name=name, values=values[name])
        self.interesting_values_ = values
        self.features_ = ft.dfs(
            entityset=es,
            target_dataframe_name=data.entity,
            max_depth=self.max_depth,
            features_only=True,
            **self.params,
        )
        self.entityset_ = es
        return self

    def _keys(self, table: str) -> set[str]:
        data = self.data
        keys = {data.primary_keys[table]} - {None}
        for child, child_col, parent, parent_col in data.relationships:
            if child == table:
                keys.add(child_col)
            if parent == table:
                keys.add(parent_col)
        return {k for k in keys if k is not None}

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the feature matrix of the rows of ``X``, in order."""
        import featuretools as ft
        import pandas as pd

        data = self.data
        cutoff = self._cutoff(X)
        if cutoff is None:
            ids = pd.unique(X[data.key])
            matrix = ft.calculate_feature_matrix(
                self.features_, entityset=self.entityset_, instance_ids=ids
            )
            out = matrix.reindex(X[data.key].to_numpy())
        else:
            unique = cutoff.drop_duplicates()
            matrix = ft.calculate_feature_matrix(
                self.features_,
                entityset=self.entityset_,
                cutoff_time=unique,
                cutoff_time_in_index=True,
                include_cutoff_time=False,
            )
            index = pd.MultiIndex.from_frame(cutoff)
            out = matrix.reindex(index)
        out = out.drop(columns=self._own_columns(out), errors="ignore")
        out.index = X.index
        return out

    def _own_columns(self, matrix: pd.DataFrame) -> list[str]:
        """Identity features of the key columns, which sklink leaves out too."""
        return [c for c in matrix.columns if c in self._keys(self.data.entity)]
