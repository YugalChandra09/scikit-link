"""Numeric embedding of relational features, shared by the clustering models.

A fitted :class:`~sklink.feature_extraction.RelationalFeaturizer` gives one
row of features per sample: aggregates of related tables and the columns of
``X``. Clustering needs a space where Euclidean distances make sense, so the
features are turned into standardized numbers:

- numeric columns are centred and scaled to unit variance, and missing values
  (an aggregate over no rows, such as the mean amount of a customer without
  orders) become the training mean, that is ``0``;
- categorical columns become one indicator per category seen in ``fit``,
  standardized as the numeric ones; missing or unknown labels set none;
- columns that are constant (or always missing) in ``fit`` are dropped,
  since they carry no information about any distance;
- optionally, the standardized columns are projected on their first
  principal components, which removes the redundancy between the many
  aggregates of a table (``count``, ``sum`` and ``mean`` of the same rows).

Every statistic is weighted by ``sample_weight``, so that integer weights are
equivalent to repeated rows.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["Embedding", "check_n_components", "fit_embedding"]

Array = npt.NDArray[np.float64]
_TINY = 1e-12


@dataclass(frozen=True)
class Embedding:
    """Learned standardization (and projection) of featurizer outputs."""

    source: npt.NDArray[np.int64]  # featurizer column of every embedding column
    code: Array  # category code of an indicator, NaN for a numeric column
    mean: Array
    scale: Array
    names: tuple[str, ...]  # one per standardized column
    components: Array | None  # (n_components, n_standardized) or None
    explained_variance_ratio: Array | None

    @property
    def n_columns(self) -> int:
        """Number of output columns."""
        if self.components is not None:
            return int(self.components.shape[0])
        return len(self.names)

    @property
    def output_names(self) -> npt.NDArray[np.object_]:
        """Names of the output columns: ``names``, or ``pc0``, ``pc1``, ..."""
        if self.components is None:
            return np.asarray(self.names, dtype=object)
        return np.asarray([f"pc{i}" for i in range(self.n_columns)], dtype=object)

    def standardize(self, features: Array) -> Array:
        """Standardized columns of featurizer outputs ``features``."""
        raw = features[:, self.source]
        indicator = ~np.isnan(self.code)
        with np.errstate(invalid="ignore"):
            raw = np.where(
                indicator[None, :], (raw == self.code[None, :]).astype(float), raw
            )
        z = (raw - self.mean[None, :]) / self.scale[None, :]
        return np.where(np.isnan(z), 0.0, z)

    def transform(self, features: Array) -> Array:
        """Embedding of featurizer outputs ``features``."""
        z = self.standardize(features)
        if self.components is None:
            return z
        return z @ self.components.T


def check_n_components(n_components: Any) -> None:
    """Validate ``n_components``: None, an int >= 1 or a float in (0, 1)."""
    if n_components is None:
        return
    if isinstance(n_components, bool):
        valid = False
    elif isinstance(n_components, int | np.integer):
        valid = int(n_components) >= 1
    elif isinstance(n_components, float | np.floating):
        valid = 0.0 < float(n_components) < 1.0
    else:
        valid = False
    if not valid:
        raise ValueError(
            "n_components must be None, an int >= 1 or a float in (0, 1), got "
            f"{n_components!r}."
        )


def _weighted_moments(values: Array, weight: Array) -> tuple[float, float]:
    """Weighted mean and standard deviation of the present ``values``."""
    present = ~np.isnan(values)
    w = weight[present]
    total = float(w.sum())
    if total <= 0:
        return 0.0, 0.0
    v = values[present]
    mean = float(np.dot(w, v) / total)
    var = float(np.dot(w, (v - mean) ** 2) / total)
    return mean, float(np.sqrt(max(var, 0.0)))


def fit_embedding(
    features: Array,
    names: list[str],
    categorical: npt.NDArray[np.bool_],
    vocabularies: list[np.ndarray | None],
    weight: Array,
    n_components: int | float | None,
) -> Embedding:
    """Learn the embedding of featurizer outputs ``features`` (see module).

    ``vocabularies[j]`` holds the labels of the codes of categorical column
    ``j`` (``None`` for numeric columns).
    """
    source: list[int] = []
    code: list[float] = []
    mean: list[float] = []
    scale: list[float] = []
    out_names: list[str] = []
    for j, name in enumerate(names):
        column = features[:, j]
        vocabulary = vocabularies[j]
        if categorical[j] and vocabulary is not None:
            for c, label in enumerate(vocabulary.tolist()):
                indicator = np.where(np.isnan(column), 0.0, (column == c) * 1.0)
                m, s = _weighted_moments(indicator, weight)
                if s > _TINY:
                    source.append(j)
                    code.append(float(c))
                    mean.append(m)
                    scale.append(s)
                    out_names.append(f"{name} == {label!r}")
        else:
            m, s = _weighted_moments(column, weight)
            if s > _TINY * max(1.0, abs(m)):
                source.append(j)
                code.append(np.nan)
                mean.append(m)
                scale.append(s)
                out_names.append(name)
    if not source:
        raise ValueError(
            "Every feature is constant over the training samples: none of them "
            "tells the samples apart."
        )
    embedding = Embedding(
        source=np.asarray(source, dtype=np.int64),
        code=np.asarray(code, dtype=np.float64),
        mean=np.asarray(mean),
        scale=np.asarray(scale),
        names=tuple(out_names),
        components=None,
        explained_variance_ratio=None,
    )
    if n_components is None:
        return embedding
    limit = min(features.shape[0], len(out_names))
    if not isinstance(n_components, float | np.floating) and n_components > limit:
        raise ValueError(
            f"n_components={n_components} must be at most the number of "
            f"samples of positive weight ({features.shape[0]}) and of "
            f"standardized features ({len(out_names)}); pass a float in (0, 1) "
            "to keep a share of the variance instead."
        )
    z = embedding.standardize(features)
    w = weight / weight.sum()
    # The columns are centred under the weights, so this is their covariance.
    covariance = (z * w[:, None]).T @ z
    eigenvalues, vectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues, kind="stable")[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    vectors = vectors[:, order].T
    # Deterministic signs: the largest coefficient of each component is positive.
    largest = np.argmax(np.abs(vectors), axis=1)
    signs = np.sign(vectors[np.arange(len(vectors)), largest])
    vectors *= np.where(signs == 0, 1.0, signs)[:, None]
    total = float(eigenvalues.sum())
    ratio = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    if isinstance(n_components, float | np.floating):
        k = int(np.searchsorted(np.cumsum(ratio), float(n_components) - 1e-12) + 1)
    else:
        k = int(n_components)
    k = min(k, len(eigenvalues))
    return Embedding(
        source=embedding.source,
        code=embedding.code,
        mean=embedding.mean,
        scale=embedding.scale,
        names=embedding.names,
        components=vectors[:k],
        explained_variance_ratio=ratio[:k],
    )
