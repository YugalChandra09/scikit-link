"""Featurization shared by the relational clustering models."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink.cluster._embedding import Embedding, fit_embedding
from sklink.database import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.tree._data import take_rows
from sklink.utils.validation import ValidatedX

__all__ = ["check_sample_weight", "featurize", "featurize_fit", "featurizer_params"]


def check_sample_weight(sample_weight: Any, n_samples: int) -> npt.NDArray[np.float64]:
    """Check that sample weights are finite, non-negative and one per row."""
    if sample_weight is None:
        return np.ones(n_samples)
    weight = np.asarray(sample_weight, dtype=np.float64)
    if weight.ndim == 0:
        weight = np.full(n_samples, float(weight))
    if weight.ndim != 1 or weight.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight.shape == {weight.shape}, expected ({n_samples},)!"
        )
    if not np.all(np.isfinite(weight)):
        raise ValueError("sample_weight contains NaN or infinity.")
    if np.any(weight < 0):
        raise ValueError("Negative values in data passed to sample_weight.")
    if not np.any(weight > 0):
        raise ValueError("All sample weights are zero; at least one must be positive.")
    return weight


def featurize_fit(
    featurizer: RelationalFeaturizer,
    validated: ValidatedX,
    database: Database | None,
    weight: np.ndarray,
    n_components: int | float | None,
) -> tuple[Embedding, np.ndarray]:
    """Fit ``featurizer`` and the embedding on the rows of positive weight.

    Rows of weight zero learn nothing, as if they were not in ``X``; the
    returned embedding covers every row of ``validated``.
    """
    rows = np.flatnonzero(weight > 0)
    if rows.size < 2:
        raise ValueError(
            f"n_samples={rows.size}: at least 2 samples of positive weight are "
            "needed to standardize the features."
        )
    view = validated if rows.size == validated.n_samples else take_rows(validated, rows)
    featurizer._fit_validated(view, database)
    features = featurizer._transform_validated(validated, database)
    names = [e.name for e in featurizer.expressions_]
    vocabularies: list[np.ndarray | None] = [
        featurizer.categories_.get(name) if categorical else None
        for name, categorical in zip(
            names, featurizer.categorical_features_, strict=True
        )
    ]
    embedding = fit_embedding(
        features[rows],
        names,
        np.asarray(featurizer.categorical_features_, dtype=bool),
        vocabularies,
        weight[rows],
        n_components,
    )
    return embedding, embedding.transform(features)


def featurize(
    featurizer: RelationalFeaturizer, embedding: Embedding, X: Any
) -> np.ndarray:
    """Embedding of new rows ``X`` with a fitted featurizer."""
    validated, database = featurizer._validate_X(X, reset=False)
    return embedding.transform(featurizer._transform_validated(validated, database))


def featurizer_params(estimator: Any, names: Sequence[str]) -> dict[str, Any]:
    """Parameters of ``estimator`` that its featurizer takes, by name."""
    return {name: getattr(estimator, name) for name in names}
