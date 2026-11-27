"""User flows with RelationalFeaturizer in front of standard estimators.

A-FE-1 (the featurizer recovers static signal from child tables), A-FE-3
(interoperability with cross-validation, grid search with processes, clone,
pickle and ``set_output``).
"""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import assert_features_equal  # noqa: PLC2701


def pipeline(database, **params):
    return make_pipeline(
        RelationalFeaturizer(database, entity="customers", key=0, **params),
        HistGradientBoostingClassifier(max_iter=50, random_state=0),
    )


@pytest.mark.parametrize("signal", ["child_categorical", "child_numeric", "multihop"])
def test_relational_features_beat_entity_attributes_alone(signal):
    """A-FE-1: without dates, features from child tables carry the signal.

    The baseline is the same pipeline restricted to the attributes of the
    entity table (``max_relationship_depth=0``).
    """
    database, X, y = make_relational_classification(
        n_entities=300, signal=signal, output="numpy", random_state=0
    )
    relational = cross_val_score(pipeline(database), X, y, cv=3).mean()
    baseline = cross_val_score(
        pipeline(database, max_relationship_depth=0), X, y, cv=3
    ).mean()
    assert relational > 0.8
    assert relational > baseline + 0.15


@pytest.fixture(scope="module")
def problem():
    return make_relational_classification(
        n_entities=120, signal="child_categorical", output="numpy", random_state=1
    )


def test_pipeline_works_with_grid_search_in_processes_clone_and_pickle(problem):
    """A-FE-3: ``GridSearchCV(n_jobs=2)`` with the default process backend
    (the database is pickled to the workers), ``clone`` and ``pickle``."""
    database, X, y = problem
    model = pipeline(database)
    search = GridSearchCV(
        model, {"relationalfeaturizer__max_relationship_depth": [1, 2]}, cv=2, n_jobs=2
    ).fit(X, y)
    assert search.best_estimator_[0].database is database
    assert clone(model)[0].database is database
    restored = pickle.loads(pickle.dumps(search.best_estimator_))
    np.testing.assert_array_equal(
        restored.predict_proba(X), search.best_estimator_.predict_proba(X)
    )


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_set_output_returns_frames_with_canonical_names(problem, library):
    """A-FE-3, SK-10: ``set_output`` gives a DataFrame with the canonical names
    and the same values as the NumPy output."""
    pytest.importorskip(library)
    database, X, _ = problem
    featurizer = RelationalFeaturizer(database, entity="customers", key=0).fit(X)
    expected = featurizer.transform(X)
    frame = clone(featurizer).set_output(transform=library).fit(X).transform(X)
    assert list(frame.columns) == list(featurizer.get_feature_names_out())
    assert_features_equal(frame.to_numpy().astype(float), expected)
