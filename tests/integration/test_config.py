"""Global configuration: never changes results, thread-local, restored.

A-CFG-1 (CFG-01) and A-CFG-2 (CFG-03), plus CFG-08 (invalid values fail at once).
"""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

import sklink
from sklink.engine import clear_cache
from sklink.feature_extraction import RelationalFeaturizer

X = np.tile(np.arange(1, 9), 3).reshape(-1, 1)
y = np.tile([0, 1, 1, 0, 1, 0, 0, 1], 3)


def fit_predict(database):
    model = make_pipeline(
        RelationalFeaturizer(database, entity="customers", key=0, conditional=True),
        SimpleImputer(keep_empty_features=True),
        DecisionTreeClassifier(random_state=0),
    )
    return model.fit(X, y).predict_proba(X), model[0].transform(X)


@pytest.mark.parametrize(
    "config",
    [{"cache_bytes": 0}, {"chunk_rows": 2}, {"engine_threads": 3}, {"cache_bytes": 64}],
    ids=["no-cache", "small-chunks", "three-threads", "tiny-cache"],
)
def test_configuration_never_changes_predictions(shop_db, config):
    """A-CFG-1: cache off, other chunk size, other thread count: same output."""
    clear_cache()
    expected_proba, expected_features = fit_predict(shop_db)
    with sklink.config_context(**config):
        proba, features = fit_predict(shop_db)
    np.testing.assert_array_equal(proba, expected_proba)
    np.testing.assert_array_equal(features, expected_features)


def test_config_context_restores_after_an_error_and_is_thread_local():
    """A-CFG-2: ``config_context`` restores on exceptions and another thread
    running at the same time keeps its own configuration."""
    before = sklink.get_config()
    seen_inside = []

    def fail_inside():
        with sklink.config_context(cache_bytes=0, chunk_rows=7):
            seen_inside.append(sklink.get_config()["chunk_rows"])
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail_inside()
    assert seen_inside == [7]
    assert sklink.get_config() == before

    inside = threading.Event()
    release = threading.Event()
    seen = {}

    def other_thread():
        inside.wait(timeout=10)
        seen["during"] = sklink.get_config()["cache_bytes"]
        with sklink.config_context(cache_bytes=123):
            release.set()
            seen["own"] = sklink.get_config()["cache_bytes"]

    thread = threading.Thread(target=other_thread)
    thread.start()
    with sklink.config_context(cache_bytes=0):
        inside.set()
        assert release.wait(timeout=10)
        assert sklink.get_config()["cache_bytes"] == 0
    thread.join(timeout=10)
    assert seen == {"during": before["cache_bytes"], "own": 123}
    assert sklink.get_config() == before


@pytest.mark.parametrize(
    "option",
    [
        {"cache_bytes": -1},
        {"chunk_rows": 0},
        {"engine_threads": 0},
        {"backend": ""},
        {"backend": "no-such-backend"},
        {"warn_pickle_bytes": 1.5},
    ],
)
def test_invalid_configuration_fails_immediately(option):
    """CFG-08: invalid values raise ``ValueError`` in ``set_config``."""
    before = sklink.get_config()
    with pytest.raises(ValueError, match=next(iter(option))):
        sklink.set_config(**option)
    assert sklink.get_config() == before


def test_environment_variables_set_the_initial_configuration():
    """CFG-05 and CFG-08: ``SKLINK_*`` variables are read at import; a value
    that is not a number fails at import and names the variable."""

    def run(**environment):
        return subprocess.run(
            [sys.executable, "-c", "import sklink; print(sklink.get_config())"],
            capture_output=True,
            text=True,
            env={**os.environ, **environment},
            check=False,
        )

    good = run(SKLINK_CHUNK_ROWS="128", SKLINK_ENGINE_THREADS="2")
    assert good.returncode == 0, good.stderr
    assert "'chunk_rows': 128" in good.stdout
    assert "'engine_threads': 2" in good.stdout
    bad = run(SKLINK_CACHE_BYTES="lots")
    assert bad.returncode != 0
    assert "SKLINK_CACHE_BYTES must be an integer" in bad.stderr
