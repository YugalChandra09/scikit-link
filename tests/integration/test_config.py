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
        {"tree_kernels": "fast"},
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


def test_numba_kernels_are_used_only_when_available():
    """``tree_kernels="numba"`` fits with Numba when it is installed and
    otherwise fails with an error that names the extra to install; ``"auto"``
    always fits."""
    from sklink._numba import numba_available  # noqa: PLC2701
    from sklink.tree import RelationalDecisionTreeClassifier

    model = RelationalDecisionTreeClassifier(max_depth=2, random_state=0)
    with sklink.config_context(tree_kernels="auto"):
        model.fit(X, y)
    with sklink.config_context(tree_kernels="numba"):
        if numba_available():
            model.fit(X, y)
            assert model.tree_.node_count > 1
        else:
            with pytest.raises(ImportError, match=r"scikit-link\[numba\]"):
                model.fit(X, y)


def test_numba_kernels_work_without_a_writable_cache_directory():
    """Regression: with no writable place for Numba's on-disk cache (read-only
    site-packages and home directory, as in some containers), every fit
    failed with "no locator available"; the kernels must compile in memory."""
    from sklink._numba import numba_available  # noqa: PLC2701

    if not numba_available():
        pytest.skip("needs Numba")
    script = """
import numba.core.caching

def read_only(self):
    raise OSError("read-only file system")

numba.core.caching._CacheLocator.ensure_cache_path = read_only
import numpy as np
import sklink
from sklink.tree import RelationalDecisionTreeClassifier

X = np.tile(np.arange(1, 9), 3).reshape(-1, 1).astype(float)
y = np.tile([0, 1, 1, 0, 1, 0, 0, 1], 3)
with sklink.config_context(tree_kernels="numba"):
    tree = RelationalDecisionTreeClassifier(random_state=0).fit(X, y)
print(tree.tree_.node_count)
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr
    assert int(run.stdout) > 1
