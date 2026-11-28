"""Determinism, batch independence, caching and concurrency of the engine.

A-ENG-2 (row order and X order), A-ENG-3 (batch independence), A-ENG-7 (cache)
and A-ENG-8 (threads), through the featurizer and the engine session.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import sklink
from sklink.engine import Population, Visibility, clear_cache, get_backend
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import Primitive, register_primitive
from sklink.primitives import _registry as registry  # noqa: PLC2701
from sklink.utils._testing import (  # noqa: PLC2701
    assert_features_equal,
    export_tables,
    shuffle_tables,
)

KEYS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 3, 1, 99])
CUTOFFS = np.array(
    ["2020-07-01", "2020-04-01", "2020-09-10", "2020-07-01", "2020-12-31", "2020-02-01"]
    + ["2020-07-01"] * 5,
    dtype="datetime64[ns]",
)


def make_X(keys, cutoffs=None):
    if cutoffs is None:
        return np.asarray(keys).reshape(-1, 1)
    X = np.empty((len(keys), 2), dtype=object)
    X[:, 0] = list(keys)
    X[:, 1] = list(cutoffs)
    return X


def featurizer(database, temporal, **params):
    if temporal:
        params.setdefault("time", 1)
        params.setdefault("windows", ["90d"])
    return RelationalFeaturizer(
        database,
        entity="customers",
        key=0,
        handle_unknown_entity="empty",
        conditional=True,
        **params,
    )


@pytest.fixture(params=[False, True], ids=["static", "temporal"])
def setup(request, shop_db, temporal_db):
    temporal = request.param
    database = temporal_db if temporal else shop_db
    X = make_X(KEYS, CUTOFFS if temporal else None)
    return database, temporal, X


def test_shuffled_tables_and_shuffled_X_give_the_same_matrix(setup):
    """A-ENG-2: physical row order of every table and of X does not matter."""
    database, temporal, X = setup
    reference = featurizer(database, temporal).fit(X)
    expected = reference.transform(X)
    for seed in range(3):
        shuffled = shuffle_tables(database, seed=seed)
        other = featurizer(shuffled, temporal).fit(X)
        np.testing.assert_array_equal(
            other.get_feature_names_out(), reference.get_feature_names_out()
        )
        assert_features_equal(other.transform(X), expected)

        order = np.random.default_rng(seed).permutation(len(X))
        permuted = featurizer(shuffled, temporal).fit(X[order])
        undone = np.empty_like(expected)
        undone[order] = permuted.transform(X[order])
        assert_features_equal(undone, expected)


def test_engine_threads_setting_does_not_change_results(setup):
    """A-ENG-2: the number of engine threads is not part of the result."""
    database, temporal, X = setup
    expected = featurizer(database, temporal).fit_transform(X)
    with sklink.config_context(engine_threads=4):
        assert_features_equal(featurizer(database, temporal).fit_transform(X), expected)


def test_sample_value_does_not_depend_on_the_batch(setup):
    """A-ENG-3: a sample alone, in a batch of 10 and in a batch of 10 000."""
    database, temporal, X = setup
    fitted = featurizer(database, temporal).fit(X)
    rng = np.random.default_rng(0)
    big_index = rng.integers(0, len(X), size=10_000)
    big = fitted.transform(X[big_index])
    for i in range(len(X)):
        alone = fitted.transform(X[[i]])
        batch_index = np.concatenate([[i], rng.integers(0, len(X), size=9)])
        batch = fitted.transform(X[batch_index])
        assert_features_equal(batch[0], alone[0], err_msg=f"sample {i} in 10")
        rows = np.flatnonzero(big_index == i)
        assert rows.size > 0
        assert_features_equal(
            big[rows], np.repeat(alone, rows.size, axis=0), err_msg=f"sample {i}"
        )


def test_cache_on_and_off_give_identical_results(setup):
    """A-ENG-7: the cache never changes a value. Expression values are cached
    by population: once it is warm, a reordered population with the same
    entities (as ``permutation_importance`` passes), a smaller one, a model
    with other vocabularies and, on the temporal database, a static model all
    still match an uncached run."""
    database, temporal, X = setup
    clear_cache()
    cached = featurizer(database, temporal).fit(X)
    first = cached.transform(X)
    second = cached.transform(X)
    reordered = cached.transform(X[::-1])
    subset = cached.transform(X[[2, 0, 2]])
    small = featurizer(database, temporal).fit(X[:3])
    small_values = small.transform(X)
    static = featurizer(database, False)
    static_values = static.fit_transform(X[:, :1])
    with sklink.config_context(cache_bytes=0):
        uncached = featurizer(database, temporal).fit(X).transform(X)
        assert_features_equal(small_values, small.transform(X))
        assert_features_equal(static_values, static.transform(X[:, :1]))
    assert_features_equal(first, uncached)
    assert_features_equal(second, uncached)
    assert_features_equal(reordered, uncached[::-1])
    assert_features_equal(subset, uncached[[2, 0, 2]])


def test_cache_follows_a_primitive_registered_again(shop_db, monkeypatch):
    """A-ENG-7: ``register_primitive(overwrite=True)`` replaces the kernel of a
    name. Values the old kernel computed are cached under the same expression
    and population, so a key without the implementation would return them."""
    # No public API unregisters a primitive: the registry is restored after.
    monkeypatch.setattr(registry, "_PRIMITIVES", dict(registry._PRIMITIVES))
    monkeypatch.setattr(registry, "_KERNELS", dict(registry._KERNELS))
    probe = Primitive("cache_probe", frozenset({"numeric"}), "numeric", "zero", True)

    def scaled(factor):
        def kernel(group, values, n, params, context):
            total = np.bincount(group, weights=values, minlength=n)
            return factor * total, np.zeros(n, dtype=bool)

        return kernel

    X = make_X(KEYS)
    register_primitive(probe, backends={"numpy": scaled(1.0)})
    clear_cache()
    fitted = featurizer(shop_db, False, primitives=["cache_probe"]).fit(X)
    before = fitted.transform(X)
    register_primitive(probe, backends={"numpy": scaled(2.0)}, overwrite=True)
    after = fitted.transform(X)
    with sklink.config_context(cache_bytes=0):
        truth = fitted.transform(X)
    assert_features_equal(after, truth)
    assert not np.allclose(after, before, equal_nan=True)


def test_shared_values_and_categories_are_read_only(shop_db):
    """A-ENG-7: values, masks and categories come from the cache or the
    database itself, shared with every caller; writing to them must fail
    instead of changing what the next caller reads."""
    fitted = featurizer(shop_db, False).fit(make_X(KEYS))
    expressions = [e for e in fitted.expressions_ if hasattr(e, "path")]
    population = Population([KEYS], np.zeros(len(KEYS), dtype=bool))
    visibility = Visibility()
    with get_backend("numpy").open(shop_db) as session:
        resolved = session.resolve_population("customers", population, visibility)
        values, masks, categories = session.evaluate_groups(
            expressions, resolved, visibility
        )
    assert categories
    arrays = [*values.values(), *masks.values(), *categories.values()]
    assert not any(array.flags.writeable for array in arrays)


def test_cache_is_not_reused_after_with_tables(shop_db):
    """A-ENG-7: a new database (new fingerprint) never reads old cache entries.

    The population and the expressions are the same; only the data of the
    orders changes, so a cache keyed without the fingerprint would return the
    old values.
    """
    X = make_X(KEYS)
    clear_cache()
    fitted = featurizer(shop_db, False).fit(X)
    before = fitted.transform(X)

    orders = export_tables(shop_db)["orders"]
    orders["amount"] = orders["amount"] * 2.0
    orders["customer_id"] = np.roll(orders["customer_id"], 1)
    changed = shop_db.with_tables(orders=orders)
    assert changed.fingerprint != shop_db.fingerprint

    rebound = sklink.rebind(fitted, changed)
    after = rebound.transform(X)
    with sklink.config_context(cache_bytes=0):
        truth = rebound.transform(X)
    assert_features_equal(after, truth)
    assert not np.allclose(after, before, equal_nan=True)


def test_eight_threads_on_one_session_match_sequential(temporal_db):
    """A-ENG-8: one session evaluated from 8 threads at once, cache filling."""
    fitted = featurizer(temporal_db, True).fit(make_X(KEYS, CUTOFFS))
    expressions = [e for e in fitted.expressions_ if hasattr(e, "path")]
    rng = np.random.default_rng(1)
    jobs = []
    for i in range(32):
        rows = rng.integers(0, len(KEYS), size=20)
        chunk = expressions[i % 4 :: 4]
        jobs.append((rows, chunk))
    visibility = Visibility(time=True)

    def run(session, rows, chunk):
        population = Population(
            [KEYS[rows]], np.zeros(len(rows), dtype=bool), CUTOFFS[rows].view(np.int64)
        )
        resolved = session.resolve_population("customers", population, visibility)
        return session.evaluate(chunk, resolved, visibility)

    with get_backend("numpy").open(temporal_db) as session:
        clear_cache()
        sequential = [run(session, rows, chunk) for rows, chunk in jobs]
        clear_cache()
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(run, session, rows, chunk) for rows, chunk in jobs]
            concurrent = [f.result() for f in futures]
    for expected, actual in zip(sequential, concurrent, strict=True):
        assert expected.values.keys() == actual.values.keys()
        for name in expected.values:
            assert_features_equal(actual.values[name], expected.values[name])
            np.testing.assert_array_equal(actual.masks[name], expected.masks[name])
