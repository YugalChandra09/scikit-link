"""User flows with RelationalFeaturizer in front of standard estimators.

A-FE-1 (the featurizer recovers static signal from child tables), A-FE-3
(interoperability with cross-validation, grid search with processes, clone,
pickle, ``ColumnTransformer``, ``FeatureUnion`` and ``set_output``).
"""

import pickle

import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline, make_union

from sklink import Database
from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import assert_features_equal  # noqa: PLC2701

SKLEARN_19 = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 9)


def pipeline(database, **params):
    return make_pipeline(
        RelationalFeaturizer(database, entity="customers", key=0, **params),
        HistGradientBoostingClassifier(max_iter=50, random_state=0),
    )


@pytest.mark.parametrize("signal", ["child_categorical", "child_numeric", "multihop"])
def test_relational_features_beat_entity_attributes_alone(signal):
    """A-FE-1, A-DS-1: without dates, features from child tables carry the signal.

    The baseline is the same pipeline restricted to the attributes of the
    entity table (``max_relationship_depth=0``). The multihop signal sits three
    relationships away (orders, items, products): the products are looked up
    from the items, which the default depth of 2 reaches.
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


def test_conditional_aggregates_are_default_features():
    """The default catalog aggregates numeric columns over the rows of each
    category (``sum(orders.amount[type == 'express'])``), which carries most of
    a conditional rule that the unconditioned catalog misses."""
    database, X, y = make_relational_classification(
        n_entities=300, signal="conditional", output="numpy", random_state=0
    )
    default = cross_val_score(pipeline(database), X, y, cv=3).mean()
    without = cross_val_score(pipeline(database, conditional=False), X, y, cv=3)
    # 0.94 to 0.95 against 0.55 to 0.67 on four seeds.
    assert default > 0.9
    assert default > without.mean() + 0.2


def drifting_amounts(n_customers, seed):
    """Orders whose amounts drift over time at a rate of their customer's.

    The target is the amount expected two weeks after the cutoff, so the
    latest amount and the trend predict it; the mean of every past order lags
    behind by half the customer's history.
    """
    rng = np.random.default_rng(seed)
    start = np.datetime64("2024-01-01T00:00:00", "s")
    level = rng.normal(50.0, 15.0, n_customers)
    drift = rng.normal(0.0, 0.15, n_customers)
    n_orders = rng.integers(3, 30, n_customers)
    customer = np.repeat(np.arange(n_customers), n_orders)
    day = rng.uniform(0.0, 365.0, customer.size)
    amount = level[customer] + drift[customer] * day + rng.normal(0, 4, customer.size)
    database = Database(
        {
            "customers": {"customer_id": np.arange(n_customers)},
            "orders": {
                "order_id": np.arange(customer.size),
                "customer_id": customer,
                "amount": amount,
                "created_at": start + (day * 86_400).astype("timedelta64[s]"),
            },
        },
        primary_keys={"customers": "customer_id", "orders": "order_id"},
        relationships=[("orders.customer_id", "customers.customer_id")],
        time_columns={"orders": "created_at"},
    )
    cutoff = start + np.timedelta64(300 * 86_400, "s")
    X = np.empty((n_customers, 2), dtype=object)
    X[:, 0] = np.arange(n_customers)
    X[:, 1] = np.full(n_customers, cutoff)
    y = level + drift * 315 + rng.normal(0, 2, n_customers)
    return database, X, y


def test_latest_value_and_trend_predict_where_a_series_is_going():
    """In temporal mode, ``last`` and ``trend`` of numeric columns are default
    features: they follow a drifting series that ``mean`` and the other
    order-free aggregates only lag behind."""
    database, X, y = drifting_amounts(400, seed=0)

    def score(**params):
        model = make_pipeline(
            RelationalFeaturizer(database, entity="customers", key=0, time=1, **params),
            HistGradientBoostingRegressor(max_iter=100, random_state=0),
        )
        return cross_val_score(model, X, y, cv=3, scoring="r2").mean()

    default = score()
    names = RelationalFeaturizer(database, entity="customers", key=0, time=1)
    assert {"last(orders.amount)", "trend(orders.amount)"} <= set(
        names.fit(X).get_feature_names_out()
    )
    without = score(
        primitives=["count", "sum", "mean", "min", "max", "std", "time_since_last"]
    )
    # Unexplained variance drops by about half (0.54 or less on four seeds).
    assert default > 0.9
    assert 1 - default < 0.7 * (1 - without)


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


def _decoded(frame, featurizer):
    """The frame as the ``float64`` matrix of ``transform``: labels become their
    code in ``categories_``, booleans 0/1, missing values ``NaN``."""
    out = np.full((len(frame), frame.shape[1]), np.nan)
    for j, name in enumerate(featurizer.get_feature_names_out()):
        labels = featurizer.categories_.get(featurizer.expressions_[j].name)
        lookup = {} if labels is None else {str(v): i for i, v in enumerate(labels)}
        for i, value in enumerate(frame[name].to_list()):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            out[i, j] = lookup[str(value)] if labels is not None else float(value)
    return out


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_set_output_returns_frames_with_canonical_names(problem, library):
    """A-FE-3, SK-10, FE-08: ``set_output`` gives a DataFrame with the canonical
    names, native categorical and nullable boolean columns, and the values of
    the NumPy output."""
    lib = pytest.importorskip(library)
    database, X, _ = problem
    featurizer = RelationalFeaturizer(database, entity="customers", key=0).fit(X)
    expected = featurizer.transform(X)
    frame = clone(featurizer).set_output(transform=library).fit(X).transform(X)
    names = list(featurizer.get_feature_names_out())
    assert list(frame.columns) == names
    assert_features_equal(_decoded(frame, featurizer), expected)
    boolean = {n for n in names if n.startswith("exists(")}
    assert boolean == {"exists(orders)", "exists(orders.order_items)"}
    for j, name in enumerate(names):
        dtype = frame[name].dtype
        if featurizer.categorical_features_[j]:
            if library == "pandas":
                assert isinstance(dtype, lib.CategoricalDtype), name
                assert list(dtype.categories) == list(featurizer.categories_[name])
            else:
                assert dtype == lib.Enum, name
        elif name in boolean:
            assert dtype == (lib.BooleanDtype() if library == "pandas" else lib.Boolean)
        else:
            assert dtype == (np.float64 if library == "pandas" else lib.Float64), name
    # mode(orders.type), mode(orders.noise_child_1) and the looked-up
    # mode(orders.order_items.products.category).
    assert featurizer.categorical_features_.sum() == 3
    with sklearn.config_context(transform_output=library):
        global_frame = clone(featurizer).fit_transform(X)
    assert_features_equal(_decoded(global_frame, featurizer), expected)
    safe = clone(featurizer).set_params(feature_names="safe")
    safe_frame = safe.set_output(transform=library).fit(X).transform(X)
    assert list(safe_frame.columns) == list(safe.get_feature_names_out())
    assert_features_equal(_decoded(safe_frame, safe), expected)


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_hist_gradient_boosting_reads_categories_from_the_dtype(problem, library):
    """FE-08: with frame output, ``categorical_features="from_dtype"`` treats
    exactly the featurizer's categorical columns as categorical, with no extra
    configuration, also after ``clone`` inside cross-validation."""
    pytest.importorskip(library)
    database, X, y = problem
    model = make_pipeline(
        RelationalFeaturizer(database, entity="customers", key=0),
        HistGradientBoostingClassifier(
            categorical_features="from_dtype", max_iter=50, random_state=0
        ),
    ).set_output(transform=library)
    model.fit(X, y)
    featurizer, booster = model[0], model[-1]
    np.testing.assert_array_equal(
        booster.is_categorical_, featurizer.categorical_features_
    )
    assert booster.is_categorical_.sum() == 3
    assert cross_val_score(model, X, y, cv=3).mean() > 0.8


def _population(X, library):
    """The key and a sample column ``extra`` as an array or a frame."""
    extra = np.linspace(0.0, 1.0, len(X))
    if library == "default":
        return np.column_stack([X[:, 0], extra]), [0], [1]
    lib = pytest.importorskip(library)
    columns = {"customer_id": X[:, 0], "extra": extra}
    return lib.DataFrame(columns), ["customer_id"], ["extra"]


def _unprefixed(frame, prefix, names, library):
    """Columns ``prefix + name`` of a composite frame, renamed to ``name``."""
    renamed = {prefix + n: n for n in names}
    if library == "pandas":
        return frame[list(renamed)].rename(columns=renamed)
    return frame.select(list(renamed)).rename(renamed)


@pytest.mark.parametrize("library", ["default", "pandas", "polars"])
def test_column_transformer_and_feature_union_keep_the_featurizer_output(
    problem, library
):
    """A-FE-3, SK-10: in a ``ColumnTransformer`` that gives it the key column
    and in a ``FeatureUnion``, the featurizer gives the values it gives alone,
    under prefixed names, in the container chosen with ``set_output``."""
    database, X, _ = problem
    population, key, extra = _population(X, library)
    featurizer = RelationalFeaturizer(database, entity="customers", key=0)
    fitted = clone(featurizer).fit(X[:, :1])
    expected = fitted.transform(X[:, :1])
    names = list(fitted.get_feature_names_out())

    composite = ColumnTransformer(
        [("rel", clone(featurizer), key), ("num", "passthrough", extra)]
    ).set_output(transform=library)
    out = composite.fit_transform(population)
    assert list(composite.get_feature_names_out()) == [
        *(f"rel__{n}" for n in names),
        "num__x1" if library == "default" else "num__extra",
    ]
    if library == "polars" and not SKLEARN_19:
        # scikit-learn 1.8 stacks Polars frames without its prefixes, and both
        # members name some columns alike, which Polars refuses; 1.9 fixed it.
        assert type(out).__module__.split(".")[0] == library
        assert_features_equal(
            _decoded(_unprefixed(out, "rel__", names, library), fitted), expected
        )
        return
    union = make_union(
        clone(featurizer).set_params(max_relationship_depth=1), clone(featurizer)
    ).set_output(transform=library)
    union_out = union.fit_transform(X[:, :1])
    prefix = "relationalfeaturizer-2__"
    assert [n for n in union.get_feature_names_out() if n.startswith(prefix)] == [
        prefix + n for n in names
    ]
    if library == "default":
        assert_features_equal(out[:, :-1], expected)
        assert_features_equal(union_out[:, -len(names) :], expected)
        return
    assert type(out).__module__.split(".")[0] == library
    assert_features_equal(
        _decoded(_unprefixed(out, "rel__", names, library), fitted), expected
    )
    assert_features_equal(
        _decoded(_unprefixed(union_out, prefix, names, library), fitted), expected
    )
