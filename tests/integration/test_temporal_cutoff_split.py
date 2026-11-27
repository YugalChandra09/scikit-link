"""TemporalCutoffSplit through its public API and inside scikit-learn tools."""

import datetime as dt
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from sklink.model_selection import TemporalCutoffSplit

DAY = np.timedelta64(1, "D")
START = np.datetime64("2024-01-01", "D")


def population(cutoffs):
    """Population as an object array: an entity key and the cutoff column."""
    X = np.empty((len(cutoffs), 2), dtype=object)
    X[:, 0] = np.arange(len(cutoffs)) % 7
    X[:, 1] = START + np.asarray(cutoffs) * DAY
    return X


def expected_train(unique, test_start, offset, max_train_size):
    """Every cutoff before the test block whose label period ends in time."""
    first_test = unique[test_start]
    allowed = [c for c in unique if c < first_test and c + offset <= first_test]
    return set(allowed[-max_train_size:] if max_train_size else allowed)


durations = st.one_of(
    st.none(),
    st.integers(0, 4).map(lambda d: f"{d}D"),
    st.integers(0, 96).map(lambda h: dt.timedelta(hours=h)),
)
test_sizes = st.one_of(st.none(), st.integers(1, 3), st.floats(0.05, 0.45))


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    cutoffs=st.lists(st.integers(0, 30), min_size=1, max_size=80),
    n_splits=st.integers(2, 5),
    gap=durations,
    label_horizon=durations,
    test_size=test_sizes,
    max_train_size=st.one_of(st.none(), st.integers(1, 4)),
)
def test_splits_respect_cutoff_order(
    cutoffs, n_splits, gap, label_horizon, test_size, max_train_size
):
    """A-MS-1: disjoint sets, whole cutoffs on one side (MS-02), every training
    cutoff early enough for the test block (MS-03, MS-04), expanding or sliding
    windows (MS-05)."""
    X = population(cutoffs)
    cv = TemporalCutoffSplit(
        time=1,
        n_splits=n_splits,
        gap=gap,
        label_horizon=label_horizon,
        test_size=test_size,
        max_train_size=max_train_size,
    )
    values = X[:, 1].astype("datetime64[D]")
    unique = np.unique(values)
    offset = sum(
        (
            np.timedelta64(d) if isinstance(d, dt.timedelta) else int(d[:-1]) * DAY
            for d in (gap, label_horizon)
            if d is not None
        ),
        start=np.timedelta64(0, "D"),
    )

    if isinstance(test_size, float):
        feasible = None  # block edges are approximate; checked below when it fits
    else:
        width = unique.size // (n_splits + 1) if test_size is None else test_size
        first = unique.size - n_splits * width
        feasible = (
            width >= 1
            and first >= 1
            and bool(expected_train(unique, first, offset, None))
        )
    if feasible is False:
        with pytest.raises(ValueError, match=f"X has {unique.size} distinct cutoffs"):
            list(cv.split(X))
        return
    try:
        splits = list(cv.split(X))
    except ValueError as error:
        message = str(error)
        splits = None
    if splits is None:
        assert feasible is None
        assert f"X has {unique.size} distinct cutoffs" in message
        return

    assert len(splits) == n_splits
    assert cv.get_n_splits(X) == n_splits
    previous_test_end = None
    for train, test in splits:
        assert train.size
        assert test.size
        assert np.intersect1d(train, test).size == 0
        assert np.all(np.diff(train) > 0)
        assert np.all(np.diff(test) > 0)
        train_cutoffs, test_cutoffs = set(values[train]), set(values[test])
        # MS-02: every sample of a cutoff is on the same side.
        np.testing.assert_array_equal(
            np.flatnonzero(np.isin(values, list(test_cutoffs))), test
        )
        np.testing.assert_array_equal(
            np.flatnonzero(np.isin(values, list(train_cutoffs))), train
        )
        # MS-03 and MS-04.
        first_test = min(test_cutoffs)
        assert max(train_cutoffs) < first_test
        assert max(train_cutoffs) + offset <= first_test
        # The window holds exactly the cutoffs allowed, the most recent first.
        test_start = int(np.searchsorted(unique, first_test))
        assert train_cutoffs == expected_train(
            unique, test_start, offset, max_train_size
        )
        # Test blocks are consecutive and move forward.
        if previous_test_end is not None:
            assert first_test == unique[previous_test_end]
        previous_test_end = int(np.searchsorted(unique, max(test_cutoffs))) + 1
        if isinstance(test_size, int):
            assert len(test_cutoffs) == test_size
    assert previous_test_end == unique.size


def test_matches_time_series_split_with_one_sample_per_cutoff():
    X = population(np.arange(20))

    for params in ({}, {"test_size": 3}, {"max_train_size": 4}):
        ours = TemporalCutoffSplit(1, n_splits=4, **params).split(X)
        theirs = TimeSeriesSplit(n_splits=4, **params).split(X)
        for (train_a, test_a), (train_b, test_b) in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(test_a, test_b)


def as_sets(splits, order):
    """Splits as sets of original sample ids, given the row order used."""
    return [(frozenset(order[train]), frozenset(order[test])) for train, test in splits]


def test_unsorted_and_sorted_x_give_the_same_splits():
    """A-MS-4."""
    rng = np.random.default_rng(0)
    cutoffs = rng.integers(0, 12, size=80)
    sorted_order = np.argsort(cutoffs, kind="stable")
    shuffled_order = rng.permutation(80)
    cv = TemporalCutoffSplit(1, n_splits=3, label_horizon="2D", test_size=0.2)

    from_sorted = as_sets(cv.split(population(cutoffs[sorted_order])), sorted_order)
    from_shuffled = as_sets(
        cv.split(population(cutoffs[shuffled_order])), shuffled_order
    )

    assert from_sorted == from_shuffled


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_dataframes_are_read_by_column_name(library):
    module = pytest.importorskip(library)
    cutoffs = START + np.repeat(np.arange(6), 3) * DAY
    frame = module.DataFrame(
        {"customer_id": np.arange(18), "cutoff": cutoffs.astype("datetime64[us]")}
    )
    cv = TemporalCutoffSplit("cutoff", n_splits=2, gap="1D")
    reference = TemporalCutoffSplit(1, n_splits=2, gap="1D")

    by_name = list(cv.split(frame))
    by_position = list(TemporalCutoffSplit(1, n_splits=2, gap="1D").split(frame))
    from_array = list(reference.split(population(np.repeat(np.arange(6), 3))))

    for (a, b), (c, d), (e, f) in zip(by_name, by_position, from_array, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        np.testing.assert_array_equal(a, e)
        np.testing.assert_array_equal(b, f)


def test_timezone_aware_cutoffs_compare_in_utc():
    pd = pytest.importorskip("pandas")
    times = pd.to_datetime(
        ["2024-01-02 01:00", "2024-01-01 23:00", "2024-01-02 00:00"] * 3
    )
    naive = pd.DataFrame({"cutoff": times})
    aware = pd.DataFrame({"cutoff": times.tz_localize("UTC").tz_convert("Asia/Tokyo")})
    cv = TemporalCutoffSplit("cutoff", n_splits=2, test_size=1)

    for (a, b), (c, d) in zip(cv.split(aware), cv.split(naive), strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


@pytest.mark.parametrize(
    "duration",
    ["36h", "1D12h", dt.timedelta(hours=36), np.timedelta64(36, "h"), " 2160 min "],
)
def test_duration_formats_are_equivalent(duration):
    X = population(np.repeat(np.arange(10), 2))
    reference = list(
        TemporalCutoffSplit(1, n_splits=3, gap=dt.timedelta(hours=36)).split(X)
    )

    splits = list(TemporalCutoffSplit(1, n_splits=3, gap=duration).split(X))

    for (a, b), (c, d) in zip(splits, reference, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_python_dates_and_datetime64_arrays_are_temporal():
    days = [dt.date(2024, 1, d) for d in (5, 1, 3, 2, 4, 1)]
    X = np.empty((6, 2), dtype=object)
    X[:, 0] = days
    X[:, 1] = 0
    X64 = np.array(days, dtype="datetime64[D]").reshape(-1, 1)
    cv = TemporalCutoffSplit(0, n_splits=2, test_size=2)

    for (a, b), (c, d) in zip(cv.split(X), cv.split(X64), strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_groups_are_ignored_with_a_warning():
    """MS-08: the same entity may appear on both sides."""
    X = population(np.repeat(np.arange(6), 2))
    cv = TemporalCutoffSplit(1, n_splits=2)

    with pytest.warns(UserWarning, match="groups parameter is ignored"):
        with_groups = list(cv.split(X, groups=X[:, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        without = list(cv.split(X))

    for (a, b), (c, d) in zip(with_groups, without, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_clone_repr_and_params_work_like_scikit_learn():
    cv = TemporalCutoffSplit("cutoff", n_splits=3, label_horizon="30D")

    copy = clone(cv)

    assert copy is not cv
    assert copy.get_params() == cv.get_params()
    assert "label_horizon='30D'" in repr(cv)
    assert copy.set_params(n_splits=4).n_splits == 4
    with pytest.raises(ValueError, match="Invalid parameter 'shuffle'"):
        cv.set_params(shuffle=True)


@pytest.mark.parametrize(
    ("X", "params", "error", "message"),
    [
        (
            population([1, 2, 3]),
            {"time": "cutoff"},
            ValueError,
            "X has no column names",
        ),
        (population([1, 2, 3]), {"time": 5}, ValueError, "out of range"),
        (population([1, 2, 3]), {"time": 0}, ValueError, "must hold dates"),
        (np.array([["2024-01-01"]] * 3), {"time": 0}, ValueError, "must hold dates"),
        (
            np.array(["2024-01-01", "NaT", "2024-01-03"], dtype="datetime64[D]")[
                :, None
            ],
            {"time": 0},
            ValueError,
            "missing values",
        ),
        (
            np.array([[dt.date(2024, 1, 1)], [None]], dtype=object),
            {"time": 0},
            ValueError,
            "missing values",
        ),
        (
            population(range(5)),
            {"time": 1, "n_splits": 5},
            ValueError,
            "5 distinct cutoffs",
        ),
        (
            population(range(5)),
            {"time": 1, "label_horizon": "9D"},
            ValueError,
            "at most 0",
        ),
        (population(range(5)), {"time": 1, "gap": "-1D"}, ValueError, "non-negative"),
        (
            population(range(5)),
            {"time": 1, "label_horizon": dt.timedelta(days=-1)},
            ValueError,
            "non-negative",
        ),
        (
            population(range(5)),
            {"time": 1, "gap": np.timedelta64(-1, "D")},
            ValueError,
            "non-negative",
        ),
        (
            population(range(5)),
            {"time": 1, "gap": "1M"},
            ValueError,
            "unknown unit 'M'",
        ),
        (
            population(range(5)),
            {"time": 1, "gap": "soon"},
            ValueError,
            "not a duration",
        ),
        (population(range(5)), {"time": 1, "gap": 3}, TypeError, "gap must be None"),
        (population(range(5)), {"time": 1, "n_splits": 1}, ValueError, "at least 2"),
        (
            population(range(5)),
            {"time": 1, "test_size": 1.5},
            ValueError,
            r"in \(0, 1\)",
        ),
        (population(range(5)), {"time": 1, "test_size": 0}, ValueError, "at least 1"),
        (
            population(range(5)),
            {"time": 1, "max_train_size": 0},
            ValueError,
            "at least 1",
        ),
        (population(range(5)), {"time": 1.0}, TypeError, "time must be"),
    ],
)
def test_invalid_input_raises(X, params, error, message):
    cv = TemporalCutoffSplit(**params)

    with pytest.raises(error, match=message):
        list(cv.split(X))


def test_missing_and_non_temporal_dataframe_columns_raise():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(
        {
            "cutoff": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
            "amount": [1.0, 2.0, 3.0],
        }
    )

    with pytest.raises(ValueError, match="'when' is not a column of X"):
        list(TemporalCutoffSplit("when", n_splits=2).split(X))
    with pytest.raises(ValueError, match="'amount' of X must hold dates"):
        list(TemporalCutoffSplit("amount", n_splits=2).split(X))
    with pytest.raises(ValueError, match="'cutoff' of X has missing values"):
        list(TemporalCutoffSplit("cutoff", n_splits=2).split(X))


def temporal_frame():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 240
    cutoff = START + rng.integers(0, 12, size=n) * np.timedelta64(30, "D")
    features = rng.normal(size=(n, 2))
    X = pd.DataFrame(
        {
            "cutoff": cutoff.astype("datetime64[us]"),
            "f0": features[:, 0],
            "f1": features[:, 1],
        }
    )
    y = (features[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return X, y


def numeric_pipeline(estimator):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline

    features = ColumnTransformer([("keep", "passthrough", ["f0", "f1"])])
    return make_pipeline(features, estimator)


def test_cross_validate_and_grid_search_accept_the_splitter():
    """The splitter works as ``cv=`` in scikit-learn tools (smoke run)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, cross_validate

    X, y = temporal_frame()
    cv = TemporalCutoffSplit("cutoff", n_splits=4, label_horizon="30D")
    model = numeric_pipeline(LogisticRegression())

    scores = cross_validate(model, X, y, cv=cv)
    search = GridSearchCV(model, {"logisticregression__C": [0.01, 1.0]}, cv=cv).fit(
        X, y
    )

    assert scores["test_score"].shape == (4,)
    assert np.all(scores["test_score"] > 0.7)
    assert search.best_params_["logisticregression__C"] in (0.01, 1.0)
    assert search.n_splits_ == 4


def test_grid_search_of_a_temporal_relational_model():
    """A-MS-2: a relational model in temporal mode is tuned with the splitter;
    every training cutoff of each split precedes its test cutoffs."""
    from sklearn.model_selection import GridSearchCV

    from sklink.datasets import make_relational_classification
    from sklink.tree import RelationalDecisionTreeClassifier
    from sklink.utils.validation import check_temporal_setup

    database, X, y = make_relational_classification(
        120, with_time=True, n_cutoffs=4, output="numpy", random_state=0
    )
    model = RelationalDecisionTreeClassifier(
        database, entity="customers", key=0, time=1, random_state=0
    )
    cv = TemporalCutoffSplit(time=1, n_splits=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_temporal_setup(model, cv)
        search = GridSearchCV(model, {"max_depth": [1, 3]}, cv=cv).fit(X, y)
    for train, test in cv.split(X):
        assert X[train, 1].max() < X[test, 1].min()
    assert search.n_splits_ == 3
    assert search.best_params_["max_depth"] in (1, 3)
    assert search.best_score_ > 0.9


def test_check_temporal_setup_warns_about_incoherent_validation():
    """MS-11: a temporal split of a static model, or of a model that reads
    another cutoff column, warns; a coherent set-up and other splitters don't."""
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    from sklink.exceptions import SklinkWarning
    from sklink.feature_extraction import RelationalFeaturizer
    from sklink.utils._testing import make_temporal_db  # noqa: PLC2701
    from sklink.utils.validation import check_temporal_setup

    database = make_temporal_db()
    static = make_pipeline(
        RelationalFeaturizer(database, entity="customers", key=0),
        DecisionTreeClassifier(),
    )
    with pytest.warns(SklinkWarning, match="relationalfeaturizer has time=None"):
        check_temporal_setup(static, TemporalCutoffSplit(time=1))
    temporal = RelationalFeaturizer(database, entity="customers", key=0, time="at")
    search = GridSearchCV(temporal, {"max_categories": [1, 2]})
    with pytest.warns(SklinkWarning, match="'at' of X but .* column 'cutoff'"):
        check_temporal_setup(search, TemporalCutoffSplit(time="cutoff"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_temporal_setup(temporal, TemporalCutoffSplit(time="at"))
        check_temporal_setup(static, KFold(3))
        check_temporal_setup(static)
        check_temporal_setup(DecisionTreeClassifier(), TemporalCutoffSplit(time=1))


def test_splitter_and_temporal_model_read_cutoffs_alike():
    """MS-01, MS-10: the splitter and a temporal model read the same instant from
    each cutoff format (aware datetimes in UTC, dates, ``datetime64``) and both
    refuse strings instead of parsing them."""
    from sklink.feature_extraction import RelationalFeaturizer
    from sklink.utils._testing import make_temporal_db  # noqa: PLC2701

    utc = np.array(
        ["2020-03-05T03:00", "2020-06-01T12:00", "2020-03-05T03:00", "2020-09-02"] * 2,
        dtype="datetime64[ns]",
    )
    minus_five = dt.timezone(dt.timedelta(hours=-5))
    aware = [
        v.astype("datetime64[us]").item().replace(tzinfo=dt.UTC).astimezone(minus_five)
        for v in utc
    ]

    def population(cutoffs):
        X = np.empty((8, 2), dtype=object)
        X[:, 0] = np.arange(1, 9)
        X[:, 1] = cutoffs
        return X

    def read(X):
        model = RelationalFeaturizer(
            make_temporal_db(), entity="customers", key=0, time=1
        )
        splits = [
            (train.tolist(), test.tolist())
            for train, test in TemporalCutoffSplit(time=1, n_splits=2).split(X)
        ]
        return model.fit(X).transform(X), splits

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        features, splits = read(population(list(utc)))
        for cutoffs in (aware, [np.datetime64(v) for v in utc]):
            other_features, other_splits = read(population(cutoffs))
            np.testing.assert_array_equal(other_features, features)
            assert other_splits == splits
    strings = population([str(v) for v in utc])
    with pytest.raises(ValueError, match="must hold dates or datetimes"):
        next(TemporalCutoffSplit(time=1, n_splits=2).split(strings))
    with pytest.raises(ValueError, match="must hold dates or datetimes"):
        RelationalFeaturizer(make_temporal_db(), entity="customers", key=0, time=1).fit(
            strings
        )
    mixed = population([aware[0], *[v.replace(tzinfo=None) for v in aware[1:]]])
    for action in (
        lambda: next(TemporalCutoffSplit(time=1, n_splits=2).split(mixed)),
        lambda: RelationalFeaturizer(
            make_temporal_db(), entity="customers", key=0, time=1
        ).fit(mixed),
    ):
        with pytest.raises(ValueError, match="mixes timezone-aware and naive"):
            action()


def test_temporal_split_is_not_optimistic_under_drift():
    """A-MS-3: with drift, KFold over past periods overestimates the score on a
    reserved future period and TemporalCutoffSplit does not.

    The drift is a column of ``X`` that agrees with the label less and less:
    always at the first cutoff, at chance at the last one, which is reserved.
    The relational signal is weak (``flip_y=0.5``), so the model leans on it.
    """
    from sklearn.model_selection import KFold, cross_val_score

    from sklink.datasets import make_relational_classification
    from sklink.tree import RelationalDecisionTreeClassifier

    n_entities, n_cutoffs = 300, 6
    database, X, y = make_relational_classification(
        n_entities,
        with_time=True,
        n_cutoffs=n_cutoffs,
        flip_y=0.5,
        output="numpy",
        random_state=0,
    )
    rng = np.random.default_rng(0)
    period = np.repeat(np.arange(n_cutoffs), n_entities)
    agrees = rng.random(len(y)) < 1.0 - 0.1 * period
    X = np.column_stack([X, np.where(agrees, y, 1 - y).astype(object)])
    future = period == n_cutoffs - 1
    past_X, past_y = X[~future], y[~future]
    model = RelationalDecisionTreeClassifier(
        database, entity="customers", key=0, time=1, max_depth=3, random_state=0
    )

    kfold = cross_val_score(
        model, past_X, past_y, cv=KFold(5, shuffle=True, random_state=0)
    ).mean()
    temporal = cross_val_score(
        model, past_X, past_y, cv=TemporalCutoffSplit(time=1, n_splits=3)
    ).mean()
    reserved = model.fit(past_X, past_y).score(X[future], y[future])

    assert kfold - reserved > 0.03
    assert temporal - reserved < 0.05
    assert kfold - temporal > 0.08
