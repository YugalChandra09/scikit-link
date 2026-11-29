"""Run one pre-registered MovieLens origin in a fresh process."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, root_mean_squared_error

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer

SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
ORIGINS = pd.date_range("1998-02-01", periods=4, freq="14D")
STEP = pd.Timedelta(days=14)


def read_ratings(archive: Path) -> pd.DataFrame:
    """Load only the timestamped interaction table from the frozen archive."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("MovieLens archive does not match the protocol")
    with ZipFile(archive) as source, source.open("ml-100k/u.data") as rows:
        ratings = pd.read_csv(rows, sep="\t", names=["user", "film", "stars", "time"])
    ratings["time"] = pd.to_datetime(ratings["time"], unit="s")
    return ratings.sort_values(["time", "user", "film"]).reset_index(drop=True)


def population(ratings: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Use the first rating in the label horizon for each already observed film."""
    history = ratings.loc[ratings.time < origin, "film"].unique()
    future = ratings[ratings.time.between(origin, origin + STEP, inclusive="left")]
    first = future[future.film.isin(history)].drop_duplicates("film")
    return first[["film", "time", "stars"]].assign(cutoff=origin).sort_values("film")


def featurizer(
    ratings: pd.DataFrame, films: np.ndarray, window: bool
) -> RelationalFeaturizer:
    """Build the film-to-ratings relation, omitting reviewer IDs and demographics."""
    events = ratings[["film", "stars", "time"]].rename_axis("id").reset_index()
    db = Database(
        {"films": pd.DataFrame({"film": films}), "ratings": events},
        primary_keys={"films": "film", "ratings": "id"},
        relationships=[("ratings.film", "films.film")],
        time_columns={"ratings": "time"},
    )
    return RelationalFeaturizer(
        db,
        entity="films",
        key="film",
        time="cutoff",
        windows=["90d"] if window else None,
    )


def check_cutoffs(
    rows: pd.DataFrame,
    films: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    window: bool,
) -> dict[str, int]:
    """Check cutoffs against physical snapshots and causal counterfactuals."""
    feature = featurizer(rows, films, window).fit(train)
    origins = pd.concat([train, test]).groupby("cutoff")
    for cutoff, queries in origins:
        visible = rows[rows.time < cutoff]
        snapshot = featurizer(visible, films, window).fit(train)
        np.testing.assert_array_equal(
            feature.get_feature_names_out(), snapshot.get_feature_names_out()
        )
        np.testing.assert_array_equal(
            feature.transform(queries), snapshot.transform(queries)
        )
    cutoff = test.cutoff.iloc[0]
    visible = rows[rows.time < cutoff]
    probe = test.iloc[:1]
    last = visible[visible.film == probe.film.iloc[0]].iloc[[-1]].copy()
    boundary = last.assign(time=cutoff, stars=99)
    extended = pd.concat([visible, boundary], ignore_index=True)
    expected = feature.transform(probe)
    np.testing.assert_array_equal(
        featurizer(extended, films, window).fit(train).transform(probe), expected
    )
    extended.loc[extended.index[-1], "time"] -= pd.Timedelta(seconds=1)
    if np.array_equal(
        featurizer(extended, films, window).fit(train).transform(probe),
        expected,
        equal_nan=True,
    ):
        raise AssertionError("A visible sentinel did not alter the film's features")
    # With the same timestamp and value, changing the foreign key must isolate
    # the event from the probed film.
    extended.loc[extended.index[-1], "film"] = test.film.iloc[1]
    np.testing.assert_array_equal(
        featurizer(extended, films, window).fit(train).transform(probe), expected
    )
    return {
        "snapshot_origins": origins.ngroups,
        "snapshot_samples": len(train) + len(test),
    }


def history_reference(
    rows: pd.DataFrame, test: pd.DataFrame, binary: bool
) -> np.ndarray:
    """Shrink the film statistic toward the historical global value."""
    history = rows[rows.time < test.cutoff.iloc[0]]
    values = history.stars.le(2) if binary else history.stars
    groups = values.groupby(history.film).agg(["sum", "count"])
    means = (groups["sum"] + 10 * values.mean()) / (groups["count"] + 10)
    return np.asarray(test.film.map(means))


def main() -> None:
    """Time one variant, or verify its leakage controls outside the measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("origin", type=int, choices=range(len(ORIGINS)))
    parser.add_argument("task", choices=["classification", "regression"])
    parser.add_argument("variant", choices=["base", "candidate", "window", "reference"])
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--repeat", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    rows = read_ratings(args.archive)
    cutoff = ORIGINS[args.origin]
    origins = pd.date_range("1997-10-12", cutoff - STEP, freq="14D")
    train = pd.concat([population(rows, t) for t in origins], ignore_index=True)
    test = population(rows, cutoff).reset_index(drop=True)
    assert train.time.max() < cutoff <= test.time.min()
    assert test.time.max() < cutoff + STEP
    assert (train.time >= train.cutoff).all()
    assert (train.time < train.cutoff + STEP).all()
    assert not train.duplicated(["film", "cutoff"]).any()
    assert test.film.is_unique
    binary = args.task == "classification"
    y_train = train.stars.le(2) if binary else train.stars
    y_test = test.stars.le(2) if binary else test.stars
    # Only opaque primary keys occur in the parent table, including future films
    # for referential integrity. The learner never receives the key.
    films = np.sort(rows.film.unique())
    source = Path(sklink.__file__).parent
    subprocess.run(["git", "diff", "--quiet"], cwd=source, check=True)
    result = {
        "origin": str(cutoff.date()),
        "task": args.task,
        "variant": args.variant,
        "repeat": args.repeat,
        "n_train": len(train),
        "n_test": len(test),
        "prevalence": float(test.stars.le(2).mean()),
        "tree": subprocess.check_output(
            ["git", "write-tree"], cwd=source, text=True
        ).strip(),
    }
    for label, data in (("train", train), ("test", test)):
        result[label + "_digest"] = digest(
            pd.util.hash_pandas_object(data, index=False).to_numpy()
        )
    X, query = train[["film", "cutoff"]], test[["film", "cutoff"]]
    window = args.variant == "window"
    if args.audit:
        result.update(check_cutoffs(rows, films, X, query, window))
    else:
        if args.variant == "reference":
            pred = measure(
                result, "predict", lambda: history_reference(rows, query, binary)
            )
        else:
            feature = featurizer(rows, films, window)
            matrix = measure(
                result, "features", lambda: pd.DataFrame(feature.fit_transform(X))
            )
            cls = LGBMClassifier if binary else LGBMRegressor
            learner = cls(n_estimators=100, random_state=0, n_jobs=1, verbosity=-1)
            categories = np.flatnonzero(feature.categorical_features_).tolist()
            measure(
                result,
                "learner",
                lambda: learner.fit(matrix, y_train, categorical_feature=categories),
            )
            predict = learner.predict_proba if binary else learner.predict
            values = measure(
                result,
                "predict",
                lambda: predict(pd.DataFrame(feature.transform(query))),
            )
            values = np.asarray(values)
            pred = values[:, 1] if binary else values
            result["features_digest"] = digest(matrix.to_numpy())
            result["n_features"] = matrix.shape[1]
        result["prediction_digest"] = digest(pred)
        result["score"] = float(
            (average_precision_score if binary else root_mean_squared_error)(
                y_test, pred
            )
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
