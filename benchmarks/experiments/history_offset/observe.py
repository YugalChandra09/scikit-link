"""Score a fixed historical offset and a direct forecaster on one future period."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import root_mean_squared_error

from benchmarks.experiments.aggregation.movielens import read_ratings
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, rebind
from sklink.feature_extraction import RelationalFeaturizer

ORIGINS = {
    "ml100k": ("1998-03-29",),
    "ml1m": ("2000-10-01", "2000-12-01"),
    "bikes": ("2012-01-02", "2012-05-07", "2012-09-03"),
}
ARCHIVES = {
    "ml1m": (
        "ml-1m.zip",
        "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    ),
    "bikes": (
        "uci-bike.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
}
KEY = ["series", "cutoff"]


def data(case: str, cache: Path) -> pd.DataFrame:
    """Keep past measurements, their availability time and forecast-time covariates."""
    if case == "ml100k":
        frame = read_ratings(cache / "ml-100k.zip")
    else:
        name, expected = ARCHIVES[case]
        path = cache / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive checksum mismatch for {case}")
        with ZipFile(path) as archive:
            if case == "bikes":
                with archive.open("hour.csv") as source:
                    hours = pd.read_csv(
                        source, usecols=["dteday", "hr", "holiday", "cnt"]
                    )
                start = pd.to_datetime(hours.dteday) + pd.to_timedelta(
                    hours.hr, unit="h"
                )
                return pd.DataFrame(
                    {
                        "series": start.dt.day_of_week * 24 + start.dt.hour,
                        "start": start,
                        "time": start + pd.Timedelta(hours=1),
                        "value": hours.cnt,
                        "hour": hours.hr,
                        "weekday": start.dt.day_of_week,
                        "month": start.dt.month,
                        "holiday": hours.holiday,
                    }
                ).sort_values("start", ignore_index=True)
            with archive.open("ml-1m/ratings.dat") as source:
                arr = np.loadtxt(
                    (line.replace(b"::", b" ") for line in source), dtype=np.int64
                )
            frame = pd.DataFrame(arr, columns=["user", "film", "stars", "time"])
            frame["time"] = pd.to_datetime(frame.time, unit="s")
    frame = frame.sort_values(["time", "user", "film"], ignore_index=True)
    return frame.rename(columns={"film": "series", "stars": "value"}).assign(
        start=frame.time
    )[["series", "start", "time", "value"]]


def queries(
    source: pd.DataFrame, cutoff: pd.Timestamp, step: pd.Timedelta
) -> pd.DataFrame:
    """Select the first recorded future event of each already-observed series."""
    available = source.loc[source.time < cutoff, "series"].unique()
    future = source[source.start.between(cutoff, cutoff + step, inclusive="left")]
    targets = future[future.series.isin(available)].drop_duplicates("series")
    return targets.assign(cutoff=cutoff).sort_values("series", ignore_index=True)


def anchor(events: pd.DataFrame, query: pd.DataFrame) -> np.ndarray:
    """Compute all anchor values using only measurements before each row's cutoff."""
    out = np.empty(len(query))
    for cutoff, positions in query.groupby("cutoff", sort=False).indices.items():
        past = events[events.time < cutoff]
        groups = past.groupby("series").value.agg(["sum", "count"])
        means = (groups["sum"] + 10 * past.value.mean()) / (groups["count"] + 10)
        out[positions] = query.iloc[positions].series.map(means).to_numpy()
    assert np.isfinite(out).all()
    return out


def database(events: pd.DataFrame, series: np.ndarray) -> Database:
    """Only measured values and their timestamps enter the event table."""
    return Database(
        {
            "series": pd.DataFrame({"series": series}),
            "events": events[["series", "value", "time"]]
            .reset_index(drop=True)
            .rename_axis("id")
            .reset_index(),
        },
        primary_keys={"series": "series", "events": "id"},
        relationships=[("events.series", "series.series")],
        time_columns={"events": "time"},
    )


def matrix(
    feature: RelationalFeaturizer, query: pd.DataFrame, h: np.ndarray
) -> np.ndarray:
    """Use the same model inputs in direct and residual training."""
    calendar = [c for c in ("hour", "weekday", "month", "holiday") if c in query]
    return np.column_stack(
        (feature.transform(query[KEY]), query[calendar].to_numpy(), h)
    )


def audit(
    feature: RelationalFeaturizer,
    events: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    keys: np.ndarray,
) -> int:
    """Check every cutoff using physical deletion and an independent anchor formula."""
    combined = pd.concat([train, test], ignore_index=True)
    n = 0
    for cutoff, group in combined.groupby("cutoff"):
        probe = group.iloc[:2]
        snapshot = events[events.time < cutoff]
        changed = snapshot.iloc[:1].copy()
        changed["series"] = probe.series.iloc[0]
        changed["time"] = cutoff
        changed["value"] = 1_000_000
        expected = feature.transform(probe[KEY])
        for visible in (snapshot, pd.concat([snapshot, changed], ignore_index=True)):
            bound = rebind(feature, database(visible, keys))
            np.testing.assert_array_equal(bound.transform(probe[KEY]), expected)
            observed = anchor(visible, probe)
            for j, key in enumerate(probe.series):
                history = snapshot.loc[snapshot.series == key, "value"]
                target = (history.sum() + 10 * snapshot.value.mean()) / (
                    len(history) + 10
                )
                np.testing.assert_allclose(observed[j], target)
        changed["time"] = cutoff - pd.Timedelta(seconds=1)
        perturbed = pd.concat([snapshot, changed], ignore_index=True)
        assert anchor(perturbed, probe)[0] != anchor(snapshot, probe)[0]
        # The global shrinkage term legitimately shares earlier information.
        # In contrast, raw per-series features must isolate other owners.
        perturbed_features = rebind(feature, database(perturbed, keys)).transform(
            probe[KEY]
        )
        assert not np.array_equal(perturbed_features[:1], expected[:1], equal_nan=True)
        np.testing.assert_array_equal(perturbed_features[1:], expected[1:])
        n += 1
    return n


def main() -> None:
    """Measure the registered estimator, transformations, baselines and ablations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("case", choices=ORIGINS)
    parser.add_argument("index", type=int)
    parser.add_argument("method", choices=("history", "direct", "residual", "audit"))
    args = parser.parse_args()
    case = args.case
    cutoff = pd.Timestamp(ORIGINS[case][args.index])
    step = pd.Timedelta(days=7 if case == "bikes" else 14)
    source = data(case, args.cache)
    # Both complete movie horizons and complete bike weeks must be observable.
    assert source.time.max() >= cutoff + step
    train = pd.concat(
        [queries(source, cutoff - i * step, step) for i in range(8, 0, -1)],
        ignore_index=True,
    )
    train = train.loc[train.time < cutoff].reset_index(drop=True)
    test = queries(source, cutoff, step)
    assert train.time.max() < cutoff
    assert train.start.max() < cutoff
    assert test.start.min() >= cutoff
    assert not train.duplicated(KEY).any()
    assert test.series.is_unique
    events = source.loc[source.time < cutoff, ["series", "time", "value"]].copy()
    del source
    series = np.sort(events.series.unique())
    row: dict[str, Any] = {
        "case": case,
        "origin": str(cutoff.date()),
        "method": args.method,
        "train_n": len(train),
        "test_n": len(test),
        "train_digest": digest(
            pd.util.hash_pandas_object(train, index=False).to_numpy()
        ),
        "test_digest": digest(pd.util.hash_pandas_object(test, index=False).to_numpy()),
    }

    def fitted() -> RelationalFeaturizer:
        return RelationalFeaturizer(
            database(events, series), entity="series", key="series", time="cutoff"
        ).fit(train[KEY])

    if args.method == "audit":
        row["audited_origins"] = audit(fitted(), events, train, test, series)
    elif args.method == "history":
        pred = measure(row, "predict", lambda: anchor(events, test))
        row.update(
            rmse=float(root_mean_squared_error(test.value, pred)),
            prediction_digest=digest(pred),
        )
    else:

        def features() -> tuple[RelationalFeaturizer, np.ndarray, np.ndarray]:
            feature = fitted()
            h = anchor(events, train)
            return feature, matrix(feature, train, h), h

        feature, X, h = measure(row, "features", features)
        learner = LGBMRegressor(
            n_estimators=100, random_state=0, n_jobs=1, verbosity=-1
        )
        target = (
            train.value.to_numpy() - h
            if args.method == "residual"
            else train.value.to_numpy()
        )
        measure(row, "learner", lambda: learner.fit(pd.DataFrame(X), target))

        def predict(query: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            base = anchor(events, query)
            f = np.asarray(learner.predict(pd.DataFrame(matrix(feature, query, base))))
            complete = base + f if args.method == "residual" else f
            return complete, (base + complete) * 0.5

        full, half = measure(row, "predict", lambda: predict(test))
        solo, solo_half = predict(test.iloc[:1])
        np.testing.assert_array_equal(full[:1], solo)
        np.testing.assert_array_equal(half[:1], solo_half)
        row.update(
            rmse=float(root_mean_squared_error(test.value, full)),
            half_rmse=float(root_mean_squared_error(test.value, half)),
            prediction_digest=digest(full),
            half_digest=digest(half),
            feature_digest=digest(X),
        )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
