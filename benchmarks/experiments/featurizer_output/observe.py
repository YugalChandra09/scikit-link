"""Observe fit, cold and steady prediction for one paired featurizer workload."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, rebind
from sklink.feature_extraction import RelationalFeaturizer

SOURCES = {
    "har": (
        "uci-har-inner.zip",
        "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0",
    ),
    "bike": (
        "uci-bike.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
}


def frame(df: pd.DataFrame, backend: str) -> Any:
    """Convert both the population and the related tables to the requested backend."""
    return df if backend == "pandas" else pl.from_pandas(df)


def load(
    case: str, backend: str, cache: Path
) -> tuple[pd.DataFrame, np.ndarray, int, Database, list[str]]:
    """Build the original HAR split or the chronological daily Bike workload."""
    name, expected = SOURCES[case]
    path = cache / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {name} archive")
    with ZipFile(path) as archive:
        if case == "har":
            matrices, targets, blocks = [], [], []
            for split in ("train", "test"):
                prefix = f"UCI HAR Dataset/{split}/"
                with archive.open(prefix + f"X_{split}.txt") as stream:
                    matrices.append(np.loadtxt(stream))
                with archive.open(prefix + f"y_{split}.txt") as stream:
                    targets.append(np.loadtxt(stream, dtype=int))
                with archive.open(
                    prefix + f"Inertial Signals/body_acc_x_{split}.txt"
                ) as stream:
                    signal = np.loadtxt(stream)
                    blocks.append(signal.reshape(-1, 8, 16).mean(axis=2))
            X = pd.DataFrame(
                np.vstack(matrices),
                columns=[f"sensor_{j}" for j in range(matrices[0].shape[1])],
            )
            y = np.concatenate(targets)
            cut = len(targets[0])
            events = pd.DataFrame(
                {
                    "owner": np.repeat(np.arange(len(X)), 8),
                    "reading": np.vstack(blocks).ravel(),
                }
            )
            time = {}
        else:
            with archive.open("hour.csv") as stream:
                hourly = pd.read_csv(stream, parse_dates=["dteday"])
            days = pd.Index(sorted(hourly.dteday.unique()))
            groups = days.get_indexer(hourly.dteday)
            X = pd.DataFrame(
                {
                    "weekday": days.day_of_week,
                    "month": days.month,
                    "cutoff": days + pd.Timedelta(hours=12),
                }
            )
            y = np.bincount(groups, weights=hourly.cnt)
            cut = len(X) * 3 // 4
            events = pd.DataFrame(
                {
                    "owner": groups,
                    "reading": hourly.cnt,
                    "closed": hourly.dteday + pd.to_timedelta(hourly.hr + 1, unit="h"),
                }
            )
            time = {"events": "closed"}
    X["id"] = np.arange(len(X))
    events["row"] = np.arange(len(events))
    db = Database(
        {"entity": frame(X[["id"]], backend), "events": frame(events, backend)},
        primary_keys={"entity": "id", "events": "row"},
        relationships=[("events.owner", "entity.id")],
        time_columns=time,
    )
    return X, y, cut, db, ["mean(events.reading)", "count(events)"]


def main() -> None:
    """Measure in a fresh worker, then audit exact outputs and the snapshot."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=SOURCES)
    p.add_argument("backend", choices=("pandas", "polars"))
    p.add_argument("size", type=int, choices=(32, 16384))
    p.add_argument("seed", type=int)
    p.add_argument("--cache", required=True, type=Path)
    args = p.parse_args()
    X, y, cut, db, expressions = load(args.case, args.backend, args.cache)
    ids = np.resize(
        np.random.default_rng(args.seed).permutation(np.arange(cut, len(X))), args.size
    )
    xt = frame(X.iloc[:cut], args.backend)
    xb = frame(X.iloc[ids], args.backend)
    xf = frame(X.iloc[cut:], args.backend)
    feature = RelationalFeaturizer(
        db,
        entity="entity",
        key="id",
        time="cutoff" if args.case == "bike" else None,
        include=expressions,
    )
    learner: Any = (
        DecisionTreeRegressor if args.case == "bike" else DecisionTreeClassifier
    )(max_depth=2, random_state=17)
    pipe = make_pipeline(feature, learner)
    row: dict[str, Any] = dict(
        case=args.case,
        backend=args.backend,
        n=args.size,
        seed=args.seed,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
        order=digest(ids),
        n_train=cut,
        n_test=len(X) - cut,
    )
    measure(row, "fit", lambda: pipe.fit(xt, y[:cut]))
    pred = measure(row, "cold", lambda: pipe.predict(xb))
    times, rss, increases = [], [row["cold_rss_mib"]], [row["cold_increase_mib"]]
    for _ in range(5):
        timing: dict[str, Any] = {}
        np.testing.assert_array_equal(
            measure(timing, "predict", lambda: pipe.predict(xb)), pred
        )
        times.append(timing["predict_s"])
        rss.append(timing["predict_rss_mib"])
        increases.append(timing["predict_increase_mib"])
    row.update(
        predict_s=median(times),
        predict_rss_mib=max(rss),
        predict_increase_mib=max(increases),
        warm_times=times,
        prediction=digest(pred),
    )
    features = feature.transform(xb)
    row["features"] = digest(features)
    row["names"] = hashlib.sha256(
        json.dumps(feature.get_feature_names_out().tolist()).encode()
    ).hexdigest()
    full = pipe.predict(xf)
    row["score"] = float(
        (root_mean_squared_error if args.case == "bike" else accuracy_score)(
            y[cut:], full
        )
    )
    np.testing.assert_array_equal(pred, full[ids - cut])
    if args.case == "bike":
        events = db.table("events", output="pandas")
        limit = events.owner.map(X.set_index("id").cutoff)
        keep = events.closed < limit
        assert (events.closed == limit).any()
        shortened = db.with_tables(events=frame(events.loc[keep], args.backend))
        physical = rebind(feature, shortened).transform(xb)
        np.testing.assert_array_equal(features, physical)
        np.testing.assert_array_equal(learner.predict(physical), pred)
        row["deleted_events"] = int((~keep).sum())
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
