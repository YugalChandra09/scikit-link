"""Test exact foreign-key import against a recoded oracle on event histories."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context
from sklink.feature_extraction import RelationalFeaturizer

ARCHIVES = {
    "bike": (
        "uci-bike.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
    "har": (
        "uci-har-inner.zip",
        "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0",
    ),
}


def load(
    case: str, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return entity ranks, times, signals, cutoffs, targets and train size."""
    name, expected = ARCHIVES[case]
    with (data / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected input digest for {name}")
    with ZipFile(data / name) as archive:
        if case == "bike":
            with archive.open("hour.csv") as file:
                frame = pd.read_csv(file).sort_values(["dteday", "hr"])
            day, owner = np.unique(
                frame.dteday.to_numpy(dtype=str), return_inverse=True
            )
            clock = frame.dteday.to_numpy(
                dtype="datetime64[h]"
            ) + frame.hr.to_numpy().astype("timedelta64[h]")
            last = np.r_[owner[1:] != owner[:-1], True]
            signal = frame.cnt.to_numpy(dtype=float)
            return (
                owner,
                clock.astype("datetime64[ns]"),
                signal,
                clock[last].astype("datetime64[ns]"),
                signal[last],
                3 * len(day) // 4,
            )
        signals, labels = [], []
        for phase in ("train", "test"):
            prefix = f"UCI HAR Dataset/{phase}/"
            with archive.open(
                prefix + f"Inertial Signals/body_acc_x_{phase}.txt"
            ) as file:
                signals.append(np.loadtxt(file))
            with archive.open(prefix + f"y_{phase}.txt") as file:
                labels.append(np.loadtxt(file, dtype=int))
    train = len(labels[0])
    target = np.concatenate(labels)
    values = np.vstack(signals)
    width = values.shape[1]
    steps = np.datetime64("2000-01-01", "ns") + np.arange(width + 1) * np.timedelta64(
        20, "ms"
    )
    return (
        np.repeat(np.arange(len(target)), width),
        np.tile(steps[:-1], len(target)),
        values.ravel(),
        np.full(len(target), steps[-1]),
        target,
        train,
    )


def evaluate(
    case: str,
    layout: str,
    owner: np.ndarray,
    clock: np.ndarray,
    signal: np.ndarray,
    cutoff: np.ndarray,
    target: np.ndarray,
    train: int,
    costs: dict[str, Any],
    *,
    oracle: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Construct a real public pipeline after preparing its source tables."""
    rank = np.arange(len(target))
    collision = layout == "collision"
    base = 2**53 if collision and not oracle else 0
    ids = base + 4 * rank
    foreign = ids[owner] + (owner % 2 if collision else 0)
    null = np.arange(len(owner)) % 29 == 0
    obj = layout != "typed" and not oracle
    if obj:
        fk = foreign.astype(object)
        fk[null] = None
    event = {"id": np.arange(len(owner)), "time": clock, "value": signal}
    if case == "bike":
        keys = ["site", "key"]
        parents = pd.DataFrame({"site": rank % 3, "key": ids})
        if obj:
            column = pd.Series(fk, dtype=object)
        else:
            column = pd.Series(foreign, dtype="UInt64")
            column[null] = pd.NA
        child = pd.DataFrame(
            {
                **event,
                "site": owner % 3,
                "key": column,
            }
        )
        query = parents.assign(cutoff=cutoff)
        learner = DecisionTreeRegressor(max_depth=4, random_state=1277)
    else:
        keys = ["key"]
        parents = pl.DataFrame({"key": ids})
        if obj:
            column = pl.Series("key", fk, dtype=pl.Object)
        else:
            column = pl.Series("key", foreign.astype(np.uint64)).scatter(
                np.flatnonzero(null), None
            )
        child = pl.DataFrame(event).with_columns(column)
        query = parents.with_columns(pl.Series("cutoff", cutoff))
        learner = DecisionTreeClassifier(max_depth=4, random_state=1277)
    db = measure(
        costs,
        "build",
        lambda: Database(
            {"entities": parents, "events": child},
            primary_keys={"entities": keys, "events": "id"},
            relationships=[
                ([f"events.{k}" for k in keys], [f"entities.{k}" for k in keys])
            ],
            time_columns={"events": "time"},
            orphans="ignore",
        ),
    )
    feature = RelationalFeaturizer(
        db,
        entity="entities",
        key=keys,
        time="cutoff",
        primitives=["count", "mean", "std"],
        conditional=False,
    )
    pipeline = make_pipeline(feature, learner)
    measure(costs, "fit", lambda: pipeline.fit(query[:train], target[:train]))
    pred = measure(costs, "predict", lambda: pipeline.predict(query[train:]))
    return (
        feature.transform(query[:train]),
        feature.transform(query[train:]),
        pred,
        feature.get_feature_names_out().tolist(),
    )


def main() -> None:
    """Compare measured features and predictions with strictly equivalent small keys."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("layout", choices=["typed", "object", "collision"])
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    data = load(args.dataset, args.data)
    y, split = data[-2:]
    row: dict[str, Any] = dict(
        dataset=args.dataset,
        layout=args.layout,
        events=len(data[0]),
        train_owners=split,
        test_owners=len(y) - split,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    with config_context(cache_bytes=0):
        a, b, p, names = evaluate(args.dataset, args.layout, *data, row, oracle=False)
        x, z, q, oracle_names = evaluate(
            args.dataset, args.layout, *data, {}, oracle=True
        )
    assert names == oracle_names

    def mismatches(m: np.ndarray, n: np.ndarray) -> int:
        return int(
            np.count_nonzero(~np.all((m == n) | (np.isnan(m) & np.isnan(n)), axis=1))
        )

    score = (
        balanced_accuracy_score if args.dataset == "har" else root_mean_squared_error
    )
    row.update(
        train_errors=mismatches(a, x),
        test_errors=mismatches(b, z),
        prediction_errors=int(np.count_nonzero(p != q)),
        prediction=digest(p),
        oracle_prediction=digest(q),
        oracle_features=digest(z),
        score=float(score(y[split:], p)),
        oracle_score=float(score(y[split:], q)),
    )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
