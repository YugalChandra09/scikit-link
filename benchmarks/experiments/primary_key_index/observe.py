"""Measure construction, training and held-out prediction on real event histories."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context
from sklink.feature_extraction import RelationalFeaturizer


def events_for(case: str, data: Path) -> pd.DataFrame:
    """Read transaction or rating events and normalize their four columns."""
    if case == "bank":
        source = data / "pkdd99" / "trans.asc"
        expected = "75ab2f39df9d79d79c5c900de90ddd28248b689f214598ac9fa2ff0f574a70d2"
    else:
        source = data / "ml-1m.zip"
        expected = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected input digest for {source.name}")
    if case == "bank":
        cols = ["trans_id", "account_id", "date", "amount"]
        events = pd.read_csv(source, sep=";", usecols=cols)[cols]
        events.columns = ["id", "owner", "time", "value"]
        events["time"] = pd.to_datetime(events.time.astype(str), format="%y%m%d")
    else:
        with ZipFile(source) as archive, archive.open("ml-1m/ratings.dat") as stream:
            events = pd.read_csv(
                stream,
                sep=":",
                header=None,
                usecols=[2, 4, 6],
                names=["user", "s1", "owner", "s2", "value", "s3", "time"],
                nrows=2048 if case == "small" else None,
            )
        events["id"] = np.arange(len(events))
        events["time"] = pd.to_datetime(events.time, unit="s")
    return events


def main() -> None:
    """Time a pipeline with fixed inputs and emit replayable paired evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["movies", "bank", "small"])
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    events = events_for(args.case, args.data)
    last = events.sort_values(["owner", "time", "id"]).drop_duplicates(
        "owner", keep="last"
    )
    owners = last[["owner"]].reset_index(drop=True)
    x = (
        last[["owner", "time"]]
        .rename(columns={"time": "cutoff"})
        .reset_index(drop=True)
    )
    y = last.value.to_numpy()
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=417)
    row: dict[str, Any] = dict(
        case=args.case,
        events=len(events),
        owners=len(y),
        split=digest(np.r_[train, test]),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    with config_context(cache_bytes=0):
        db = measure(
            row,
            "build",
            lambda: Database(
                {"entities": owners, "events": events},
                primary_keys={"entities": "owner", "events": "id"},
                relationships=[("events.owner", "entities.owner")],
                time_columns={"events": "time"},
            ),
        )
        feature = RelationalFeaturizer(
            db,
            entity="entities",
            key="owner",
            time="cutoff",
            primitives=["count", "sum", "mean"],
            conditional=False,
        )
        model = make_pipeline(
            feature, DecisionTreeRegressor(max_depth=4, random_state=417)
        )
        measure(row, "fit", lambda: model.fit(x.iloc[train], y[train]))
        pred = measure(row, "predict", lambda: model.predict(x.iloc[test]))
        row.update(
            names=feature.get_feature_names_out().tolist(),
            train_features=digest(feature.transform(x.iloc[train])),
            test_features=digest(feature.transform(x.iloc[test])),
            prediction=digest(pred),
            rmse=root_mean_squared_error(y[test], pred),
        )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
