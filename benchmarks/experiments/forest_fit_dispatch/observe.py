"""Measure one public forest fit in a fresh process or compare its weighted draws."""

import argparse
import hashlib
import json
import subprocess
import tracemalloc
from functools import partial
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.inspection import export_text


def bike(
    path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Forecast the day's total at noon from completed hourly rentals on that day."""
    with ZipFile(path) as archive, archive.open("hour.csv") as source:
        hourly = pd.read_csv(
            source, usecols=["dteday", "hr", "cnt"], parse_dates=["dteday"]
        )
    days = pd.Index(sorted(hourly["dteday"].unique()))
    groups = days.get_indexer(hourly["dteday"])
    day = pd.DataFrame({"day": np.arange(len(days))})
    events = pd.DataFrame(
        {
            "hour": np.arange(len(hourly)),
            "day": groups,
            "rentals": hourly["cnt"],
            "closed": hourly["dteday"] + pd.to_timedelta(hourly["hr"] + 1, unit="h"),
        }
    )
    db = Database(
        {"days": day, "hours": events},
        primary_keys={"days": "day", "hours": "hour"},
        relationships=[("hours.day", "days.day")],
        time_columns={"hours": "closed"},
    )
    X = day.assign(cutoff=days + pd.Timedelta(hours=12))
    y = np.bincount(groups, weights=hourly["cnt"])
    cut = len(days) * 3 // 4
    assert X.iloc[:cut]["cutoff"].max() < X.iloc[cut:]["cutoff"].min()
    return (
        X,
        y,
        np.arange(cut),
        np.arange(cut, len(X)),
        {
            "database": db,
            "entity": "days",
            "key": "day",
            "time": "cutoff",
            "max_conditions": 0,
            "max_relationship_depth": 1,
        },
    )


def main() -> None:
    """Fit the specified estimator and fingerprint its public outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["stress", "digits", "bike", "parity"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--trees", type=int, default=32)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--bike", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    options: dict[str, Any] = {}
    if args.case == "bike":
        X, y, train, test, options = bike(args.bike)
    elif args.case in {"digits", "parity"}:
        features, y = load_digits(return_X_y=True)
        if args.case == "parity":
            features, y = features[:240], y[:240]
        X = pd.DataFrame(features)
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.25, stratify=y, random_state=args.seed
        )
        options["class_weight"] = "balanced_subsample"
    else:
        n = 8192
        ids = np.arange(n)
        value = rng.normal(size=n)
        db = Database(
            {
                "owners": {"id": ids},
                "events": {"event": ids, "owner": ids, "value": value},
            },
            primary_keys={"owners": "id", "events": "event"},
            relationships=[("events.owner", "owners.id")],
        )
        options.update(database=db, entity="owners", key="id", max_conditions=0)
        X = pd.DataFrame({"id": ids})
        y = (value + rng.normal(size=n) > 0).astype(int)
        train, test = ids, ids[:128]

    settings = [(1, True, options.get("class_weight"))]
    if args.case == "parity":
        settings = [
            (jobs, boot, weight)
            for jobs in (1, 2)
            for boot in (True, False)
            for weight in (None, "balanced_subsample")
        ]
    for jobs, bootstrap, class_weight in settings:
        row = dict(
            case=args.case,
            seed=args.seed,
            trees=args.trees,
            trace=args.trace,
            jobs=jobs,
            bootstrap=bootstrap,
            class_weight=class_weight,
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(sklink.__file__).parent,
                text=True,
            ).strip(),
        )
        estimator: Any
        if args.case == "bike":
            estimator = RelationalRandomForestRegressor
        else:
            estimator = RelationalRandomForestClassifier
            options["class_weight"] = class_weight
        model = estimator(
            **options,
            n_estimators=args.trees,
            n_jobs=jobs,
            bootstrap=bootstrap,
            random_state=args.seed,
            max_depth=1 if args.case == "stress" else 2,
        )
        fit_params = {}
        if args.case == "parity":
            fit_params["sample_weight"] = (1 + np.arange(len(train))) % 4
        Xtrain, Xtest = X.iloc[train], X.iloc[test]
        with sklink.config_context(tree_kernels="numpy"):
            if args.trace:
                tracemalloc.start()
                model.fit(Xtrain, y[train], **fit_params)
                row["traced_peak_mib"] = tracemalloc.get_traced_memory()[1] / 2**20
                tracemalloc.stop()
            else:
                measure(row, "fit", partial(model.fit, Xtrain, y[train], **fit_params))
            predict = model.predict if args.case == "bike" else model.predict_proba
            prediction = measure(row, "predict", partial(predict, Xtest))
        row["score"] = (
            root_mean_squared_error(y[test], prediction)
            if args.case == "bike"
            else accuracy_score(y[test], model.classes_[prediction.argmax(axis=1)])
        )
        row["prediction"] = digest(prediction)
        row["tree_text"] = hashlib.sha256(
            json.dumps([export_text(t) for t in model.estimators_]).encode()
        ).hexdigest()
        row["draws"] = hashlib.sha256(
            "".join(digest(v) for v in model.estimators_samples_).encode()
        ).hexdigest()
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
