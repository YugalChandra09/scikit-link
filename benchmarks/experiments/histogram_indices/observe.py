"""Measure one held-out numeric or relational forest fit in a fresh process."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.datasets import make_relational_regression
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)

CASES = ("wide", "har", "temporal")


def main() -> None:
    """Use training rows for all learned state and evaluate a reserved batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    case, seed = args.case, args.seed
    rng = np.random.default_rng(seed)
    params: dict[str, Any] = dict(
        n_estimators=8, max_depth=4, n_jobs=1, random_state=seed
    )
    model: Any
    w = None
    if case == "wide":
        X = rng.normal(size=(18000, 80))
        X[:, 1::3] = np.round(X[:, 1::3], 1)
        X[:, 2::3] = np.round(X[:, 2::3])
        y = X[:, 0] + X[:, 1] * X[:, 2] + np.abs(X[:, 3]) + rng.normal(size=len(X))
        X[rng.random(X.shape) < 0.04] = np.nan
        w = rng.integers(1, 5, size=len(X))
        model = RelationalRandomForestRegressor(**params)
    elif case == "har":
        pop = pd.read_parquet(args.cache / "har-pop.parquet")
        X = np.load(args.cache / "har-reference.npy")
        y = pop.y.to_numpy()
        assert len(X) == len(pop)
        train = np.flatnonzero(pop.train)
        test = np.flatnonzero(~pop.train)
        assert not np.intersect1d(pop.block.iloc[train], pop.block.iloc[test]).size
        model = RelationalRandomForestClassifier(**params)
    else:
        db, frame, y = make_relational_regression(
            1200,
            with_time=True,
            signal="mixed",
            n_child_rows=(0, 12),
            missing_rate=0.05,
            random_state=seed,
            output="pandas",
        )
        X = frame.to_numpy()
        assert len(np.unique(X[:, 0])) == len(X)
        model = RelationalRandomForestRegressor(
            db,
            entity="customers",
            key=0,
            time=1,
            max_relationship_depth=2,
            max_conditions=0,
            **params,
        )
    if case != "har":
        train, test = train_test_split(
            np.arange(len(X)), test_size=0.25, random_state=seed
        )
    assert not np.intersect1d(train, test).size
    train_x, test_x = X[train], X[test]
    weights = None if w is None else w[train]
    row: dict[str, Any] = {
        "case": case,
        "seed": seed,
        "n_train": len(train),
        "n_test": len(test),
        "train_digest": digest(train),
        "test_digest": digest(test),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    }
    with sklink.config_context(tree_kernels="numpy"):
        measure(row, "fit", lambda: model.fit(train_x, y[train], sample_weight=weights))
        predict = model.predict_proba if case == "har" else model.predict
        pred = measure(row, "predict", lambda: predict(test_x))
        np.testing.assert_array_equal(predict(test_x[:1]), pred[:1])
        row["prediction_digest"] = digest(pred)
        row["leaves_digest"] = digest(model.apply(test_x))
        if case == "har":
            row["score"] = float(
                f1_score(y[test], model.classes_[pred.argmax(axis=1)], average="macro")
            )
        else:
            row["score"] = float(root_mean_squared_error(y[test], pred))
    if case != "temporal":
        reference = (
            RandomForestClassifier if case == "har" else RandomForestRegressor
        )(**params)
        reference.fit(train_x, y[train], sample_weight=weights)
        reference_pred = reference.predict(test_x)
        row["reference"] = float(
            f1_score(y[test], reference_pred, average="macro")
            if case == "har"
            else root_mean_squared_error(y[test], reference_pred)
        )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
