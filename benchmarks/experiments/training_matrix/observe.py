"""Measure wide duplicated regression or small real classification from public fit."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)


def main() -> None:
    """Keep duplicated source entities together and compare a matched sklearn forest."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("duplicates", "breast"))
    p.add_argument("seed", type=int)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    params: dict[str, Any] = dict(
        max_depth=4, n_estimators=8, random_state=args.seed, n_jobs=1
    )
    model: Any
    weights = None
    if args.case == "duplicates":
        original = rng.normal(size=(9000, 384))
        original[:, 1::3] = np.round(original[:, 1::3], 1)
        original[:, 2::3] = np.round(original[:, 2::3])
        y0 = (
            original[:, 0]
            + original[:, 1] * original[:, 2]
            + rng.normal(size=len(original))
        )
        original[rng.random(original.shape) < 0.03] = np.nan
        ids = np.r_[np.arange(9000), rng.choice(9000, 1000, replace=False)]
        unique_train, unique_test = train_test_split(
            np.arange(9000), test_size=0.25, random_state=args.seed
        )
        train = np.flatnonzero(np.isin(ids, unique_train))
        test = np.flatnonzero(np.isin(ids, unique_test))
        assert not np.intersect1d(ids[train], ids[test]).size
        X, y = original[ids], y0[ids]
        del original
        weights = rng.integers(1, 5, size=len(train))
        params["max_features"] = 24
        model = RelationalRandomForestRegressor(**params)
        reference = RandomForestRegressor(**params)
    else:
        X, labels = load_breast_cancer(return_X_y=True)
        y = labels == 0
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.25, stratify=y, random_state=args.seed
        )
        model = RelationalRandomForestClassifier(**params)
        reference = RandomForestClassifier(**params)
    assert not np.intersect1d(train, test).size
    train_x = np.asfortranarray(X[train])
    test_x = X[test]
    row: dict[str, Any] = {
        "case": args.case,
        "seed": args.seed,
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
        predict = model.predict if args.case == "duplicates" else model.predict_proba
        pred = measure(row, "predict", lambda: predict(test_x))
        np.testing.assert_array_equal(predict(test_x[:1]), pred[:1])
        row["prediction_digest"] = digest(pred)
        row["leaves_digest"] = digest(model.apply(test_x))
    reference.fit(train_x, y[train], sample_weight=weights)
    if args.case == "duplicates":
        row["reference"] = float(
            root_mean_squared_error(y[test], reference.predict(test_x))
        )
        row["score"] = float(root_mean_squared_error(y[test], pred))
    else:
        row["reference"] = float(
            roc_auc_score(y[test], reference.predict_proba(test_x)[:, 1])
        )
        row["score"] = float(roc_auc_score(y[test], pred[:, 1]))
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
