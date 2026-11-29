"""Score the same visible within-entity spread at two measurement origins."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import stdev
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Run one generator, task and measurement origin in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["classification", "regression"])
    parser.add_argument("seed", type=int)
    parser.add_argument("origin", choices=["zero", "large"])
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, size = 2048, 32
    scale = rng.integers(1, 5, size=n)
    data = (scale[:, None] * rng.integers(-3, 4, size=(n, size))).astype(float)
    data[rng.random(data.shape) < 0.1] = np.nan
    # Include degenerate and hidden-by-cutoff groups in every generated corpus.
    data[0, :24] = 1.0
    data[1:3, :24] = np.nan
    data[2, 0] = 4.0
    if args.origin == "large":
        data += 2.0**50
    epoch = np.datetime64("2024-01-01")
    days = np.arange(size).astype("timedelta64[D]")
    X = pd.DataFrame({"id": np.arange(n), "cutoff": epoch + days[24]})
    events = pd.DataFrame(
        {
            "id": np.arange(n * size),
            "owner": np.repeat(np.arange(n), size),
            "value": data.ravel(),
            "time": np.tile(epoch + days, n),
        }
    )
    db = Database(
        {"owners": X[["id"]], "events": events},
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
        time_columns={"events": "time"},
    )
    model = RelationalFeaturizer(
        db,
        entity="owners",
        key="id",
        time="cutoff",
        primitives=["std"],
        conditional=False,
    )
    train, test = train_test_split(np.arange(n), test_size=0.25, random_state=601)
    labels = (scale >= 3).astype(int) if args.task == "classification" else scale
    result: dict[str, Any] = {
        "case": args.task,
        "seed": args.seed,
        "origin": args.origin,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
        "train_digest": digest(train),
        "test_digest": digest(test),
    }
    matrix = measure(
        result, "features", lambda: pd.DataFrame(model.fit_transform(X.iloc[train]))
    )
    cls = LGBMClassifier if args.task == "classification" else LGBMRegressor
    learner = cls(n_estimators=100, random_state=0, n_jobs=1, verbosity=-1)
    measure(result, "learner", lambda: learner.fit(matrix, labels[train]))

    def predict() -> tuple[np.ndarray, np.ndarray]:
        query = pd.DataFrame(model.transform(X.iloc[test]))
        pred = (
            np.asarray(learner.predict_proba(query))[:, 1]
            if args.task == "classification"
            else np.asarray(learner.predict(query))
        )
        return pred, query.to_numpy()

    pred, features = measure(result, "predict", predict)
    full = np.empty(n)
    full[train], full[test] = matrix.to_numpy()[:, 0], features[:, 0]
    # Independent exact-ratio arithmetic on binary float inputs.
    expected = []
    for history in data[:, :24]:
        visible = history[np.isfinite(history)]
        expected.append(stdev(map(float, visible)) if len(visible) >= 2 else np.nan)
    errors = np.abs(full - expected)
    assert np.array_equal(np.isnan(full), np.isnan(expected))
    assert np.isnan(full[1:3]).all()
    # Predicting one query alone must give the same features as its batch.
    one = model.transform(X.iloc[[test[0]]])
    np.testing.assert_array_equal(one[0], features[0])
    result.update(
        constant_std=float(full[0]),
        max_abs_error=float(np.nanmax(errors)),
        outside_tolerance=int(
            (~np.isclose(full, expected, rtol=1e-12, atol=1e-12, equal_nan=True)).sum()
        ),
        features_digest=digest(full),
        prediction_digest=digest(pred),
        score=float(
            (
                average_precision_score
                if args.task == "classification"
                else root_mean_squared_error
            )(labels[test], pred)
        ),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
