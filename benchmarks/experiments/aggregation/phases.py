"""Run a held-out relational workload in a fresh process and emit one JSON row."""

import argparse
import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks._measure import MemoryMeter  # noqa: PLC2701
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer

# (entities, events per entity, category cardinality, relationship depth, temporal)
CASES = {
    "small": (750, 6, 4, 1, False),
    "wide": (5_000, 24, 1_024, 2, False),
    "history": (10_000, 32, 8, 2, True),
    "nanoseconds": (1_500, 8, 8, 1, True),
}


def population(case: str, seed: int) -> tuple[Database, pd.DataFrame, np.ndarray]:
    """Generate disjoint entities, shared category labels and nested events."""
    n, fanout, cardinality, depth, temporal = CASES[case]
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    owner = np.repeat(np.arange(n), fanout)
    ids = np.arange(len(owner))
    day = rng.integers(0, 365, len(ids))
    amount = latent[owner] + rng.normal(size=len(ids))
    amount[rng.random(len(ids)) < 0.03] = np.nan
    events = pd.DataFrame(
        {
            "id": ids,
            "owner": owner,
            "amount": amount,
            "kind": pd.Categorical(
                rng.integers(cardinality, size=len(ids)).astype(str)
            ),
        }
    )
    X = pd.DataFrame({"id": np.arange(n)})
    tables = {"accounts": X.copy(), "events": events}
    keys = {"accounts": "id", "events": "id"}
    relationships = [("events.owner", "accounts.id")]
    times = {}
    if temporal:
        epoch = np.datetime64("2020-01-01")
        events["time"] = epoch + day.astype("timedelta64[D]")
        X["cutoff"] = epoch + np.timedelta64(270, "D")
        times["events"] = "time"
    if depth == 2:
        detail_owner = np.repeat(ids, 2)
        tables["items"] = pd.DataFrame(
            {
                "id": np.arange(len(detail_owner)),
                "event": detail_owner,
                "amount": latent[owner[detail_owner]]
                + rng.normal(size=len(detail_owner)),
            }
        )
        keys["items"] = "id"
        relationships.append(("items.event", "events.id"))
    y: np.ndarray = latent + rng.normal(0, 0.4, n)
    if case == "nanoseconds":
        # Diagnostic for event ordering: independent measurements in a burst.
        # The value to forecast persists from the final event before cutoff.
        offsets = np.tile(np.arange(fanout), n).astype("timedelta64[ns]")
        epoch_ns = np.datetime64("2024-01-01", "ns")
        events["time"] = epoch_ns + offsets
        X["cutoff"] = epoch_ns + np.timedelta64(fanout, "ns")
        events["amount"] = rng.normal(size=len(ids))
        y = events["amount"].to_numpy()[fanout - 1 :: fanout] + rng.normal(0, 0.1, n)
    if not temporal:
        y = y > 1.25
    database = Database(
        tables, primary_keys=keys, relationships=relationships, time_columns=times
    )
    return database, X, y


def measure[T](result: dict[str, Any], name: str, operation: Callable[[], T]) -> T:
    """Measure wall time inside the RSS sampler so collection is outside the timer."""
    with MemoryMeter() as meter:
        start = time.perf_counter()
        output = operation()
        result[name + "_s"] = time.perf_counter() - start
    result[name + "_rss_mib"] = meter.peak_rss_mb
    result[name + "_increase_mib"] = meter.peak_mb
    return output


def digest(array: np.ndarray) -> str:
    """Fingerprint contiguous bytes, including shape through the run metadata."""
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def main() -> None:
    """Fit the public estimators on train entities and score reserved entities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    db, X, y = population(args.case, args.seed)
    temporal = CASES[args.case][-1]
    train, test = train_test_split(
        np.arange(len(y)),
        test_size=0.25,
        random_state=601,
        stratify=None if temporal else y,
    )
    feature = RelationalFeaturizer(
        db,
        entity="accounts",
        key="id",
        time="cutoff" if temporal else None,
        max_relationship_depth=CASES[args.case][3],
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
    ).strip()
    result: dict[str, Any] = {
        "revision": revision,
        "case": args.case,
        "seed": args.seed,
        "train_digest": digest(train),
        "test_digest": digest(test),
        "n_train": len(train),
        "n_test": len(test),
    }
    features = measure(result, "features", lambda: feature.fit_transform(X.iloc[train]))
    result["n_features"] = features.shape[1]
    learner: Any = (LGBMRegressor if temporal else LGBMClassifier)(
        n_estimators=100, n_jobs=1, random_state=0, verbosity=-1
    )
    categories = np.flatnonzero(feature.categorical_features_).tolist()
    # Preserve the learner's feature names at predict as well as fit.
    frame = pd.DataFrame(features)
    measure(
        result,
        "learner",
        lambda: learner.fit(frame, y[train], categorical_feature=categories),
    )

    def predict() -> np.ndarray:
        frame = pd.DataFrame(feature.transform(X.iloc[test]))
        if temporal:
            return np.asarray(learner.predict(frame))
        return np.asarray(learner.predict_proba(frame))[:, 1]

    prediction = measure(result, "predict", predict)
    result["prediction_digest"] = digest(prediction)
    result["train_features_digest"] = digest(features)
    result["metric"] = "rmse" if temporal else "average_precision"
    result["score"] = float(
        (root_mean_squared_error if temporal else average_precision_score)(
            y[test], prediction
        )
    )
    if not temporal:
        result["positive_fraction"] = float(np.mean(y[test]))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
