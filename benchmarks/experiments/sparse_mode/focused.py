"""Measure a high-cardinality mode-only catalog through the public featurizer."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Emit one timing, RSS and held-out prediction observation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["uniform", "skew"])
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, fanout, width = 8_192, 64, 4_096
    owner = np.repeat(np.arange(n), fanout)
    events = pd.DataFrame({"id": np.arange(len(owner)), "owner": owner})
    levels = np.arange(width).astype(str)
    preferred = rng.integers(width, size=n)
    for index in range(3):
        codes = (
            rng.integers(width, size=len(owner))
            if args.case == "uniform"
            else np.minimum(rng.zipf(1.5, size=len(owner)) - 1, width - 1)
        )
        # A repeated category supplies a film- or user-like preference signal.
        selected = rng.random(len(owner)) < 0.12
        codes[selected] = preferred[owner[selected]]
        events[f"kind{index}"] = pd.Categorical.from_codes(codes, levels)
    y = (preferred % 5 == 0) ^ (rng.random(n) < 0.06)
    X = pd.DataFrame({"id": np.arange(n)})
    db = Database(
        {"owners": X, "events": events},
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
    )
    train, test = train_test_split(
        np.arange(n), test_size=0.25, random_state=601, stratify=y
    )
    model = RelationalFeaturizer(
        db, entity="owners", key="id", primitives=["mode"], conditional=False
    )
    result: dict[str, Any] = {
        "case": args.case,
        "seed": args.seed,
        "train_digest": digest(train),
        "test_digest": digest(test),
        "n_train": len(train),
        "n_test": len(test),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    }
    matrix = measure(result, "features", lambda: model.fit_transform(X.iloc[train]))
    frame = pd.DataFrame(matrix)
    learner = LGBMClassifier(n_estimators=100, n_jobs=1, random_state=0, verbosity=-1)
    cats = np.flatnonzero(model.categorical_features_).tolist()
    measure(
        result,
        "learner",
        lambda: learner.fit(frame, y[train], categorical_feature=cats),
    )
    prediction = measure(
        result,
        "predict",
        lambda: np.asarray(
            learner.predict_proba(pd.DataFrame(model.transform(X.iloc[test])))
        )[:, 1],
    )
    result.update(
        score=float(average_precision_score(y[test], prediction)),
        metric="average_precision",
        train_features_digest=digest(matrix),
        prediction_digest=digest(prediction),
        n_features=matrix.shape[1],
        positive_fraction=float(y[test].mean()),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
