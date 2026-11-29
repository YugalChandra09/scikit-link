"""Measure forest prediction and quality on an entity-disjoint public holdout."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import average_precision_score, f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.datasets import make_relational_classification, make_relational_regression
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)


def main() -> None:
    """Fit on unique training entities, predict the held-out batch and score once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["digits", "static", "temporal"])
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--trees", type=int, help="Override tree count for the ablation."
    )
    args = parser.parse_args()
    case, seed = args.case, args.seed
    model: Any
    if case == "digits":
        X, y = load_digits(return_X_y=True)
        model = RelationalRandomForestClassifier(
            n_estimators=64 if args.trees is None else args.trees,
            random_state=19,
            max_depth=4,
            n_jobs=1,
        )
        batch_size = 32768
    else:
        temporal = case == "temporal"
        generate = (
            make_relational_regression if temporal else make_relational_classification
        )
        db, frame, y = generate(
            1200,
            with_time=temporal,
            signal="mixed" if temporal else "multihop",
            n_child_rows=(0, 12),
            missing_rate=0.05,
            random_state=seed,
            output="pandas",
        )
        X = frame.to_numpy()
        assert len(np.unique(X[:, 0])) == len(y)
        forest = (
            RelationalRandomForestRegressor
            if temporal
            else RelationalRandomForestClassifier
        )
        model = forest(
            db,
            entity="customers",
            key=0,
            time=1 if temporal else None,
            n_estimators=16 if args.trees is None else args.trees,
            max_conditions=0,
            max_relationship_depth=2,
            random_state=19,
            max_depth=4,
            n_jobs=1,
        )
        batch_size = 4096
    train, test = train_test_split(
        np.arange(len(y)),
        test_size=0.25,
        random_state=seed,
        stratify=None if case == "temporal" else y,
    )
    assert not np.intersect1d(train, test).size
    indices = np.resize(test, batch_size)
    batch = X[indices]
    row: dict[str, Any] = {
        "case": case,
        "seed": seed,
        "n_query": batch_size,
        "n_test": len(test),
        "train_digest": digest(train),
        "test_digest": digest(test),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    }
    if args.trees is not None:
        row["trees"] = args.trees
    with sklink.config_context(tree_kernels="numpy"):
        measure(row, "fit", lambda: model.fit(X[train], y[train]))
        predict = model.predict if case == "temporal" else model.predict_proba
        outputs = measure(row, "predict", lambda: predict(batch))
        unique = outputs[: len(test)]
        np.testing.assert_array_equal(
            outputs, unique[np.arange(batch_size) % len(test)]
        )
        np.testing.assert_array_equal(predict(X[test[:1]]), unique[:1])
    row["prediction_digest"] = digest(outputs)
    if case == "temporal":
        score = root_mean_squared_error(y[test], unique)
    else:
        row["classes"] = model.classes_.tolist()
        if case == "digits":
            score = f1_score(
                y[test], model.classes_[unique.argmax(axis=1)], average="macro"
            )
        else:
            row["prevalence"] = float(np.mean(y[test]))
            score = average_precision_score(y[test], unique[:, 1])
    row["score"] = float(score)
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
