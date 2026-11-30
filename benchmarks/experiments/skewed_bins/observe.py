"""Measure one public tree on a reserved split and check query independence."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_digits
from sklearn.metrics import average_precision_score, f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

CASES = (
    "rare",
    "permuted",
    "temporal",
    "digits255",
    "digits4",
    "diabetes255",
    "diabetes4",
)


def temporal_data(
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, sklink.Database, sklink.Database]:
    """Every owner has one prior value and a conflicting value exactly at cutoff."""
    n = 3000
    owners = pd.DataFrame({"id": np.arange(n)})
    active = rng.random(n) < 0.12
    reading = np.where(active, rng.uniform(1, 2, n), 0.0)
    cutoff = pd.Timestamp("2025-01-02")
    events = pd.DataFrame(
        {
            "event": np.arange(2 * n),
            "owner": np.tile(owners.id, 2),
            "value": np.r_[reading, 10.0 - reading],
            "time": np.repeat([cutoff - pd.Timedelta(days=1), cutoff], n),
        }
    )

    def database(frame: pd.DataFrame) -> sklink.Database:
        return sklink.Database(
            {"owners": owners, "readings": frame},
            primary_keys={"owners": "id", "readings": "event"},
            relationships=[("readings.owner", "owners.id")],
            time_columns={"readings": "time"},
        )

    return (
        owners.assign(cutoff=cutoff),
        3 * active + rng.normal(0, 0.3, n),
        database(events),
        database(events.iloc[:n]),
    )


def main() -> None:
    """Report effects only on held-out entities; time the relational model alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    case, seed = args.case, args.seed
    rng = np.random.default_rng(seed)
    classifier = case in ("rare", "permuted") or case.startswith("digits")
    params: dict[str, Any] = {"random_state": 19, "max_depth": 4}
    if case == "temporal":
        X, y, full, past = temporal_data(rng)
        params.update(
            database=full,
            entity="owners",
            key="id",
            time="cutoff",
            max_conditions=0,
            primitives=["mean"],
            max_bins=4,
        )
    elif case in ("rare", "permuted"):
        n = 160000
        values = np.zeros(n)
        active = rng.choice(n, size=480, replace=False)
        values[active] = rng.uniform(1, 2, len(active))
        X = pd.DataFrame({"reading": values})
        y = values > 0
        if case == "permuted":
            y = rng.permutation(y)
    else:
        loader = load_digits if classifier else load_diabetes
        features, y = loader(return_X_y=True)
        X = pd.DataFrame(features)
        X.columns = X.columns.astype(str)
        params["max_bins"] = 4 if case.endswith("4") else 255
    train, test = train_test_split(
        np.arange(len(y)),
        test_size=0.25,
        stratify=y if classifier else None,
        random_state=seed,
    )
    assert not np.intersect1d(train, test).size
    model = (
        RelationalDecisionTreeClassifier
        if classifier
        else RelationalDecisionTreeRegressor
    )(**params)

    def predict(estimator: Any, query: pd.DataFrame) -> np.ndarray:
        if case in ("rare", "permuted"):
            return np.asarray(estimator.predict_proba(query))[:, 1]
        return np.asarray(estimator.predict(query))

    def score(prediction: np.ndarray) -> float:
        if case in ("rare", "permuted"):
            return float(average_precision_score(y[test], prediction))
        if classifier:
            return float(f1_score(y[test], prediction, average="macro"))
        return float(root_mean_squared_error(y[test], prediction))

    row: dict[str, Any] = {
        "case": case,
        "seed": seed,
        "train_digest": digest(train),
        "test_digest": digest(test),
        "n_test": len(test),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    }
    train_x, test_x = X.iloc[train], X.iloc[test]
    with sklink.config_context(tree_kernels="numpy"):
        measure(row, "fit", lambda: model.fit(train_x, y[train]))
        prediction = measure(row, "predict", lambda: predict(model, test_x))
        np.testing.assert_array_equal(prediction[:1], predict(model, test_x.iloc[:1]))
        if case == "temporal":
            np.testing.assert_array_equal(
                prediction, predict(sklink.rebind(model, past), test_x)
            )
            # Dropping every cutoff-equal event before fitting must also be equivalent.
            past_model = type(model)(**{**params, "database": past}).fit(
                train_x, y[train]
            )
            np.testing.assert_array_equal(prediction, predict(past_model, test_x))
        else:
            ref = (DecisionTreeClassifier if classifier else DecisionTreeRegressor)(
                max_depth=4, random_state=19
            ).fit(train_x, y[train])
            row["reference"] = score(predict(ref, test_x))
    row.update(score=score(prediction), prediction_digest=digest(prediction))
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
