"""Replay one published relational fold and a matched-budget sklearn reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from benchmarks._harness import (  # noqa: PLC2701
    RunConfig,
    _model_predict,
    _relational_model,
    make_splits,
    score,
    splits_digest,
)
from benchmarks.datasets import LoadOptions, get_task
from benchmarks.experiments.aggregation.phases import digest
from benchmarks.methods import METHODS


def main() -> None:
    """Use fixed parameters and unique holdout rows for both comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pkdd-cache", type=Path)
    args = parser.parse_args()
    if args.pkdd_cache is None:
        X, y = load_digits(return_X_y=True)
        for seed in (61701, 61702, 61703):
            train, test = train_test_split(
                np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y
            )
            model = RandomForestClassifier(
                n_estimators=64, max_depth=4, n_jobs=1, random_state=19
            ).fit(X[train], y[train])
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "test_digest": digest(test),
                        "macro_f1": f1_score(
                            y[test], model.predict(X[test]), average="macro"
                        ),
                    }
                )
            )
        return
    document = json.loads(
        (
            Path(__file__).resolve().parents[2] / "results/pkdd99__loan_default.json"
        ).read_text()
    )
    method = METHODS["sklink_forest"]
    record = next(r for r in document["results"] if r["method"] == method.name)
    spec = get_task("pkdd99", "loan_default")
    data = spec.load(LoadOptions(args.pkdd_cache))
    splits = make_splits(
        spec,
        data,
        RunConfig(
            seeds=document["protocol"]["seeds"],
            n_splits=document["protocol"]["n_splits"],
            n_jobs=1,
        ),
    )
    assert splits_digest(splits, data.y) == record["params"]["splits_digest"]
    split = splits[0]
    estimator = _relational_model(
        method, spec, data, split.seed, 1, record["params"]["tuned"][0]
    )
    estimator.fit(data.X.iloc[split.fit], data.y[split.fit])
    pred = _model_predict(estimator, data.X.iloc[split.test], spec.task_type)
    print(
        json.dumps(
            {
                "seed": split.seed,
                "fold": split.fold,
                "n_test": len(split.test),
                "test_digest": digest(split.test),
                "prediction_digest": digest(pred),
                "roc_auc": score(spec.metric, data.y[split.test], pred),
            }
        )
    )


if __name__ == "__main__":
    main()
