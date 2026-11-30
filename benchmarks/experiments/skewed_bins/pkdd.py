"""Measure held-out PKDD99 accounts with a fixed, untuned public forest."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import sklink
from benchmarks._harness import RunConfig, make_splits, splits_digest  # noqa: PLC2701
from benchmarks.datasets import LoadOptions, get_task
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.ensemble import RelationalRandomForestClassifier


def main() -> None:
    """Fit once and measure the two public calls on the official split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("split_index", type=int, choices=(1, 2))
    args = parser.parse_args()
    spec = get_task("pkdd99", "loan_default")
    data = spec.load(LoadOptions(args.cache))
    published = json.loads(
        (
            Path(__file__).resolve().parents[2] / "results/pkdd99__loan_default.json"
        ).read_text()
    )
    protocol = published["protocol"]
    splits = make_splits(
        spec,
        data,
        RunConfig(seeds=protocol["seeds"], n_splits=protocol["n_splits"], n_jobs=1),
    )
    record = next(r for r in published["results"] if r["method"] == "sklink_forest")
    assert splits_digest(splits, data.y) == record["params"]["splits_digest"]
    split = splits[args.split_index]
    train, test = data.X.iloc[split.fit], data.X.iloc[split.test]
    assert not np.intersect1d(train[data.key], test[data.key]).size
    assert "loan" not in data.tables
    assert "status" not in data.X
    model = RelationalRandomForestClassifier(
        data.get_database(),
        entity=data.entity,
        key=data.key,
        time=data.time,
        n_estimators=16,
        max_depth=4,
        random_state=19,
        max_conditions=0,
        n_jobs=1,
    )
    row: dict[str, Any] = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
        "seed": split.seed,
        "fold": split.fold,
        "n_train": len(train),
        "n_test": len(test),
        "n_positive": int(data.y[split.test].sum()),
        "train_digest": digest(split.fit),
        "test_digest": digest(split.test),
    }
    with sklink.config_context(tree_kernels="numpy"):
        measure(row, "fit", lambda: model.fit(train, data.y[split.fit]))
        pred = measure(row, "predict", lambda: model.predict_proba(test))[:, 1]
        np.testing.assert_array_equal(
            pred[:1], model.predict_proba(test.iloc[:1])[:, 1]
        )
    row.update(
        average_precision=average_precision_score(data.y[split.test], pred),
        roc_auc=roc_auc_score(data.y[split.test], pred),
        prediction_digest=digest(pred),
    )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
