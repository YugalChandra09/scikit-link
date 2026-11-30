"""Time repeated public temporal predictions on two schemas on one CPU."""

import argparse
import gc
import json
import pickle
import subprocess
import time
import weakref
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    root_mean_squared_error,
)

import sklink
from benchmarks._harness import RunConfig, make_splits, splits_digest  # noqa: PLC2701
from benchmarks.datasets import LoadOptions, get_task
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.datasets import make_relational_regression
from sklink.engine import clear_cache
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)


def workload(
    case: str, index: int, cache: Path
) -> tuple[Any, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return a temporal forest, its population and the fixed row indices."""
    params: dict[str, Any] = dict(
        n_estimators=16, max_depth=4, max_conditions=0, n_jobs=1, random_state=19
    )
    if case == "synthetic":
        db, frame, labels = make_relational_regression(
            1800,
            with_time=True,
            signal="mixed",
            n_child_rows=(0, 12),
            missing_rate=0.05,
            random_state=78400 + index,
            output="pandas",
        )
        model = RelationalRandomForestRegressor(
            db, entity="customers", key=0, time=1, max_relationship_depth=2, **params
        )
        assert frame.iloc[:, 0].is_unique
        return model, frame, labels, np.arange(1400), np.arange(1400, 1800)
    spec = get_task("pkdd99", "loan_default")
    data = spec.load(LoadOptions(cache))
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
    reference = next(r for r in published["results"] if r["method"] == "sklink_forest")
    assert splits_digest(splits, data.y) == reference["params"]["splits_digest"]
    split = splits[index]
    assert not np.intersect1d(
        data.X.iloc[split.fit][data.key], data.X.iloc[split.test][data.key]
    ).size
    assert "loan" not in data.tables
    assert "status" not in data.X
    classifier = RelationalRandomForestClassifier(
        data.get_database(), entity=data.entity, key=data.key, time=data.time, **params
    )
    return classifier, data.X, data.y, split.fit, split.test


def time_batch(
    predict: Callable[[pd.DataFrame], np.ndarray],
    query: pd.DataFrame,
    expected: np.ndarray,
    phase: dict[str, Any],
    process: psutil.Process,
) -> None:
    """Record individual calls and compare live RSS at fixed checkpoints."""
    durations = []
    for i in range(60):
        start = time.perf_counter_ns()
        result = predict(query)
        durations.append((time.perf_counter_ns() - start) / 1e6)
        if i in (9, 59):
            np.testing.assert_array_equal(result, expected)
            phase[f"rss_{i + 1}_mib"] = process.memory_info().rss / 2**20
    phase["latency_ms"] = float(np.median(durations))
    phase["p90_ms"] = float(np.percentile(durations, 90))


def main() -> None:
    """Record latency, memory, released frame references and parity controls."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("synthetic", "pkdd"))
    p.add_argument("index", type=int, choices=(1, 2))
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    model, X, y, train, test = workload(args.case, args.index, args.cache)
    row: dict[str, Any] = dict(
        case=args.case,
        index=args.index,
        train_digest=digest(train),
        test_digest=digest(test),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    process = psutil.Process()
    with sklink.config_context(tree_kernels="numba"):
        measure(row, "fit", lambda: model.fit(X.iloc[train], y[train]))
        predict = model.predict if args.case == "synthetic" else model.predict_proba
        target = X.iloc[test]
        expected = predict(target)
        row["prediction_digest"] = digest(expected)
        row["leaves_digest"] = digest(model.apply(target))
        row["model_bytes"] = len(pickle.dumps(sklink.detach(model)))
        if args.case == "synthetic":
            row["rmse"] = root_mean_squared_error(y[test], expected)
        else:
            row["auc"] = roc_auc_score(y[test], expected[:, 1])
            row["ap"] = average_precision_score(y[test], expected[:, 1])
        for size in (len(target), 1):
            for limit in (sklink.get_config()["cache_bytes"], 0):
                clear_cache()
                query = target.iloc[:size].copy()
                ref = weakref.ref(query)
                phase: dict[str, Any] = dict(size=size, cache_bytes=limit)
                with sklink.config_context(cache_bytes=limit):
                    for _ in range(2):
                        np.testing.assert_array_equal(predict(query), expected[:size])

                    measure(
                        phase,
                        "predict",
                        partial(
                            time_batch, predict, query, expected[:size], phase, process
                        ),
                    )
                    del query
                    gc.collect()
                    assert ref() is None
                    phase["post_rss_mib"] = process.memory_info().rss / 2**20
                row.setdefault("conditions", []).append(phase)
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
