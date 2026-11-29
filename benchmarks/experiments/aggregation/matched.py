"""Refit the published LightGBM configurations after verifying the split digest."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import sklink
from benchmarks._harness import (  # noqa: PLC2701
    RunConfig,
    _flat,
    make_splits,
    score,
    splits_digest,
)
from benchmarks._measure import MemoryMeter  # noqa: PLC2701
from benchmarks.datasets import LoadOptions, get_task
from benchmarks.methods import METHODS, TabularEncoder
from sklink.engine import clear_cache

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    """Run each fold with its pre-existing validation-selected parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("task")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    spec = get_task(args.dataset, args.task)
    source = REPO / "benchmarks" / "results" / f"{args.dataset}__{args.task}.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    name = "sklink_featurizer_lightgbm"
    original = next(r for r in document["results"] if r["method"] == name)
    data = spec.load(LoadOptions(args.cache))
    protocol = document["protocol"]
    config = RunConfig(seeds=protocol["seeds"], n_splits=protocol["n_splits"], n_jobs=1)
    splits = make_splits(spec, data, config)
    digest = splits_digest(splits, data.y)
    if digest != original["params"]["splits_digest"]:
        raise ValueError(f"{spec.dataset}/{spec.task}: stored split digest differs.")
    method = METHODS[name]
    learner = method.learner
    assert learner is not None
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
    ).strip()
    for split, params in zip(splits, original["params"]["tuned"], strict=True):
        clear_cache()
        with MemoryMeter() as meter:
            start = time.perf_counter()
            feature_params = dict(original["params"]["feature_params"])
            if args.window:
                feature_params["windows"] = ["90d"]
            builder = method.builder(data, feature_params).fit(
                data.X.iloc[split.fit], data.y[split.fit]
            )
            train = _flat(data, builder, split.fit)
            encoder = TabularEncoder().fit(train)
            features = encoder.transform(train)
            ready = time.perf_counter()
            model, _ = learner.fit(
                params,
                task_type=spec.task_type,
                seed=split.seed,
                n_jobs=1,
                categorical=encoder.categorical_,
                X=features,
                y=data.y[split.fit],
            )
            fitted = time.perf_counter()
            pred = learner.predict(
                model,
                encoder.transform(_flat(data, builder, split.test)),
                spec.task_type,
            )
            done = time.perf_counter()
        print(
            json.dumps(
                {
                    "revision": revision,
                    "dataset": spec.dataset,
                    "task": spec.task,
                    "window": args.window,
                    "split_digest": digest,
                    "seed": split.seed,
                    "fold": split.fold,
                    "features_s": ready - start,
                    "learner_s": fitted - ready,
                    "predict_s": done - fitted,
                    "rss_mib": meter.peak_rss_mb,
                    "prediction_digest": hashlib.sha256(
                        np.ascontiguousarray(pred).tobytes()
                    ).hexdigest(),
                    "score": score(spec.metric, data.y[split.test], pred),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
