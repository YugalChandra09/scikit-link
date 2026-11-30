"""Evaluate one fixed event-summary or raw-trace classifier on a published split."""

import argparse
import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from statistics import mean
from typing import Any
from zipfile import ZipFile

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import KernelContext, Primitive, register_primitive

HASHES = {
    "FordA": "4d78a72e5165e8da40c51115a8219c9d01978aafac6334ed8dfabd29da359ffb",
    "ECG5000": "41f6de20ac895e9ce31753860995518951f1ed42a405d0e51c909d27e3b3c5a4",
}
METHODS = (
    "base",
    "successive_change",
    "absolute_deviation",
    "raw_trees",
    "raw_neighbor",
)


def successive_change(
    group: np.ndarray,
    values: np.ndarray | None,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean step magnitude after merging simultaneous observations."""
    assert values is not None
    times = ctx.row_time_ns
    assert times is not None
    out = np.full(n, np.nan)
    if len(group) < 2:
        return out, np.isnan(out)
    same = group[1:] == group[:-1]
    if np.any(same & (times[1:] <= times[:-1])):
        order = np.lexsort((times, group))
        group, times, values = group[order], times[order], values[order]
        distinct = np.r_[True, (group[1:] != group[:-1]) | (times[1:] != times[:-1])]
        if not distinct.all():
            starts = np.flatnonzero(distinct)
            lengths = np.diff(np.r_[starts, len(group)])
            collapsed = values[starts]
            for i in np.flatnonzero(lengths > 1):
                collapsed[i] = mean(
                    map(float, values[starts[i] : starts[i] + lengths[i]])
                )
            group, values = group[starts], collapsed
        same = group[1:] == group[:-1]
    owners = group[1:][same]
    counts = np.bincount(owners, minlength=n)
    totals = np.bincount(
        owners, weights=np.abs(values[1:] - values[:-1])[same], minlength=n
    )
    np.divide(totals, counts, out=out, where=counts > 0)
    return out, counts == 0


def absolute_deviation(
    group: np.ndarray,
    values: np.ndarray | None,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean absolute deviation about the group mean, ignoring event order."""
    assert values is not None
    count = np.bincount(group, minlength=n)
    center = np.zeros(n)
    np.divide(
        np.bincount(group, weights=values, minlength=n),
        count,
        out=center,
        where=count > 0,
    )
    total = np.bincount(group, weights=np.abs(values - center[group]), minlength=n)
    out = np.full(n, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    return out, count == 0


def register() -> None:
    """Register only benchmark-local primitives."""
    for name, kernel in (
        ("successive_change", successive_change),
        ("absolute_deviation", absolute_deviation),
    ):
        register_primitive(
            Primitive(
                name,
                frozenset({"numeric"}),
                "numeric",
                "missing",
                False,
                requires_time=name == "successive_change",
            ),
            backends={"numpy": kernel},
        )


def main() -> None:
    """Fit on the publisher's training rows and score the complete test split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=HASHES)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    register()
    archive = args.cache / (args.dataset + ".zip")
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == HASHES[args.dataset]
    with ZipFile(archive) as source:
        data = []
        for split in ("TRAIN", "TEST"):
            with source.open(f"{args.dataset}_{split}.txt") as f:
                data.append(np.loadtxt(f))
    training, testing = data
    y = training[:, 0].astype(np.int64)
    target = testing[:, 0].astype(np.int64)
    train, test = training[:, 1:], testing[:, 1:]
    assert train.shape[1] == test.shape[1]
    labels = np.unique(y)
    assert np.isin(target, labels).all()
    row: dict[str, Any] = dict(
        dataset=args.dataset,
        method=args.method,
        n_train=len(y),
        n_test=len(target),
        length=train.shape[1],
        train_digest=digest(training),
        test_digest=digest(testing),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    model: Any = (
        KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
        if args.method == "raw_neighbor"
        else LGBMClassifier(n_estimators=100, random_state=19, n_jobs=1, verbosity=-1)
    )
    if args.method.startswith("raw_"):
        matrix = measure(row, "features", lambda: np.ascontiguousarray(train))

        def held_out() -> np.ndarray:
            return np.ascontiguousarray(test)
    else:

        def build() -> tuple[RelationalFeaturizer, np.ndarray, np.ndarray]:
            length = train.shape[1]
            n = len(training) + len(testing)
            owners = np.arange(n)
            clock = np.datetime64("2000-01-01", "ns") + np.arange(
                length + 1
            ) * np.timedelta64(1, "s")
            db = Database(
                {
                    "series": {"id": owners},
                    "events": {
                        "id": np.arange(n * length),
                        "owner": np.repeat(owners, length),
                        "value": np.concatenate([train, test]).ravel(),
                        "time": np.tile(clock[:-1], n),
                    },
                },
                primary_keys={"series": "id", "events": "id"},
                relationships=[("events.owner", "series.id")],
                time_columns={"events": "time"},
            )
            names = [
                "count",
                "mean",
                "std",
                "median",
                "min",
                "max",
                "first",
                "last",
                "trend",
            ]
            if args.method != "base":
                names.append(args.method)
            feature = RelationalFeaturizer(
                db, entity="series", key=0, time=1, primitives=names, conditional=False
            )
            query = np.empty((n, 2), dtype=object)
            query[:, 0] = owners
            query[:, 1] = [clock[-1]] * n
            matrix = feature.fit_transform(query[: len(train)])
            return feature, matrix, query[len(train) :]

        feature, matrix, query = measure(row, "features", build)

        def held_out() -> np.ndarray:
            return np.asarray(feature.transform(query))

    row["n_features"] = matrix.shape[1]
    measure(row, "learner", lambda: model.fit(matrix, y))
    pred = measure(row, "predict", lambda: np.asarray(model.predict(held_out())))
    row.update(
        balanced_accuracy=float(balanced_accuracy_score(target, pred)),
        macro_f1=float(f1_score(target, pred, average="macro")),
        recall=recall_score(
            target, pred, labels=labels, average=None, zero_division=0
        ).tolist(),
        classes=labels.tolist(),
        support=[int((target == v).sum()) for v in labels],
        prediction_digest=digest(pred),
    )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
