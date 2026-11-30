"""Measure the public categorical entropy feature and an untuned learner."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import sklink
from benchmarks.experiments.aggregation.movielens import STEP, population, read_ratings
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context, rebind
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Hold out full entities or future ratings before fitting."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("dense", "sparse", "small", "movie"))
    p.add_argument("block", type=int, choices=(0, 1))
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    row: dict[str, Any] = dict(
        case=args.case,
        block=args.block,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    binary = args.case != "movie"
    times = {}
    if binary:
        n, fanout = (64, 8) if args.case == "small" else (4096, 120)
        width = 4096 if args.case == "sparse" else 12
        rng = np.random.default_rng(73751 + args.block)
        owner = np.repeat(np.arange(n), fanout)
        concentrated = rng.random(n) < 0.5
        labels = rng.integers(width, size=owner.size)
        labels[concentrated[owner] & (rng.random(owner.size) < 0.75)] = 0
        codes = pd.Categorical.from_codes(
            np.where(rng.random(owner.size) < 0.03, -1, labels),
            categories=[str(i) for i in range(width)],
        )
        events = pd.DataFrame(dict(id=np.arange(owner.size), owner=owner, label=codes))
        entities = pd.DataFrame(dict(owner=np.arange(n)))
        y = concentrated ^ (rng.random(n) < 0.08)
        train, test = train_test_split(
            np.arange(n), test_size=0.25, stratify=y, random_state=601
        )
        assert not np.intersect1d(train, test).size
        xtrain, xtest = entities.iloc[train], entities.iloc[test]
        ytrain, ytest = y[train], y[test]
    else:
        ratings = read_ratings(args.archive)
        cutoff = pd.Timestamp(("1998-01-18", "1998-03-29")[args.block])
        old = pd.concat(
            [
                population(ratings, t)
                for t in pd.date_range("1997-10-12", cutoff - STEP, freq="14D")
            ]
        )
        future = population(ratings, cutoff)
        assert old.time.max() < cutoff <= future.time.min()
        assert future.time.max() < cutoff + STEP
        xtrain = old[["film", "cutoff"]].rename(columns={"film": "owner"})
        xtest = future[["film", "cutoff"]].rename(columns={"film": "owner"})
        ytrain, ytest = old.stars, future.stars
        events = pd.DataFrame(
            dict(
                id=np.arange(len(ratings)),
                owner=ratings.film,
                time=ratings.time,
                label=pd.Categorical(ratings.stars.astype(str)),
            )
        )
        entities = pd.DataFrame(dict(owner=np.sort(ratings.film.unique())))
        times = {"events": "time"}
        historical = ratings[ratings.time < cutoff].groupby("film").stars.mean()
        row["reference_rmse"] = root_mean_squared_error(
            ytest, future.film.map(historical)
        )
    db = Database(
        {"owners": entities, "events": events},
        primary_keys={"owners": "owner", "events": "id"},
        relationships=[("events.owner", "owners.owner")],
        time_columns=times,
    )
    model = RelationalFeaturizer(
        db,
        entity="owners",
        key="owner",
        time=None if binary else "cutoff",
        primitives=["entropy"],
        include=["entropy(events.label)"],
        conditional=False,
    )
    row.update(
        n_train=len(xtrain),
        n_test=len(xtest),
        train_digest=digest(pd.util.hash_pandas_object(xtrain).to_numpy()),
        test_digest=digest(pd.util.hash_pandas_object(xtest).to_numpy()),
    )
    learner = (LGBMClassifier if binary else LGBMRegressor)(
        n_estimators=64, n_jobs=1, verbosity=-1, random_state=19
    )
    with config_context(cache_bytes=0):
        measure(row, "fit", lambda: model.fit(xtrain))
        features = measure(row, "transform", lambda: model.transform(xtrain))
        assert features.shape == (len(xtrain), 1)
        measure(row, "learner", lambda: learner.fit(pd.DataFrame(features), ytrain))

        def predict() -> tuple[np.ndarray, np.ndarray]:
            test_features = model.transform(xtest)
            frame = pd.DataFrame(test_features)
            pred = (
                np.asarray(learner.predict_proba(frame))[:, 1]
                if binary
                else np.asarray(learner.predict(frame))
            )
            return test_features, pred

        test_features, pred = measure(row, "predict", predict)
        if not binary:
            past = db.with_tables(events=events[events.time < xtest.cutoff.iloc[0]])
            np.testing.assert_array_equal(
                rebind(model, past).transform(xtest), test_features
            )
        np.testing.assert_array_equal(
            model.transform(xtest.iloc[:1]), test_features[:1]
        )
        row.update(
            features_digest=digest(features),
            test_features_digest=digest(test_features),
            missing_digest=digest(np.isnan(test_features)),
            prediction_digest=digest(pred),
            score=float(
                (average_precision_score if binary else root_mean_squared_error)(
                    ytest, pred
                )
            ),
        )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
