"""Score a fixed return forecast with relational timing features in a fresh process."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from benchmarks.experiments.aggregation.phases import digest, measure
from benchmarks.experiments.event_cadence.representation import columns
from sklink import Database, rebind
from sklink.feature_extraction import RelationalFeaturizer

WEEK = pd.Timedelta(days=7)


def database(events: pd.DataFrame) -> Database:
    """Expose the event clock and an equivalent numeric timestamp for window extrema."""
    seconds = events.time.to_numpy(dtype="datetime64[s]").astype(np.int64)
    table = events.assign(id=events.index, seconds=seconds)
    return Database(
        {"people": {"owner": np.unique(events.owner)}, "events": table},
        primary_keys={"people": "owner", "events": "id"},
        relationships=[("events.owner", "people.owner")],
        time_columns={"events": "time"},
    )


def features(db: Database) -> RelationalFeaturizer:
    """Give each competitor the same twelve relational count and time summaries."""
    return RelationalFeaturizer(
        db,
        entity="people",
        key="owner",
        time="cutoff",
        max_relationship_depth=1,
        primitives=["count", "min", "max"],
        windows=["7D", "28D", "56D"],
    ).set_output(transform="pandas")


def cohort(events: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """Query everyone with a previously observed qualifying event."""
    owners = np.unique(events.loc[events.time < at, "owner"])
    return pd.DataFrame(
        {"owner": owners, "cutoff": at, "origin_seconds": at.value // 10**9}
    )


def target(events: pd.DataFrame, q: pd.DataFrame, at: pd.Timestamp) -> np.ndarray:
    """Mark the observed members active in the half-open seven-day outcome period."""
    active = events.loc[
        (events.time >= at) & (events.time < at + WEEK), "owner"
    ].unique()
    return np.isin(q.owner, active)


def training(events: pd.DataFrame, at: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray]:
    """Use only completed outcome periods for previously known entities."""
    queries, labels = [], []
    for lag in range(8, 0, -1):
        cut = at - lag * WEEK
        q = cohort(events, cut)
        queries.append(q)
        labels.append(target(events, q, cut))
    return pd.concat(queries, ignore_index=True), np.concatenate(labels)


def pipeline(db: Database, learner: str, variant: str) -> Pipeline:
    """Build the cloneable public relational pipeline used by each admission test."""
    model: Any
    if learner == "hist":
        model = HistGradientBoostingClassifier(
            max_iter=64,
            learning_rate=0.1,
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=47,
        )
    else:
        model = LGBMClassifier(
            n_estimators=64,
            learning_rate=0.1,
            max_depth=3,
            num_leaves=8,
            min_child_samples=20,
            random_state=47,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    return Pipeline(
        [
            ("history", features(db)),
            (
                "representation",
                FunctionTransformer(columns, kw_args={"variant": variant}),
            ),
            ("classifier", model),
        ]
    )


def oracle(events: pd.DataFrame, at: pd.Timestamp, owners: np.ndarray) -> np.ndarray:
    """Calculate the independent ratio from ordered inter-arrival intervals."""
    observed = events.loc[(events.time >= at - 8 * WEEK) & (events.time < at)]
    by_owner = {}
    for owner, group in observed.groupby("owner"):
        t = np.sort(group.time.to_numpy(dtype="datetime64[s]").astype(np.int64))
        if len(t) >= 2 and t[-1] > t[0]:
            by_owner[owner] = (at.value / 10**9 - t[-1]) / np.diff(t).mean()
    return np.array([by_owner.get(owner, np.nan) for owner in owners])


def audit(events: pd.DataFrame, at: pd.Timestamp) -> dict[str, int]:
    """Check snapshots, the independent ratio, cloning and serialization."""
    db = database(events)
    x, y = training(events, at)
    feat = features(db).fit(x, y)
    for lag in range(9):
        cut = at - lag * WEEK
        q = cohort(events, cut)
        prior = events.loc[events.time < cut]
        pd.testing.assert_frame_equal(q, cohort(prior, cut))
        full = feat.transform(q)
        pd.testing.assert_frame_equal(full, rebind(feat, database(prior)).transform(q))
        ratio = columns(full, "cadence")[:, -1]
        np.testing.assert_allclose(
            ratio,
            oracle(events, cut, q.owner.to_numpy()),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    q = cohort(events, at)
    prior = events.loc[events.time < at]
    snapshot = database(prior)
    xx, yy = training(prior, at)
    pd.testing.assert_frame_equal(xx, x)
    np.testing.assert_array_equal(yy, y)
    for learner in ("hist", "lgbm"):
        initial = pipeline(db, learner, "cadence")
        model = clone(initial).fit(x, y)
        expected = model.predict_proba(q)
        other = clone(initial).set_params(history__database=snapshot).fit(xx, yy)
        for fitted in (
            rebind(model, snapshot),
            other,
            pickle.loads(pickle.dumps(model)),
        ):
            np.testing.assert_array_equal(expected, fitted.predict_proba(q))
        assert not hasattr(initial.named_steps["classifier"], "classes_")
    return {"checked_cutoffs": 9, "removed": len(events) - len(prior)}


def boundary_check() -> None:
    """Check empty and old histories, window boundaries, ties and future events."""
    at = pd.Timestamp("2020-10-01")
    pairs = [(1, 70), (2, 4), (3, 56), (3, 7), (3, 0), (3, -1), (4, 56), (4, 1), (4, 1)]
    events = (
        pd.DataFrame(
            {
                "owner": [o for o, _ in pairs],
                "time": [at - pd.Timedelta(days=d) for _, d in pairs],
            }
        )
        .drop_duplicates()
        .sort_values("time")
    )
    # A one-minute gap after a long silence exposes cancellation in day units.
    latest = at - pd.Timedelta(minutes=48112)
    close = pd.DataFrame(
        {"owner": [5, 5], "time": [latest - pd.Timedelta(minutes=1), latest]}
    )
    events = pd.concat([events, close], ignore_index=True).sort_values("time")
    q = cohort(events, at)
    raw = features(database(events)).fit_transform(q)
    result = columns(raw, "cadence")
    np.testing.assert_array_equal(result[:, -4], [0, 1, 2, 2, 2])
    np.testing.assert_allclose(
        result[:, -1],
        [np.nan, np.nan, 7 / 49, 1 / 55, 48112.0],
        rtol=1e-12,
        equal_nan=True,
    )


def main() -> None:
    """Run one timing repeat or the physical-deletion and API audit."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("retail", "messages"))
    p.add_argument("back", type=int, choices=(0, 4))
    p.add_argument("method")
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    events = pd.read_parquet(args.cache / f"cadence-{args.case}.parquet").sort_values(
        ["time", "owner"], ignore_index=True
    )
    end = events.time.max()
    at = end.normalize() - pd.Timedelta(days=end.day_of_week) - (args.back + 1) * WEEK
    q = cohort(events, at)
    ytest = target(events, q, at)
    x, y = training(events, at)
    # Include the outcome week in the database to exercise the cutoff filter.
    events = events.loc[events.time < at + WEEK]
    db = database(events)
    row: dict[str, Any] = dict(
        case=args.case,
        origin=str(at.date()),
        method=args.method,
        n=len(q),
        n_train=len(y),
        prevalence=float(np.mean(ytest)),
        train_digest=digest(x[["owner", "origin_seconds"]].to_numpy()),
        train_labels=digest(y),
        test_digest=digest(q.owner.to_numpy()),
        test_labels=digest(ytest),
    )
    if args.method == "audit":
        boundary_check()
        row.update(audit(events, at))
    else:
        if args.method == "rate":
            feat = measure(row, "fit", lambda: features(db).fit(x, y))
            proba = measure(
                row,
                "predict",
                lambda: (
                    1 - np.exp(-feat.transform(q)["count(events|56d)"].to_numpy() / 8)
                ),
            )
        else:
            learner, variant = args.method.split("-")
            model = measure(
                row, "fit", lambda: pipeline(db, learner, variant).fit(x, y)
            )
            proba = measure(row, "predict", lambda: model.predict_proba(q)[:, 1])
        row.update(
            ap=float(average_precision_score(ytest, proba)),
            brier=float(brier_score_loss(ytest, proba)),
            prediction=digest(np.asarray(proba)),
        )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
