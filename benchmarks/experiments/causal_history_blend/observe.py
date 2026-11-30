"""Evaluate one frozen weekly forecast from hourly observations in a fresh process."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import root_mean_squared_error

from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context, rebind
from sklink.ensemble import RelationalGradientBoostingRegressor
from sklink.feature_extraction import RelationalFeaturizer

WEEK = pd.Timedelta(weeks=1)
HOUR = pd.Timedelta(hours=1)
STAGES = (8, 16, 32)
FILES = {
    "ett": (
        "etth1-audit.csv",
        "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    ),
    "metro": (
        "metro-audit.zip",
        "b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768",
    ),
}


def source(case: str, cache: Path) -> pd.DataFrame:
    """Load the pinned archive and collapse duplicate timestamps before splitting."""
    name, expected = FILES[case]
    path = cache / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {name} archive")
    if case == "ett":
        columns = {"date": "start", "OT": "value"}  # codespell:ignore
        df = pd.read_csv(path, usecols=list(columns)).rename(columns=columns)
    else:
        with (
            ZipFile(path) as archive,
            archive.open("Metro_Interstate_Traffic_Volume.csv.gz") as stream,
        ):
            df = pd.read_csv(
                stream, compression="gzip", usecols=["date_time", "traffic_volume"]
            ).rename(columns={"date_time": "start", "traffic_volume": "value"})
    df["start"] = pd.to_datetime(df["start"])
    df = df.groupby("start", as_index=False, sort=True)["value"].mean().dropna()
    return df.assign(
        available=df.start + HOUR, slot=df.start.dt.day_of_week * 24 + df.start.dt.hour
    )


def database(events: pd.DataFrame) -> Database:
    """Expose only a reading, its slot and availability time."""
    return Database(
        {
            "slots": {"slot": np.arange(168)},
            "readings": events[["slot", "value", "available"]].assign(id=events.index),
        },
        primary_keys={"slots": "slot", "readings": "id"},
        relationships=[("readings.slot", "slots.slot")],
        time_columns={"readings": "available"},
    )


def query(events: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """Predict every calendar hour independently of which future labels exist."""
    prior = events[events.available < at]
    sums = prior.groupby("slot").value.agg(["sum", "count", "last"]).reindex(range(168))
    pooled = prior.value.mean()
    return pd.DataFrame(
        {
            "slot": np.arange(168),
            "cutoff": at,
            "hour": np.arange(168) % 24,
            "weekday": np.arange(168) // 24,
            "history": (sums["sum"].fillna(0) + 10 * pooled)
            / (sums["count"].fillna(0) + 10),
            "seasonal": sums["last"].fillna(pooled),
            "persist": prior.value.iloc[-1],
        }
    )


def labels(records: pd.DataFrame, at: pd.Timestamp) -> np.ndarray:
    """Align observed labels to all 168 forecasts, preserving gaps as missing."""
    target: np.ndarray = (
        records.set_index("start")
        .value.reindex(pd.date_range(at, periods=168, freq="h"))
        .to_numpy()
    )
    return target


def training(
    events: pd.DataFrame, records: pd.DataFrame, at: pd.Timestamp
) -> tuple[pd.DataFrame, np.ndarray]:
    """Use one forecast per historical origin and labels strictly available at fit."""
    x, y = [], []
    for back in range(8, 0, -1):
        origin = at - back * WEEK
        target = labels(records, origin)
        usable = np.isfinite(target) & (
            pd.date_range(origin + HOUR, periods=168, freq="h") < at
        )
        x.append(query(events, origin).loc[usable])
        y.append(target[usable])
    return pd.concat(x, ignore_index=True), np.concatenate(y)


@dataclass
class Fitted:
    """A public native learner or the same relational primitives passed to LightGBM."""

    model: Any
    feature: RelationalFeaturizer | None

    def predictions(
        self, x: pd.DataFrame, stages: tuple[int, ...], snapshot: Database | None = None
    ) -> np.ndarray:
        """Predict the selected stages, optionally on a physical snapshot."""
        if self.feature is not None:
            feature = (
                self.feature if snapshot is None else rebind(self.feature, snapshot)
            )
            matrix = feature.transform(x)
            return np.column_stack(
                [
                    self.model.booster_.predict(matrix, num_iteration=n, num_threads=1)
                    for n in stages
                ]
            )
        model = self.model if snapshot is None else rebind(self.model, snapshot)
        if len(stages) == 1:
            prediction: np.ndarray = model.predict(x)
            return prediction[:, None]
        return np.column_stack(
            [pred for n, pred in enumerate(model.staged_predict(x), 1) if n in stages]
        )


def fit(
    db: Database, x: pd.DataFrame, y: np.ndarray, method: str, stages: int
) -> Fitted:
    """Fit either direct learner under the prespecified single-thread budget."""
    common: dict[str, Any] = dict(
        database=db,
        entity="slots",
        key="slot",
        time="cutoff",
        primitives=("count", "mean", "min", "max", "last"),
        max_relationship_depth=1,
    )
    if method == "lgbm":
        feature = RelationalFeaturizer(**common)
        model = LGBMRegressor(
            n_estimators=stages,
            max_depth=2,
            num_leaves=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=17,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(feature.fit_transform(x, y), y)
        return Fitted(model, feature)
    native = RelationalGradientBoostingRegressor(
        **common,
        n_estimators=stages,
        max_depth=2,
        learning_rate=0.1,
        max_conditions=0,
        random_state=17,
    ).fit(x, y)
    return Fitted(native, None)


@dataclass
class Forecast:
    """Calibrated stage count and one optional scalar combination weight."""

    fitted: Fitted
    stages: int
    alpha: float
    raw_alpha: float


def calibrate(
    events: pd.DataFrame, records: pd.DataFrame, at: pd.Timestamp, method: str
) -> Forecast:
    """Calibrate the stages and optional shrinkage on historical forecasts."""
    db = database(events)
    preds, ys, hs = [], [], []
    for back in (3, 2, 1):
        origin = at - back * WEEK
        x, y = training(events, records, origin)
        fitted = fit(db, x, y, method, max(STAGES))
        valid = query(events, origin)
        target = labels(records, origin)
        keep = np.isfinite(target) & (
            pd.date_range(origin + HOUR, periods=168, freq="h") < at
        )
        if keep.sum() < 84:
            raise ValueError(f"Insufficient observations at {origin}")
        preds.append(fitted.predictions(valid, STAGES)[keep])
        ys.append(target[keep])
        hs.append(valid.history.to_numpy()[keep])
    pred, target, h = np.concatenate(preds), np.concatenate(ys), np.concatenate(hs)
    stage_idx = int(np.argmin(np.mean((pred - target[:, None]) ** 2, axis=0)))
    stages = STAGES[stage_idx]
    raw = alpha = 1.0
    if method == "blend":
        z = pred[:, stage_idx] - h
        denom = z @ z
        coeff = (z @ (target - h)) / denom if denom else 0.0
        raw = float(np.clip(coeff, 0, 1))
        alpha = float(np.clip(coeff / (1 + 168 / len(z)), 0, 1))
    x, y = training(events, records, at)
    return Forecast(fit(db, x, y, method, stages), stages, alpha, raw)


def predict(
    events: pd.DataFrame,
    at: pd.Timestamp,
    forecast: Forecast | None,
    method: str,
    snapshot: Database | None = None,
) -> dict[str, np.ndarray]:
    """Compute forecasts from the history available at the given cutoff."""
    x = query(events, at)
    h = x.history.to_numpy()
    if forecast is None:
        return {
            "history": h,
            "seasonal": x.seasonal.to_numpy(),
            "persistence": x.persist.to_numpy(),
        }
    direct = forecast.fitted.predictions(x, (forecast.stages,), snapshot)[:, 0]
    if method == "blend":
        return {
            "blend": h + forecast.alpha * (direct - h),
            "unregularized": h + forecast.raw_alpha * (direct - h),
            "midpoint": (direct + h) / 2,
            "native": direct,
        }
    return {method: direct}


def audit(
    events: pd.DataFrame, records: pd.DataFrame, at: pd.Timestamp
) -> dict[str, Any]:
    """Check each input cutoff and refit on the truncated outer history."""
    db = database(events)
    x, y = training(events, records, at)
    feature = RelationalFeaturizer(
        db,
        entity="slots",
        key="slot",
        time="cutoff",
        primitives=("count", "mean", "min", "max", "last"),
    ).fit(x, y)
    checked = 0
    for lag in range(12):
        when = at - lag * WEEK
        prior = events.loc[events.available < when]
        q = query(events, when)
        pd.testing.assert_frame_equal(q, query(prior, when))
        np.testing.assert_array_equal(
            feature.transform(q), rebind(feature, database(prior)).transform(q)
        )
        checked += 1
    prior = events.loc[events.available < at]
    for method in ("blend", "lgbm"):
        model = calibrate(events, records, at, method)
        trimmed = calibrate(prior, records.loc[records.available < at], at, method)
        assert (model.stages, model.alpha) == (trimmed.stages, trimmed.alpha)
        expected = predict(events, at, model, method)
        for actual in (
            predict(prior, at, model, method, database(prior)),
            predict(prior, at, trimmed, method),
        ):
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key])
    return {
        "cutoffs_checked": checked,
        "removed": len(events) - len(prior),
        "at_cutoff": int((events.available == at).sum()),
    }


def main() -> None:
    """Run one method at one outer origin and write a single JSON observation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=FILES)
    p.add_argument("back", type=int, choices=(0, 5))
    p.add_argument("method", choices=("history", "native", "blend", "lgbm", "audit"))
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    records = source(a.case, a.cache)
    end = records.start.max() + HOUR
    monday = end.normalize() - pd.Timedelta(days=end.day_of_week)
    at = monday - (a.back + 1) * WEEK
    events = records[
        (records.start >= at - 28 * WEEK) & (records.start < at + WEEK)
    ].copy()
    targets = labels(records, at)
    keep = np.isfinite(targets)
    if keep.sum() < 84:
        raise ValueError(f"Insufficient observations at {at}")
    row: dict[str, Any] = dict(
        case=a.case,
        origin=str(at.date()),
        method=a.method,
        n=int(keep.sum()),
        test_digest=digest(np.flatnonzero(keep)),
        target_digest=digest(targets[keep]),
    )
    with config_context(tree_kernels="numpy"):
        if a.method == "audit":
            row.update(audit(events, records, at))
        else:
            model = (
                measure(row, "fit", lambda: calibrate(events, records, at, a.method))
                if a.method != "history"
                else None
            )
            outputs = measure(
                row, "predict", lambda: predict(events, at, model, a.method)
            )
            if model:
                row.update(
                    stages=model.stages, alpha=model.alpha, raw_alpha=model.raw_alpha
                )
            row["rmse"] = {
                k: float(root_mean_squared_error(targets[keep], v[keep]))
                for k, v in outputs.items()
            }
            row["digest"] = {k: digest(v) for k, v in outputs.items()}
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
