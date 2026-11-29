"""Evaluate a benchmark-local robust spread primitive with a fixed CPU budget."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import KernelContext, Primitive, register_primitive


def iqr(
    group: np.ndarray,
    values: np.ndarray | None,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate both linearly interpolated quartiles from one sorting pass."""
    assert values is not None
    count = np.bincount(group, minlength=n)
    present = count > 0
    lengths = count[present]
    start = np.cumsum(lengths) - lengths
    sorted_values = values[np.lexsort((values, group))]

    def quartile(q: float) -> np.ndarray:
        pos = q * (lengths - 1)
        low = pos.astype(np.intp)
        lower = sorted_values[start + low]
        upper = sorted_values[start + np.ceil(pos).astype(np.intp)]
        return np.asarray(lower + (upper - lower) * (pos - low))

    out = np.full(n, np.nan)
    out[present] = quartile(0.75) - quartile(0.25)
    return out, ~present


def synthetic(case: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the latent target and the uncontaminated events paired."""
    rng = np.random.default_rng(seed)
    n, size = 3000, 24
    log_scale = rng.normal(size=n)
    y = log_scale + rng.normal(scale=0.15, size=n)
    owner = np.repeat(np.arange(n), size)
    values = np.exp(log_scale[owner]) * rng.normal(size=len(owner))
    mask = rng.random(len(owner)) < 0.10
    if case == "contaminated":
        values[mask] = 30 * rng.normal(size=mask.sum())
    train, _ = train_test_split(np.arange(n), test_size=0.25, random_state=601)
    pop = pd.DataFrame({"id": np.arange(n), "y": y, "block": seed, "train": False})
    pop.loc[train, "train"] = True
    return pop, pd.DataFrame({"owner": owner, "value": values})


def model_for(
    pop: pd.DataFrame, events: pd.DataFrame, primitives: list[str]
) -> RelationalFeaturizer:
    """Build the same ownership relation for all experimental variants."""
    timed = "cutoff" in pop
    db = Database(
        {"samples": pop[["id"]], "events": events.rename_axis("event").reset_index()},
        primary_keys={"samples": "id", "events": "event"},
        relationships=[("events.owner", "samples.id")],
        time_columns={"events": "time"} if timed else {},
    )
    return RelationalFeaturizer(
        db,
        entity="samples",
        key="id",
        time="cutoff" if timed else None,
        primitives=primitives,
        conditional=False,
    )


def audit() -> None:
    """Compare every result against NumPy, including invisible and foreign rows."""
    cutoff = pd.Timestamp("2020-01-09")
    pop = pd.DataFrame({"id": [0, 1, 2, 3], "cutoff": cutoff})
    events = pd.DataFrame(
        {
            "owner": [0, 0, 0, 0, 1, 1, 2, 0, 0],
            "value": [0.0, 2.0, 2.0, 101.0, np.nan, 6.0, np.nan, -999.0, 888.0],
            "time": [cutoff - pd.Timedelta(days=1)] * 7
            + [cutoff, cutoff + pd.Timedelta(days=1)],
        }
    )
    query = pop.iloc[[0, 1, 0, 2, 3]]
    model = model_for(pop, events, ["iqr"]).fit(pop.iloc[:1])
    assert list(model.get_feature_names_out()) == ["iqr(events.value)"]
    actual = model.transform(query)[:, 0]
    expected = np.diff(np.percentile([0, 2, 2, 101], [25, 75]))[0]
    np.testing.assert_array_equal(actual, [expected, 0.0, expected, np.nan, np.nan])
    visible = events[events.time < cutoff].copy()
    np.testing.assert_array_equal(
        model_for(pop, visible, ["iqr"]).fit_transform(query)[:, 0], actual
    )
    visible.loc[visible.owner == 0, "value"] = 7.0
    altered = model_for(pop, visible, ["iqr"]).fit_transform(query)[:, 0]
    np.testing.assert_array_equal(altered, [0.0, 0.0, 0.0, np.nan, np.nan])


def main() -> None:
    """Run exactly one workload or verify the feature oracle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=["har", "power", "contaminated", "clean", "audit"]
    )
    parser.add_argument("variant", choices=["base", "iqr", "reference"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    register_primitive(
        Primitive("iqr", frozenset({"numeric"}), "numeric", "missing", False),
        backends={"numpy": iqr},
    )
    if args.case == "audit":
        audit()
        return
    if args.case in {"clean", "contaminated"}:
        pop, events = synthetic(args.case, args.seed)
    else:
        pop = pd.read_parquet(args.cache / f"{args.case}-pop.parquet")
        events = (
            None
            if args.variant == "reference"
            else pd.read_parquet(args.cache / f"{args.case}-events.parquet")
        )
    split = pop.train.to_numpy()
    train, test = np.flatnonzero(split), np.flatnonzero(~split)
    y = pop.y.to_numpy()
    result: dict[str, Any] = {
        "case": args.case,
        "variant": args.variant,
        "seed": args.seed,
        "repeat": args.repeat,
        "n_train": len(train),
        "n_test": len(test),
        "train_digest": digest(train),
        "test_digest": digest(test),
        "target_digest": digest(y),
    }
    classification = args.case == "har"

    def score(target: np.ndarray, values: np.ndarray) -> float:
        return float(
            f1_score(
                target, values, average="macro", labels=np.arange(1, 7), zero_division=0
            )
            if classification
            else root_mean_squared_error(target, values)
        )

    if args.variant == "reference" and args.case == "power":
        prediction = measure(result, "predict", lambda: pop.reference.to_numpy()[test])
    else:
        learner = (LGBMClassifier if classification else LGBMRegressor)(
            n_estimators=100,
            random_state=0,
            n_jobs=1,
            verbosity=-1,
        )
        if args.variant == "reference":
            published = np.load(args.cache / "har-reference.npy")
            matrix = measure(result, "features", lambda: pd.DataFrame(published[train]))

            def test_matrix() -> pd.DataFrame:
                return pd.DataFrame(published[test])
        else:
            assert events is not None
            X = pop[[c for c in ("id", "cutoff") if c in pop]]
            names = ["count", "mean", "std", "median", "min", "max"]
            if args.variant == "iqr":
                names.append("iqr")
            model = model_for(pop, events, names)
            matrix = measure(
                result,
                "features",
                lambda: pd.DataFrame(model.fit_transform(X.iloc[train])),
            )

            def test_matrix() -> pd.DataFrame:
                return pd.DataFrame(model.transform(X.iloc[test]))

        result["n_features"] = matrix.shape[1]
        measure(result, "learner", lambda: learner.fit(matrix, y[train]))
        prediction = measure(
            result, "predict", lambda: np.asarray(learner.predict(test_matrix()))
        )
    assert np.isfinite(prediction).all()
    result["score"] = score(y[test], prediction)
    result["metric"] = "macro_f1" if classification else "rmse"
    result["prediction_digest"] = digest(prediction)
    groups = pop.block.to_numpy()[test]
    result["block_scores"] = {
        str(g): score(y[test][groups == g], prediction[groups == g])
        for g in np.unique(groups)
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
