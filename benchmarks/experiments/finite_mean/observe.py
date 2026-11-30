"""Measure a mean-only public transform and audit every visible group."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context, rebind
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Include a strictly excluded reading at and after each owner's cutoff."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("ordinary", "mixed", "extreme"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    owners, width, visible = 8192, 12, 10
    values = rng.uniform(-1, 1, (owners, width))
    risky = np.zeros(owners, dtype=bool)
    if args.case != "ordinary":
        risky[:: 64 if args.case == "mixed" else 1] = True
    indices = np.flatnonzero(risky)
    largest = np.finfo(float).max
    for i, owner in enumerate(indices):
        sign = (-1.0) ** i
        values[owner, :visible] = sign * largest
        if i % 3 == 2:
            values[owner, 4:8] = -sign * largest
            values[owner, 8:10] = rng.uniform(-1, 1) * 1e-299
    time = np.datetime64("2020-01-01", "ns") + np.arange(width).astype(
        "timedelta64[ns]"
    )
    events = pd.DataFrame(
        dict(
            id=np.arange(values.size),
            owner=np.repeat(np.arange(owners), width),
            time=np.tile(time, owners),
            value=values.ravel(),
        )
    )
    population = pd.DataFrame(dict(id=np.arange(owners), cutoff=time[visible]))
    database = Database(
        {"owners": population[["id"]], "events": events},
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
        time_columns={"events": "time"},
    )
    model = RelationalFeaturizer(
        database,
        entity="owners",
        key="id",
        time="cutoff",
        primitives=["mean"],
        conditional=False,
    )
    row: dict[str, Any] = dict(
        case=args.case,
        seed=args.seed,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    )
    with config_context(cache_bytes=0):
        measure(row, "fit", lambda: model.fit(population))
        result = measure(row, "transform", lambda: model.transform(population))[:, 0]
        subset = rng.choice(owners, size=40, replace=False)
        subset = np.r_[subset, subset[::-1]]
        np.testing.assert_array_equal(
            model.transform(population.iloc[subset])[:, 0], result[subset]
        )
        pruned = rebind(
            model, database.with_tables(events=events[events.time < time[visible]])
        )
        np.testing.assert_array_equal(pruned.transform(population)[:, 0], result)
    oracle = np.array(
        [
            float(
                sum(map(Fraction.from_float, map(float, group)), Fraction()) / visible
            )
            for group in values[:, :visible]
        ]
    )
    row.update(
        extreme_groups=int(risky.sum()),
        exact_failures=int((result[risky] != oracle[risky]).sum()),
        nonfinite=int((~np.isfinite(result)).sum()),
        ordinary_digest=digest(result[~risky]),
    )
    np.testing.assert_allclose(result[~risky], oracle[~risky], rtol=1e-14, atol=1e-15)
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
