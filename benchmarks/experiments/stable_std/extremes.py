"""Measure the public std-only transform on ordinary and mixed-scale groups."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from statistics import stdev
from typing import Any

import numpy as np

import sklink
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Test a minority of extreme groups in the same transform as ordinary data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["ordinary", "mixed"])
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, size = 65536, 8
    values = rng.uniform(-1, 1, size=(n, size))
    sample = np.arange(0, n, 16)
    if args.case == "mixed":
        exponents = rng.choice([-1060, -800, -540, 516, 800, 1023], len(sample))
        values[sample] = np.ldexp(values[sample], exponents[:, None])
    query = np.arange(n)[:, None]
    model = RelationalFeaturizer(
        Database(
            {
                "entities": {"id": np.arange(n)},
                "events": {
                    "id": np.arange(values.size),
                    "owner": np.repeat(query[:, 0], size),
                    "value": values.ravel(),
                },
            },
            primary_keys={"entities": "id", "events": "id"},
            relationships=[("events.owner", "entities.id")],
        ),
        entity="entities",
        key=0,
        primitives=["std"],
        conditional=False,
    )
    row: dict[str, Any] = {
        "case": args.case,
        "seed": args.seed,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
        ).strip(),
    }
    measure(row, "fit", lambda: model.fit(query))
    # Record wrong results from the previous implementation as observations.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = measure(row, "transform", lambda: model.transform(query))[:, 0]
    checked = np.r_[sample, np.arange(1, n, 256)]
    expected = [stdev(map(float, values[i])) for i in checked]
    row["checked"] = len(checked)
    row["outside_tolerance"] = sum(
        not math.isclose(got, want, rel_tol=1e-12, abs_tol=math.ulp(0.0))
        for got, want in zip(result[checked], expected, strict=True)
    )
    row["ordinary_digest"] = digest(result.reshape(-1, 16)[:, 1:])
    row["features_digest"] = digest(result)
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
