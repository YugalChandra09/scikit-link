"""Measure an estimator materializing child rows for repeated temporal cutoffs."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sklink
from benchmarks._measure import MemoryMeter  # noqa: PLC2701
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Time a cold count-only transform and check every result analytically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    seed = parser.parse_args().seed
    entities = np.arange(2048)
    fanout = 160
    days = np.arange(fanout)
    epoch = np.datetime64("2020-01-01")
    row = np.arange(len(entities) * fanout)
    database = Database(
        {
            "entities": {"id": entities},
            "events": {
                "id": row,
                "entity": np.repeat(entities, fanout),
                "day": epoch + np.tile(days, len(entities)).astype("timedelta64[D]"),
            },
        },
        primary_keys={"entities": "id", "events": "id"},
        relationships=[("events.entity", "entities.id")],
        time_columns={"events": "day"},
    )
    cut = np.tile(np.arange(10, 161, 10), len(entities))
    samples = pd.DataFrame(
        {"id": np.repeat(entities, 16), "cutoff": epoch + cut.astype("timedelta64[D]")}
    )
    order = np.random.default_rng(seed).permutation(len(samples))
    model = RelationalFeaturizer(
        database,
        entity="entities",
        key="id",
        time="cutoff",
        primitives=["count"],
        conditional=False,
        max_categories=0,
        max_relationship_depth=1,
    )
    model.fit(samples.iloc[:1])
    with MemoryMeter() as meter:
        start = time.perf_counter()
        counts = model.transform(samples.iloc[order])
        seconds = time.perf_counter() - start
    np.testing.assert_array_equal(counts[:, 0], cut[order])
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(sklink.__file__).parent, text=True
    ).strip()
    print(
        json.dumps(
            {
                "revision": revision,
                "seed": seed,
                "transform_s": seconds,
                "rss_mib": meter.peak_rss_mb,
                "increase_mib": meter.peak_mb,
                "digest": hashlib.sha256(counts.tobytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
