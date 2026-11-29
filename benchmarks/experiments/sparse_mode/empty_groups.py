"""Measure grouped mode when only one in 1,024 queried entities has events."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks._measure import MemoryMeter  # noqa: PLC2701
from benchmarks.experiments.aggregation.phases import digest
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import KernelContext, get_kernel


def main() -> None:
    """Report sampled RSS and the lifetime high-water mark on Linux."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["kernel", "public"])
    parser.add_argument("seed", type=int)
    parser.add_argument("variant")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n = 8_388_608 if args.case == "kernel" else 524_288
    owners = np.arange(0, n, 1024)
    group = np.repeat(owners, 8)
    lowest = rng.integers(4096, size=len(owners))
    codes = np.tile([0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0], len(owners)) + np.repeat(
        lowest, 8
    )
    if args.case == "kernel":
        kernel = get_kernel("mode")
        with MemoryMeter() as meter:
            start = time.perf_counter()
            values, missing = kernel(
                group, codes, n, {}, KernelContext(all_group=group)
            )
            seconds = time.perf_counter() - start
    else:
        pop = pd.DataFrame({"id": np.arange(n)})
        events = pd.DataFrame(
            {
                "id": np.arange(len(group)),
                "owner": group,
                "label": [f"k{int(k):05d}" for k in codes],
            }
        )
        db = Database(
            {"users": pop, "events": events},
            primary_keys={"users": "id", "events": "id"},
            relationships=[("events.owner", "users.id")],
        )
        name = "mode(events.label)"
        feature = RelationalFeaturizer(
            db,
            entity="users",
            key="id",
            primitives=["mode"],
            include=[name],
            conditional=False,
        ).fit(pop.iloc[owners])
        np.testing.assert_array_equal(feature.get_feature_names_out(), [name])
        query = pop.iloc[rng.permutation(n)]
        with MemoryMeter() as meter:
            start = time.perf_counter()
            values = feature.transform(query)[:, 0]
            seconds = time.perf_counter() - start
        missing = np.isnan(values)
    hwm = None
    status = Path("/proc/self/status")
    if status.is_file():
        line = next(
            line
            for line in status.read_text().splitlines()
            if line.startswith("VmHWM:")
        )
        hwm = int(line.split()[1]) / 1024
    assert (~missing).sum() == len(owners)
    if args.case == "kernel":
        np.testing.assert_array_equal(values[owners], lowest)
    else:
        np.testing.assert_array_equal(missing, query.id.to_numpy() % 1024 != 0)
        expected = lowest[query.id.to_numpy()[~missing] // 1024]
        decoded = feature.categories_[name][values[~missing].astype(int)]
        np.testing.assert_array_equal(decoded, [f"k{int(k):05d}" for k in expected])
    print(
        json.dumps(
            dict(
                case=args.case,
                variant=args.variant,
                seed=args.seed,
                groups=n,
                active=len(owners),
                seconds=seconds,
                peak_mib=hwm,
                sampled_mib=meter.peak_rss_mb,
                delta_mib=meter.peak_mb,
                digest=digest(values),
            )
        )
    )


if __name__ == "__main__":
    main()
