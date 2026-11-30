"""Isolate full and compressed histogram batches from model and data setup."""

import argparse
import json
from typing import Any

import numpy as np

from benchmarks.experiments.aggregation.phases import digest, measure
from sklink.tree._criteria import SquaredError  # noqa: PLC2701
from sklink.tree._splitter import NodeStats, NumericBlock, best_numeric_blocks  # noqa: PLC2701


def main() -> None:
    """Compare only like-sized inputs within each path and revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=("full", "compressed"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    # Both paths have 1,048,576 codes and 256 possible bins per column.
    n_blocks, rows = (4, 8192) if args.path == "full" else (1024, 32)
    blocks = []
    criterion = SquaredError()
    for _ in range(n_blocks):
        codes = rng.integers(0, 256, (rows, 32), dtype=np.uint8)
        y = rng.integers(-8, 9, rows)
        w = rng.integers(1, 5, rows)
        stats = np.column_stack((w, w * y, w * y * y)).astype(float)
        node = NodeStats(stats, np.ones(rows), None, 3)
        blocks.append(
            NumericBlock(
                codes,
                np.full(32, 255),
                node,
                float(criterion.cost(stats.sum(axis=0))),
                2,
                1.0,
            )
        )
    row: dict[str, Any] = {"path": args.path, "seed": args.seed}
    scores = measure(row, "kernel", lambda: best_numeric_blocks(blocks, criterion))
    row["digests"] = [
        digest(np.concatenate(values)) for values in zip(*scores, strict=True)
    ]
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
