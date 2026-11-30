"""Run paired fresh processes for each frozen histogram-indexing workload."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment
from benchmarks.experiments.histogram_indices.observe import CASES


def main() -> None:
    """Keep the CPU affinity inherited from the caller and reverse order per repeat."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in (38201, 38202, 38203):
            for case in CASES:
                for repeat in range(2):
                    variants = [("base", args.base), ("candidate", args.candidate)]
                    if (seed + repeat) % 2:
                        variants.reverse()
                    for label, source in variants:
                        output = subprocess.check_output(
                            [
                                sys.executable,
                                str(Path(__file__).with_name("observe.py")),
                                case,
                                str(seed),
                                str(args.cache.resolve()),
                            ],
                            env=environment(source.resolve()),
                            text=True,
                        )
                        row = json.loads(output)
                        row.update(variant=label, repeat=repeat)
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
