"""Run reversed-order forest prediction pairs on one CPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Use fresh processes for each matched measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    script = Path(__file__).with_name("observe.py")
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in (61701, 61702, 61703):
            for case in ("digits", "static", "temporal"):
                for repeat in range(2):
                    variants = [("base", args.base), ("candidate", args.candidate)]
                    if (seed + repeat) % 2:
                        variants.reverse()
                    for name, source in variants:
                        value = subprocess.check_output(
                            [sys.executable, str(script), case, str(seed)],
                            env=environment(source.resolve()),
                            text=True,
                        )
                        row = json.loads(value)
                        row.update(variant=name, repeat=repeat)
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
