"""Run all matched CPU comparisons in fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Alternate source order and retain all observations."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "archive", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        for block in (0, 1):
            for case in ("dense", "sparse", "small", "movie"):
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("observe.py")),
                    case,
                    str(block),
                    str(args.archive.resolve()),
                ]
                for repeat in (0, 1):
                    variants = [("base", args.base), ("candidate", args.candidate)]
                    if (block + repeat) % 2:
                        variants.reverse()
                    for name, source in variants:
                        row = json.loads(
                            subprocess.check_output(
                                command, env=environment(source.resolve()), text=True
                            )
                        )
                        row.update(variant=name, repeat=repeat)
                        print(json.dumps(row, sort_keys=True), file=stream, flush=True)


if __name__ == "__main__":
    main()
