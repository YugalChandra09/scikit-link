"""Run the same worker against two checkouts in fresh paired processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Alternate which revision runs first in each pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    worker = Path(__file__).with_name("observe.py").resolve()
    revisions = [args.baseline.resolve(), args.candidate.resolve()]
    with args.output.open("x", encoding="utf-8") as output:
        for case in ("small", "movies", "bank"):
            for repeat in range(4):
                for source in revisions if repeat % 2 == 0 else reversed(revisions):
                    row = json.loads(
                        subprocess.check_output(
                            [
                                sys.executable,
                                str(worker),
                                case,
                                str(args.data.resolve()),
                            ],
                            env=environment(source),
                            text=True,
                        )
                    )
                    print(
                        json.dumps(dict(row, repeat=repeat), sort_keys=True),
                        file=output,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
