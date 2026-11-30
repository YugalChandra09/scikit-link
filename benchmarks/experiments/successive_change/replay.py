"""Run each temporal summary and control in counterbalanced fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment
from benchmarks.experiments.successive_change.observe import METHODS


def main() -> None:
    """Keep the official split and both timing repetitions."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    here = Path(__file__).resolve()
    with args.out.open("x", encoding="utf-8") as stream:
        for i, dataset in enumerate(("FordA", "ECG5000")):
            for repeat in (0, 1):
                for method in METHODS if (i + repeat) % 2 == 0 else reversed(METHODS):
                    row = json.loads(
                        subprocess.check_output(
                            [
                                sys.executable,
                                str(here.with_name("observe.py")),
                                dataset,
                                method,
                                str(args.cache.resolve()),
                            ],
                            env=environment(here.parents[3]),
                            text=True,
                        )
                    )
                    row["repeat"] = repeat
                    print(json.dumps(row, sort_keys=True), file=stream, flush=True)


if __name__ == "__main__":
    main()
