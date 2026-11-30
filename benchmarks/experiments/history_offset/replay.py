"""Run history and learned forecasts on the frozen returning-series periods."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment
from benchmarks.experiments.history_offset.observe import ORIGINS


def main() -> None:
    """Reverse fresh-process method order, or run the separate cutoff audits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    script = Path(__file__).with_name("observe.py").resolve()
    env = environment(script.parents[3])
    with args.out.open("x") as stream:
        for case, dates in ORIGINS.items():
            for idx in range(len(dates)):
                for repeat in range(1 if args.audit else 2):
                    methods = (
                        ["audit"] if args.audit else ["history", "direct", "residual"]
                    )
                    if (idx + repeat) % 2:
                        methods.reverse()
                    for method in methods:
                        value = subprocess.check_output(
                            [
                                sys.executable,
                                str(script),
                                str(args.cache.resolve()),
                                case,
                                str(idx),
                                method,
                            ],
                            env=env,
                            text=True,
                        )
                        row = json.loads(value)
                        row["repeat"] = repeat
                        print(json.dumps(row, sort_keys=True), file=stream, flush=True)


if __name__ == "__main__":
    main()
