"""Replay the paired sparse mode comparison in isolated processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Keep the workload fixed and reverse order within each seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7341, 7342, 7343])
    args = parser.parse_args()
    sources = [("base", args.baseline), ("candidate", args.candidate)]
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in args.seeds:
            for i, case in enumerate(("uniform", "skew", "wide", "history")):
                driver = (
                    (HERE.parent / "aggregation" / "phases.py")
                    if case in ("wide", "history")
                    else HERE / "focused.py"
                )
                for repeat in (0, 1):
                    order = sources if (i + seed + repeat) % 2 else sources[::-1]
                    for variant, source in order:
                        result = subprocess.run(
                            [sys.executable, str(driver), case, str(seed)],
                            env=environment(source.resolve()),
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        row = json.loads(result.stdout)
                        row.update(variant=variant, repeat=repeat)
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
