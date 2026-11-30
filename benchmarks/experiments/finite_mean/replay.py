"""Compare numerical stress and ordinary learners on fixed source revisions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Run both variants on each workload in opposite orders."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "archive", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    with args.output.open("x", encoding="utf-8") as stream:
        for i, seed in enumerate((81831, 81832)):
            for case in ("ordinary", "mixed", "extreme", "wide", "movielens"):
                command = [str(here / "observe.py"), case, str(seed)]
                if case == "wide":
                    command[0] = str(here.parent / "aggregation" / "phases.py")
                if case == "movielens":
                    command = [
                        str(here.parent / "aggregation" / "movielens.py"),
                        str(args.archive.resolve()),
                        str(i + 1),
                        "regression",
                        "base",
                    ]
                for repeat in (0, 1):
                    variants = [("base", args.base), ("candidate", args.candidate)]
                    if (i + repeat) % 2:
                        variants.reverse()
                    for name, source in variants:
                        row = json.loads(
                            subprocess.check_output(
                                [sys.executable, *command],
                                env=environment(source.resolve()),
                                text=True,
                            )
                        )
                        row.update(
                            workload=case, block=i, repeat=repeat, implementation=name
                        )
                        print(json.dumps(row, sort_keys=True), file=stream, flush=True)


if __name__ == "__main__":
    main()
