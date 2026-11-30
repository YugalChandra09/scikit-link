"""Run both source revisions in matched, counterbalanced fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Keep both orders and every observation."""
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "candidate", "cache", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    worker = Path(__file__).with_name("observe.py")
    with args.output.open("x", encoding="utf-8") as stream:
        for index in (1, 2):
            for case in ("synthetic", "pkdd"):
                for repeat in (0, 1):
                    order = [("base", args.base), ("candidate", args.candidate)]
                    if (repeat + index) % 2 == 0:
                        order.reverse()
                    for variant, src in order:
                        row = json.loads(
                            subprocess.check_output(
                                [
                                    sys.executable,
                                    str(worker),
                                    case,
                                    str(index),
                                    str(args.cache.resolve()),
                                ],
                                env=environment(src.resolve()),
                                text=True,
                            )
                        )
                        row.update(variant=variant, repeat=repeat)
                        print(json.dumps(row, sort_keys=True), file=stream, flush=True)


if __name__ == "__main__":
    main()
