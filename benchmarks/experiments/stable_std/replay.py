"""Run paired estimator checks for temporal offsets and ordinary mixed catalogs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Rotate process order and emit one record per estimator observation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extreme-scales", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    cases: list[tuple[str, str | None]] = [
        ("classification", "zero"),
        ("classification", "large"),
        ("regression", "zero"),
        ("regression", "large"),
        ("wide", None),
        ("history", None),
    ]
    seeds = (14651, 14652, 14653)
    if args.extreme_scales:
        cases = [(case, None) for case in ("wide", "history", "ordinary", "mixed")]
        seeds = (37171, 37172, 37173)
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in args.seeds or seeds:
            for case, origin in cases:
                if origin:
                    command = [
                        sys.executable,
                        str(HERE / "offsets.py"),
                        case,
                        str(seed),
                        origin,
                    ]
                elif case in {"ordinary", "mixed"}:
                    command = [
                        sys.executable,
                        str(HERE / "extremes.py"),
                        case,
                        str(seed),
                    ]
                else:
                    command = [
                        sys.executable,
                        str(HERE.parent / "aggregation" / "phases.py"),
                        case,
                        str(seed),
                    ]
                for repeat in range(2):
                    variants = [("base", args.base), ("candidate", args.candidate)]
                    if (repeat + seed) % 2:
                        variants.reverse()
                    for variant, src in variants:
                        run = subprocess.run(
                            command,
                            env=environment(src.resolve()),
                            stdout=subprocess.PIPE,
                            text=True,
                            check=True,
                        )
                        row = json.loads(run.stdout)
                        row.update(variant=variant, repeat=repeat)
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
