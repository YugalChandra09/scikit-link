"""Execute all frozen workloads in individual processes in counterbalanced order."""

import argparse
import subprocess
import sys
from pathlib import Path

from benchmarks.experiments.aggregation.replay import environment


def main() -> None:
    """Record all observations with the same environment and single-thread budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    env = environment(root)
    runner = [sys.executable, "-m", "benchmarks.experiments.robust_dispersion.run"]
    subprocess.run([*runner, "audit", "iqr", str(args.cache)], env=env, check=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for case in ("har", "power", "contaminated", "clean"):
            real = case in {"har", "power"}
            for seed in (0,) if real else (3101, 3102, 3103):
                for repeat in range(2):
                    variants = ["base", "iqr", "reference"] if real else ["base", "iqr"]
                    if (repeat + seed) % 2:
                        variants.reverse()
                    for variant in variants:
                        subprocess.run(
                            [
                                *runner,
                                case,
                                variant,
                                str(args.cache),
                                "--seed",
                                str(seed),
                                "--repeat",
                                str(repeat),
                            ],
                            env=env,
                            stdout=stream,
                            check=True,
                        )


if __name__ == "__main__":
    main()
