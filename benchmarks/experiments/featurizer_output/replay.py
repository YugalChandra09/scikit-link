"""Run the fixed featurizer comparison against two worktrees in fresh processes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Keep observations in invocation order and refuse to replace an existing run."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "cache", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    roots = (args.baseline.resolve(), args.candidate.resolve())
    runner = roots[1] / "benchmarks/experiments/featurizer_output/observe.py"
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    with args.out.open("x", encoding="utf-8") as stream:
        for si, seed in enumerate((6197, 8221, 9349)):
            for ci, case in enumerate(("har", "bike")):
                for bi, backend in enumerate(("pandas", "polars")):
                    for ni, size in enumerate((32, 16384)):
                        for position, root in enumerate(
                            roots if (si + ci + bi + ni) % 2 == 0 else roots[::-1]
                        ):
                            cmd = [
                                sys.executable,
                                str(runner),
                                case,
                                backend,
                                str(size),
                                str(seed),
                                "--cache",
                                str(args.cache.resolve()),
                            ]
                            raw = subprocess.check_output(
                                cmd,
                                cwd=root,
                                text=True,
                                env={
                                    **env,
                                    "PYTHONPATH": os.pathsep.join(
                                        map(str, (root / "src", runner.parents[3]))
                                    ),
                                },
                            )
                            print(
                                json.dumps(
                                    {**json.loads(raw), "position": position},
                                    sort_keys=True,
                                ),
                                file=stream,
                                flush=True,
                            )


if __name__ == "__main__":
    main()
