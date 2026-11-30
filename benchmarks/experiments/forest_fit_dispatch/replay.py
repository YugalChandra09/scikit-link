"""Repeat the fixed paired comparison with two checked-out revisions."""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

SEEDS = (4169, 7523, 8931)


def main() -> None:
    """Run each observation in a fresh process and save all pairs in order."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--bike", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--diagnostic", action="store_true")
    args = p.parse_args()
    roots = (args.baseline.resolve(), args.candidate.resolve())
    # Use the measured harness for both revisions, including its timing boundaries.
    repo = roots[1]
    script = repo / "benchmarks/experiments/forest_fit_dispatch/observe.py"
    bike = args.bike.resolve()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    with args.output.open("x", encoding="utf-8") as stream:
        for repeat in range(4 if args.diagnostic else 1):
            for i, seed in enumerate(SEEDS):
                cases = [("bike", 32, False)]
                if not args.diagnostic:
                    cases = [("digits", 32, False), *cases]
                    cases.extend(
                        ("stress", n, trace)
                        for trace, n in itertools.product((False, True), (50, 500))
                    )
                    if i == 0:
                        cases.append(("parity", 40, False))
                for case, trees, trace in cases:
                    for position, root in enumerate(
                        roots if (i + repeat) % 2 == 0 else roots[::-1]
                    ):
                        cmd = [
                            sys.executable,
                            str(script),
                            case,
                            str(seed),
                            "--trees",
                            str(trees),
                            "--bike",
                            str(bike),
                        ]
                        if trace:
                            cmd.append("--trace")
                        output = subprocess.check_output(
                            cmd,
                            text=True,
                            cwd=root,
                            env={
                                **env,
                                "PYTHONPATH": os.pathsep.join(
                                    map(str, (root / "src", repo))
                                ),
                            },
                        )
                        for line in output.splitlines():
                            row = json.loads(line)
                            if args.diagnostic:
                                row.update(repeat=repeat, position=position)
                            print(
                                json.dumps(row, sort_keys=True), file=stream, flush=True
                            )


if __name__ == "__main__":
    main()
