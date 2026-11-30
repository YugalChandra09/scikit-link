"""Run the frozen return-forecast comparisons in fresh single-thread workers."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Run all methods in both orders and retain each audit in the output file."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    methods = [
        "rate",
        *(
            f"{model}-{variant}"
            for model in ("hist", "lgbm")
            for variant in ("raw", "support", "cadence")
        ),
    ]
    with args.out.open("x", encoding="utf-8") as stream:
        for case in ("retail", "messages"):
            for back in (4, 0):
                for rep, order in enumerate((methods, methods[::-1], ["audit"])):
                    for method in order:
                        cmd = [
                            sys.executable,
                            "-m",
                            "benchmarks.experiments.event_cadence.observe",
                            case,
                            str(back),
                            method,
                            "--cache",
                            str(args.cache),
                        ]
                        row = json.loads(
                            subprocess.check_output(cmd, env=env, text=True)
                        )
                        print(
                            json.dumps({**row, "repeat": rep}, sort_keys=True),
                            file=stream,
                            flush=True,
                        )


if __name__ == "__main__":
    main()
