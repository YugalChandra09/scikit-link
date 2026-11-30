"""Replay the frozen forecast study on one CPU with fresh worker processes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Save paired timings and physical-deletion audits without overwriting results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    methods = ("native", "history", "lgbm", "blend")
    with args.out.open("x", encoding="utf-8") as stream:
        for case in ("ett", "metro"):
            for back in (5, 0):
                for rep, order in enumerate((methods, methods[::-1], ("audit",))):
                    for method in order:
                        cmd = [
                            sys.executable,
                            "-m",
                            "benchmarks.experiments.causal_history_blend.observe",
                            case,
                            str(back),
                            method,
                            "--cache",
                            str(args.cache),
                        ]
                        row = json.loads(
                            subprocess.check_output(cmd, text=True, env=env)
                        )
                        print(
                            json.dumps({**row, "repeat": rep}, sort_keys=True),
                            file=stream,
                            flush=True,
                        )


if __name__ == "__main__":
    main()
