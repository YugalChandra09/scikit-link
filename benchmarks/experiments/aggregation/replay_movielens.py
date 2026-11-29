"""Run the MovieLens comparisons sequentially in isolated processes."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from benchmarks.experiments.aggregation.replay import environment

HERE = Path(__file__).resolve().parent


def verify(output: Path, audit: bool) -> None:
    """Check split equivalence, observation coverage and deterministic predictions."""
    rows = pd.read_json(output, lines=True)
    assert len(rows) == (12 if audit else 64)
    assert not rows.duplicated(["origin", "task", "variant", "repeat"]).any()
    assert (
        rows.groupby("origin")[["train_digest", "test_digest"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    if audit:
        assert (rows.snapshot_samples == rows.n_train + rows.n_test).all()
        return
    defaults = rows[rows.variant.isin(["base", "candidate"])]
    assert (
        defaults.groupby(["origin", "task"])[["features_digest", "prediction_digest"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert (
        rows.groupby(["origin", "task", "variant"])
        .prediction_digest.nunique()
        .eq(1)
        .all()
    )


def main() -> None:
    """Alternate matched workloads and store one observation per process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("combined", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        for origin in range(4):
            for task in (
                ["regression"] if args.audit else ["regression", "classification"]
            ):
                methods = ["base", "candidate", "window"]
                if not args.audit:
                    methods.append("reference")
                order = (
                    methods[origin % len(methods) :] + methods[: origin % len(methods)]
                )
                for repeat in range(1, 2 if args.audit else 3):
                    for method in order if repeat == 1 else reversed(order):
                        source = args.baseline if method == "base" else args.combined
                        command = [
                            sys.executable,
                            str(HERE / "movielens.py"),
                            str(args.archive.resolve()),
                            str(origin),
                            task,
                            method,
                            "--repeat",
                            str(repeat),
                        ]
                        if args.audit:
                            command.append("--audit")
                        subprocess.run(
                            command,
                            env=environment(source.resolve()),
                            stdout=stream,
                            check=True,
                        )

    verify(args.output, args.audit)


if __name__ == "__main__":
    main()
