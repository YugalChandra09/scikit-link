"""RelBench leaderboard submissions: ``python -m benchmarks.leaderboard <family>``.

Runs the benchmark on every task of one leaderboard family (``classification``
or ``regression``) with ``--predictions``, then scores each method's folder
with RelBench's own checker (``relbench.submit.evaluate_submission``), which
also says whether the family is complete and valid. The folder of a valid
method and seed is what ``python -m relbench.submit <folder>`` packages into
the zip that goes with a submission issue on ``stanford-star/relbench``.

The task lists are RelBench's ``LEADERBOARD_TASKS``, so they follow the
installed version. Results files are written as by ``benchmarks.run``, one
per task, and a task already done (its prediction file exists for every
selected method and seed) is skipped, so a long run can be resumed.

Examples
--------
Plan without running::

    uv run --group benchmarks --with relbench python -m benchmarks.leaderboard \
        classification --methods sklink_featurizer_lightgbm --dry-run

Run, then check the predictions::

    uv run --group benchmarks --with relbench python -m benchmarks.leaderboard \
        classification --methods sklink_featurizer_lightgbm --seeds 1 --download
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks import run
from benchmarks._harness import predictions_dir
from benchmarks.datasets import get_task
from benchmarks.methods import resolve_methods

PREDICTIONS = Path(__file__).parent / "predictions"
FAMILIES = ("classification", "regression")


def leaderboard_tasks(family: str) -> list[tuple[str, str]]:
    """``(dataset, task)`` pairs of a RelBench leaderboard family.

    Parameters
    ----------
    family : {"classification", "regression"}
        Leaderboard family.

    Returns
    -------
    tasks : list of (str, str)
        In RelBench's order.
    """
    from relbench.submit import LEADERBOARD_TASKS

    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}.")
    pairs = [name.split("/", 1) for name in LEADERBOARD_TASKS[family]]
    return [(dataset, task) for dataset, task in pairs]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.leaderboard",
        description="Run one RelBench leaderboard family and check the predictions.",
    )
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument(
        "--methods",
        nargs="+",
        required=True,
        help="methods to run (names, <features>_gbdt aliases or globs)",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PREDICTIONS,
        metavar="DIR",
        help="predictions folder (benchmarks/predictions)",
    )
    parser.add_argument("--seeds", type=int, default=1, help="repetitions (1)")
    parser.add_argument(
        "--tasks", nargs="+", metavar="DATASET/TASK", help="only these tasks"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="skip running, only check"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan and stop"
    )
    return parser


def _done(
    root: Path, methods: Sequence[str], seeds: int, dataset: str, task: str
) -> bool:
    return all(
        (predictions_dir(root, m, s) / f"{dataset}__{task}.csv").exists()
        for m in methods
        for s in range(seeds)
    )


def check(root: Path, methods: Sequence[str], seeds: int) -> dict[str, Any]:
    """Score every method and seed folder with RelBench's checker.

    Returns
    -------
    reports : dict
        ``{"<method>/seed<N>": evaluate_submission(...)}`` for each folder
        that holds predictions.
    """
    from relbench.submit import evaluate_submission

    reports: dict[str, Any] = {}
    for method in methods:
        for seed in range(seeds):
            folder = predictions_dir(root, method, seed)
            if not any(folder.glob("*.csv")):
                continue
            reports[f"{method}/seed{seed}"] = evaluate_submission(folder, verbose=True)
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit code."""
    args, rest = _parser().parse_known_args(argv)
    if "--predictions" in rest or "--seeds" in rest:
        print(
            "error: give --predictions and --seeds before the run options",
            file=sys.stderr,
        )
        return 2
    methods = resolve_methods(args.methods)
    tasks = leaderboard_tasks(args.family)
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [t for t in tasks if "/".join(t) in wanted]
    known = []
    for dataset, task in tasks:
        try:
            get_task(dataset, task)
        except ValueError:
            print(f"skip {dataset}/{task}: not registered in benchmarks/datasets")
            continue
        known.append((dataset, task))
    todo = [t for t in known if not _done(args.predictions, methods, args.seeds, *t)]
    print(
        f"{args.family}: {len(tasks)} tasks, {len(known)} registered, "
        f"{len(todo)} to run; methods: {', '.join(methods)}"
    )
    if args.dry_run:
        for dataset, task in todo:
            print(f"  {dataset}/{task}")
        return 0
    failed = []
    if not args.check_only:
        for dataset, task in todo:
            code = run.main(
                [
                    dataset,
                    "--task",
                    task,
                    "--seeds",
                    str(args.seeds),
                    "--predictions",
                    str(args.predictions),
                    "--methods",
                    *methods,
                    *rest,
                ]
            )
            if code != 0:
                failed.append(f"{dataset}/{task}")
    reports = check(args.predictions, methods, args.seeds)
    for name, report in reports.items():
        print(f"{name}: validated families {report['validated'] or 'none'}")
    if failed:
        print(f"failed tasks: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
