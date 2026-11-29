"""Command line entry point: ``python -m benchmarks.run <dataset> [options]``.

Examples
--------
List datasets, tasks and methods with their availability::

    uv run python -m benchmarks.run --list

Run every available method on Home Credit with the protocol defaults::

    uv run --group benchmarks python -m benchmarks.run home_credit

A quick check on synthetic data::

    uv run python -m benchmarks.run synthetic --seeds 1 --n-splits 2 \
        --n-trials 0 --methods "*_hgb" sklink_forest
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks._harness import (
    RunConfig,
    build_document,
    make_splits,
    run_method,
    splits_digest,
)
from benchmarks.datasets import DATASETS, DatasetUnavailableError, LoadOptions, get_task
from benchmarks.methods import LEARNERS, METHODS, default_learners, resolve_methods
from benchmarks.schema import (
    ProtocolMismatchError,
    merge_results,
    read_results,
    results_path,
    validate,
    write_results,
)
from sklink.exceptions import SklinkWarning

__all__ = ["main"]

RESULTS = Path(__file__).parent / "results"


def _default_cache() -> Path:
    env = os.environ.get("SKLINK_BENCHMARKS_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "sklink-benchmarks"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run",
        description="Run the scikit-link benchmarks on one dataset and task.",
    )
    parser.add_argument("dataset", nargs="?", help="dataset name (see --list)")
    parser.add_argument("--task", help="task of the dataset (default: its first)")
    parser.add_argument(
        "--methods",
        nargs="+",
        help="method names, <features>_gbdt aliases or glob patterns "
        "(default: every feature set with the installed GBDTs, plus the "
        "relational forest and tree)",
    )
    parser.add_argument("--seeds", type=int, default=5, help="repetitions (5)")
    parser.add_argument("--n-splits", type=int, default=5, help="folds (5)")
    parser.add_argument(
        "--n-trials", type=int, default=30, help="configurations per search (30)"
    )
    parser.add_argument(
        "--budget-seconds", type=float, help="time budget of each search"
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1, help="threads of every method (-1: all)"
    )
    parser.add_argument("--out", type=Path, default=RESULTS, help="results folder")
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="raw data folder (default: $SKLINK_BENCHMARKS_CACHE or "
        "~/.cache/sklink-benchmarks)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download missing data with your own credentials (Kaggle, RelBench)",
    )
    parser.add_argument(
        "--dataset-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dataset-specific option, e.g. n_entities=500 for synthetic",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="METHOD.PARAM=VALUE",
        help="override a feature parameter, or fix a model parameter (removed "
        "from the search); METHOD.learner.PARAM=VALUE fixes a learner parameter "
        "(removed from the search). METHOD may be a glob pattern; VALUE is "
        "parsed as JSON when possible",
    )
    parser.add_argument(
        "--replace-protocol",
        action="store_true",
        help="when the stored results used another split, seeds, metric, folds "
        "or tuning budget, drop their run entries (reported entries are kept) "
        "instead of failing",
    )
    parser.add_argument(
        "--refit",
        choices=("train", "train+val"),
        default="train",
        help="rows of the final fit on official splits: train (RelBench's "
        "baselines) or train+val, with the configuration chosen on val (train)",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        metavar="DIR",
        help="write the test predictions of official splits to "
        "DIR/<method>/seed<N>/<dataset>__<task>.csv (RelBench leaderboard format)",
    )
    parser.add_argument(
        "--list", action="store_true", help="list datasets, tasks and methods"
    )
    parser.add_argument(
        "--validate", action="store_true", help="validate every results file in --out"
    )
    return parser


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _key_values(items: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"Expected KEY=VALUE, got {item!r}.")
        out[name] = _value(value)
    return out


def _overrides(items: Sequence[str]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for target, value in _key_values(items).items():
        parts = target.split(".")
        if len(parts) == 2:
            pattern, part, param = parts[0], "features", parts[1]
        elif len(parts) == 3 and parts[1] == "learner":
            pattern, part, param = parts[0], "learner", parts[2]
        else:
            raise SystemExit(
                f"Expected METHOD.PARAM or METHOD.learner.PARAM, got {target!r}."
            )
        matches = fnmatch.filter(METHODS, pattern)
        if not matches:
            raise SystemExit(f"--set {target}: no method matches {pattern!r}.")
        for name in matches:
            out.setdefault(name, {}).setdefault(part, {})[param] = value
    return out


def _list() -> None:
    print("Datasets and tasks (metric, split):")
    for dataset, tasks in DATASETS.items():
        for spec in tasks.values():
            print(
                f"  {dataset:<12} --task {spec.task:<16} "
                f"{spec.metric:<8} {spec.split:<9} {spec.description}"
            )
    print(
        "\nLearners: "
        + ", ".join(
            f"{n}{'' if lr.available() else ' (not installed)'}"
            for n, lr in LEARNERS.items()
        )
    )
    print(f"Default GBDTs (<features>_gbdt): {', '.join(default_learners())}")
    print("\nMethods (family):")
    for name, method in METHODS.items():
        reason = method.unavailable()
        status = f"  [{reason}]" if reason else ""
        print(f"  {name:<34} {method.family:<13}{status}")


def _validate_folder(folder: Path) -> int:
    files = sorted(folder.glob("*__*.json"))
    failures = 0
    for path in files:
        try:
            read_results(path)
        except ValueError as error:
            failures += 1
            print(f"{path.name}: {error}")
        else:
            print(f"{path.name}: ok")
    if not files:
        print(f"No results files in {folder}.")
    return 1 if failures else 0


def _incomparable(stored: dict[str, Any], digest: str, config: RunConfig) -> list[str]:
    """Why stored run entries cannot sit next to this run's (fairness rules)."""
    problems = []
    for entry in stored["results"]:
        if entry["source"] != "run":
            continue
        params = entry["params"]
        if params.get("splits_digest", digest) != digest:
            problems.append(
                f"{entry['method']} was run on other splits or labels (another "
                "dataset option, data version or splitter)"
            )
        tuning = entry["tuning"] or {}
        if (tuning.get("n_trials"), tuning.get("budget_seconds")) != (
            config.n_trials,
            config.budget_seconds,
        ):
            problems.append(
                f"{entry['method']} was tuned with n_trials={tuning.get('n_trials')}"
                f", budget_seconds={tuning.get('budget_seconds')}"
            )
    return problems


def _summary(document: dict[str, Any]) -> None:
    metric = document["metric"]
    ordered = sorted(
        document["results"],
        key=lambda r: r["score_mean"],
        reverse=metric["higher_is_better"],
    )
    print(
        f"\n{document['dataset']['name']}/{document['dataset']['task']} "
        f"({metric['name']}):"
    )
    for r in ordered:
        fit = "" if r["fit_seconds"] is None else f"  fit {r['fit_seconds']:.1f}s"
        std = "" if r["score_std"] is None else f" +/- {r['score_std']:.4f}"
        print(f"  {r['method']:<34} {r['score_mean']:.4f}{std}{fit}  [{r['source']}]")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface.

    Parameters
    ----------
    argv : sequence of str or None
        Arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    status : int
        Exit status.
    """
    args = _parser().parse_args(argv)
    if args.list:
        _list()
        return 0
    if args.validate:
        return _validate_folder(args.out)
    if args.dataset is None:
        _parser().print_usage()
        return 2
    if args.seeds < 1 or args.n_splits < 1 or args.n_trials < 0:
        raise SystemExit("--seeds and --n-splits must be >= 1, --n-trials >= 0.")

    try:
        spec = get_task(args.dataset, args.task)
        names = resolve_methods(args.methods)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    config = RunConfig(
        seeds=args.seeds,
        n_splits=args.n_splits,
        n_trials=args.n_trials,
        budget_seconds=args.budget_seconds,
        n_jobs=args.n_jobs,
        overrides=_overrides(args.set),
        predictions=args.predictions,
        refit=args.refit,
    )
    options = LoadOptions(
        cache_dir=args.cache or _default_cache(),
        download=args.download,
        extra=_key_values(args.dataset_option),
    )
    print(f"Loading {spec.dataset}/{spec.task} ...")
    try:
        data = spec.load(options)
    except DatasetUnavailableError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.predictions is not None and (
        spec.split != "official" or data.prediction_columns is None
    ):
        print(
            f"note: {spec.dataset}/{spec.task} has no official prediction table; "
            "--predictions writes nothing."
        )
    splits = make_splits(spec, data, config)

    path = results_path(args.out, spec.dataset, spec.task)
    stored = read_results(path) if path.exists() else None
    if stored is not None:
        # Every GBDT gets the same tuning budget and every method the same folds
        # (rules 1 and 3), also across separate runs merged into one file.
        problems = _incomparable(stored, splits_digest(splits, data.y), config)
        if problems and not args.replace_protocol:
            print(
                f"error: {path} holds results that are not comparable with this "
                "run: " + "; ".join(problems) + ". Use the same settings, another "
                "--out folder, or --replace-protocol.",
                file=sys.stderr,
            )
            return 1
        if problems:
            kept = [r for r in stored["results"] if r["source"] == "reported"]
            stored = {**stored, "results": kept}
    try:
        # Fail before any work when the stored results are not comparable.
        merge_results(
            stored,
            build_document(spec, data, config, []),
            replace_protocol=args.replace_protocol,
        )
    except ProtocolMismatchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if stored is not None:
        before = stored["environment"]
        here = build_document(spec, data, config, [])["environment"]
        if (before["cpu"], before["platform"]) != (here["cpu"], here["platform"]):
            print(
                "note: the stored results come from another machine "
                f"({before['cpu']}); times are only comparable on one machine."
            )

    document = stored
    for name in names:
        method = METHODS[name]
        reason = method.unavailable(data)
        if reason is not None:
            print(f"skip {name}: {reason}")
            continue
        print(f"{name} ...")
        with warnings.catch_warnings(record=True) as caught:
            # The same notice would otherwise repeat on every split: collect the
            # warnings and print each distinct one once.
            warnings.simplefilter("always", SklinkWarning)
            entry = run_method(method, spec, data, splits, config)
        for text in dict.fromkeys(
            f"{w.category.__name__}: {w.message}" for w in caught
        ):
            print(f"  warning: {text}")
        new = build_document(spec, data, config, [entry])
        document = merge_results(document, new, replace_protocol=args.replace_protocol)
        validate(document)
        write_results(path, document)
    if document is None:
        print("Nothing was run.")
        return 1
    _summary(document)
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
