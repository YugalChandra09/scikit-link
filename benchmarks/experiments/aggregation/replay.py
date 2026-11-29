"""Repeat the aggregation comparisons from the three source checkouts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def environment(source: Path) -> dict[str, str]:
    """Use one learner thread and select the installed package's source explicitly."""
    return {
        **os.environ,
        **dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join([str(source / "src"), str(REPO)]),
    }


def main() -> None:
    """Run the official CLI and rotate phase experiments across fresh processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--csr", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=REPO)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--part",
        choices=["real", "native", "phases", "traversal", "matched"],
        required=True,
    )
    args = parser.parse_args()
    base, csr, final = (p.resolve() for p in (args.baseline, args.csr, args.candidate))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.part in {"phases", "traversal"}:
        with (out / (args.part + ".jsonl")).open("x", encoding="utf-8") as stream:
            for repeat, seed in enumerate((101, 102, 103)):
                order = [base, csr, final]
                order = order[repeat:] + order[:repeat]
                cases = (
                    ["small", "wide", "history", "nanoseconds"]
                    if args.part == "phases"
                    else [None]
                )
                for case in cases:
                    command = [sys.executable, str(HERE / (args.part + ".py"))]
                    if case:
                        command.append(case)
                    for source in order:
                        subprocess.run(
                            [*command, str(seed)],
                            cwd=REPO,
                            env=environment(source),
                            stdout=stream,
                            check=True,
                        )
        return
    tasks = [
        ("pkdd99", "loan_default"),
        *(
            ("rel-f1", name)
            for name in ("driver-top3", "driver-position", "driver-dnf")
        ),
    ]
    variants = [("base", base), ("candidate", final), ("window", final)]
    if args.part == "native":
        tasks = [("synthetic", task) for task in ("classification", "regression")]
        variants = variants[:2]
    for variant, source in variants:
        for data, task in tasks:
            # RelBench accepts its dataset name as a local directory. Run from
            # the cache when an explicitly downloaded snapshot is available.
            cache = args.cache.resolve()
            cwd = cache if (cache / data / "manifest.yaml").is_file() else source
            if args.part == "matched":
                command = [
                    sys.executable,
                    str(HERE / "matched.py"),
                    data,
                    task,
                    "--cache",
                    str(args.cache.resolve()),
                ]
                if variant == "window":
                    command.append("--window")
                path = out / f"matched-{data}-{task}-{variant}.jsonl"
                with path.open("x", encoding="utf-8") as stream:
                    subprocess.run(
                        command,
                        cwd=cwd,
                        env=environment(source),
                        stdout=stream,
                        check=True,
                    )
                continue
            methods = ["sklink_featurizer_lightgbm"]
            extra = []
            if args.part == "native":
                methods = ["sklink_tree"]
                extra = [
                    "--dataset-option",
                    "n_entities=350",
                    "--dataset-option",
                    "random_state=90",
                ]
            elif variant == "base":
                methods.append(
                    "manual_lightgbm" if data == "pkdd99" else "entity_only_lightgbm"
                )
            elif variant == "window":
                extra = ["--set", 'sklink_featurizer_lightgbm.windows=["90d"]']
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.run",
                    data,
                    "--task",
                    task,
                    "--methods",
                    *methods,
                    "--seeds",
                    "2",
                    "--n-splits",
                    "5",
                    "--n-trials",
                    "0",
                    "--n-jobs",
                    "1",
                    "--cache",
                    str(args.cache.resolve()),
                    "--out",
                    str(out / variant),
                    *extra,
                ],
                cwd=cwd,
                env=environment(source),
                check=True,
            )


if __name__ == "__main__":
    main()
