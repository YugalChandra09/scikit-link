"""Compare grouping-only and full matrix reuse in matched fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any

from benchmarks.experiments.aggregation.replay import environment


def verify(rows: list[dict[str, Any]]) -> None:
    """Apply the frozen acceptance rule to complete three-variant blocks."""
    for case in ("duplicates", "breast", "har", "temporal"):
        fit_change = []
        rss_saving = []
        for seed in (91601, 91602, 91603):
            by_seed = [r for r in rows if r["case"] == case and r["seed"] == seed]
            for field in (
                "train_digest",
                "test_digest",
                "prediction_digest",
                "leaves_digest",
                "score",
                "reference",
            ):
                assert len({r.get(field) for r in by_seed}) == 1, (case, seed, field)
            for repeat in (0, 1):
                block = [r for r in by_seed if r["repeat"] == repeat]
                by_variant = {r["variant"]: r for r in block}
                assert len(block) == 3
                assert set(by_variant) == {
                    "base",
                    "group",
                    "candidate",
                }
                base, candidate = by_variant["base"], by_variant["candidate"]
                fit_change.append(candidate["fit_s"] / base["fit_s"] - 1)
                rss_saving.append(base["fit_rss_mib"] - candidate["fit_rss_mib"])
        assert median(fit_change) <= 0.15, case
        if case == "duplicates":
            assert median(rss_saving) >= 12, case


def main() -> None:
    """Preserve held-out inputs and reverse order across repeat pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "group", "candidate", "cache", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    with args.out.open("x", encoding="utf-8") as stream:
        for i, seed in enumerate((91601, 91602, 91603)):
            for case in ("duplicates", "breast", "har", "temporal"):
                cmd = [sys.executable, str(here / "observe.py"), case, str(seed)]
                if case in ("har", "temporal"):
                    cmd[1] = str(here.parent / "histogram_indices" / "observe.py")
                    cmd.append(str(args.cache.resolve()))
                variants = [
                    ("base", args.base),
                    ("group", args.group),
                    ("candidate", args.candidate),
                ]
                order = variants[i:] + variants[:i]
                for repeat in (0, 1):
                    for name, source in order if repeat == 0 else list(reversed(order)):
                        row = json.loads(
                            subprocess.check_output(
                                cmd, env=environment(source.resolve()), text=True
                            )
                        )
                        row.update(variant=name, repeat=repeat)
                        print(json.dumps(row, sort_keys=True), file=stream, flush=True)

    verify(
        [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
    )


if __name__ == "__main__":
    main()
