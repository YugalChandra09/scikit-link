"""Apply the registered gates and print paired costs with their full range."""

import json
import sys
from pathlib import Path
from statistics import median

PHASES = ("build", "fit", "predict")


def spread(values: list[float], precision: int) -> str:
    """Format an observed median and both extremes."""
    low, mid, high = (
        f"{v:.{precision}f}" for v in (min(values), median(values), max(values))
    )
    return f"{mid} [{low}, {high}]"


def main() -> None:
    """Check completeness, parity with the exact oracle and control budgets."""
    path = Path(sys.argv[1])
    baseline = sys.argv[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 48
    assert len({r["revision"] for r in rows}) == 2
    passed = True
    for dataset in ("bike", "har"):
        for layout in ("typed", "object", "collision"):
            cell = [
                r for r in rows if r["dataset"] == dataset and r["layout"] == layout
            ]
            for field in (
                "train_owners",
                "oracle_features",
                "oracle_prediction",
                "oracle_score",
                "test_owners",
            ):
                assert len({r[field] for r in cell}) == 1, (dataset, layout, field)
            variants = [
                sorted(
                    (r for r in cell if (r["revision"] == baseline) == is_base),
                    key=lambda r: r["repeat"],
                )
                for is_base in (True, False)
            ]
            for variant in variants:
                assert [r["repeat"] for r in variant] == list(range(4))
                for field in (
                    "train_errors",
                    "test_errors",
                    "prediction_errors",
                    "prediction",
                    "score",
                ):
                    assert len({r[field] for r in variant}) == 1
                for r in variant:
                    r["total_s"] = sum(r[p + "_s"] for p in PHASES)
                    r["peak_rss_mib"] = max(r[p + "_rss_mib"] for p in PHASES)
            a, b = variants
            passed &= all(
                b[0][f] == 0
                for f in ("train_errors", "test_errors", "prediction_errors")
            )
            if layout != "collision":
                pairs = list(zip(a, b, strict=True))
                passed &= (
                    median(y["total_s"] - 1.25 * x["total_s"] for x, y in pairs)
                    <= 0.015
                )
                passed &= (
                    median(y["peak_rss_mib"] - x["peak_rss_mib"] for x, y in pairs)
                    <= 20
                )
            print(dataset, layout)
            print("Differing train/test/prediction rows, score, test size")
            for v in variants:
                row = v[0]
                print(
                    row["train_errors"],
                    row["test_errors"],
                    row["prediction_errors"],
                    row["score"],
                    row["test_owners"],
                )
            for phase in (*PHASES, "total"):
                rss = "peak_rss_mib" if phase == "total" else phase + "_rss_mib"
                print(
                    " | ".join(
                        [phase]
                        + [
                            spread([r[k] for r in v], prec)
                            for k, prec in ((phase + "_s", 4), (rss, 1))
                            for v in variants
                        ]
                    )
                )
    print("Passed:", passed)


if __name__ == "__main__":
    main()
