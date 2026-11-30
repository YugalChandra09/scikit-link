"""Check exact parity, report paired costs and apply the registered decision."""

import json
import sys
from pathlib import Path
from statistics import median

PHASES = ("build", "fit", "predict")


def spread(values: list[float], decimals: int) -> str:
    """Median and full observed range."""
    lo, mid, hi = (
        f"{x:.{decimals}f}" for x in (min(values), median(values), max(values))
    )
    return f"{mid} [{lo}, {hi}]"


def main() -> None:
    """Validate each repeat against its counterpart before reporting speedups."""
    path = Path(sys.argv[1])
    baseline = sys.argv[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    revisions = {r["revision"] for r in rows}
    assert len(rows) == 24
    assert len(revisions) == 2
    assert baseline in revisions
    passed = True
    for case in ("movies", "bank", "small"):
        records = [r for r in rows if r["case"] == case]
        for field in (
            "events",
            "owners",
            "split",
            "names",
            "train_features",
            "test_features",
            "prediction",
            "rmse",
        ):
            assert len({json.dumps(r[field]) for r in records}) == 1, (case, field)
        a, b = (
            sorted(
                (r for r in records if (r["revision"] == baseline) == is_base),
                key=lambda r: r["repeat"],
            )
            for is_base in (True, False)
        )
        assert [r["repeat"] for r in a] == [r["repeat"] for r in b] == list(range(4))
        for r in records:
            r["total_s"] = sum(r[p + "_s"] for p in PHASES)
            r["peak_rss_mib"] = max(r[p + "_rss_mib"] for p in PHASES)
        print(
            f"\n{case}: {a[0]['events']} events, {a[0]['owners']} owners, "
            f"RMSE {a[0]['rmse']:.8g}"
        )
        for phase in ("build", "fit", "predict", "total"):
            rss_key = "peak_rss_mib" if phase == "total" else phase + "_rss_mib"
            print(
                " | ".join(
                    [phase]
                    + [
                        spread([r[k] for r in variant], decimals)
                        for k, decimals in ((phase + "_s", 4), (rss_key, 1))
                        for variant in (a, b)
                    ]
                )
            )
        pairs = list(zip(a, b, strict=True))
        build_gain = median(1 - y["build_s"] / x["build_s"] for x, y in pairs)
        total_ratio = median(y["total_s"] / x["total_s"] for x, y in pairs)
        rss_ratio = median(y["peak_rss_mib"] / x["peak_rss_mib"] for x, y in pairs)
        passed &= total_ratio <= 1.1 and (
            case == "small" or (build_gain >= 0.10 and rss_ratio <= 1.03)
        )
        print(
            f"Build latency reduction {build_gain:.2%}, total ratio {total_ratio:.4f}, "
            f"peak RSS ratio {rss_ratio:.4f}"
        )
    print("Passed:", passed)


if __name__ == "__main__":
    main()
