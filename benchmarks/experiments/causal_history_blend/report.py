"""Verify paired forecast observations and reproduce all threshold decisions."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


def summary(values: list[float]) -> str:
    """Format the median and observed range."""
    return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def main() -> None:
    """Check repeat parity, calculate paired quality changes and summarize resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "observations",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("observations.jsonl"),
    )
    path = parser.parse_args().observations
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    index = {(r["case"], r["origin"], r["method"], r["repeat"]): r for r in rows}
    assert len(index) == len(rows) == 36
    passed = True
    for case in ("ett", "metro"):
        dates = sorted({r["origin"] for r in rows if r["case"] == case})
        assert len(dates) == 2
        scores = []
        times: dict[str, list[float]] = {}
        rss: dict[str, list[float]] = {}
        for date in dates:
            audit = index[case, date, "audit", 2]
            assert audit["removed"] > 0
            assert audit["cutoffs_checked"] == 12
            by_method = {}
            for method in ("history", "native", "lgbm", "blend"):
                a, b = (index[case, date, method, i] for i in (0, 1))
                for key in ("n", "test_digest", "target_digest"):
                    assert a[key] == b[key] == audit[key]
                for key in ("digest", "rmse", "stages", "alpha"):
                    assert a.get(key) == b.get(key)
                by_method[method] = a
                for r in (a, b):
                    times.setdefault(method, []).append(
                        r.get("fit_s", 0) + r["predict_s"]
                    )
                    rss.setdefault(method, []).append(
                        max(r.get("fit_rss_mib", 0), r["predict_rss_mib"])
                    )
            assert (
                by_method["native"]["digest"]["native"]
                == by_method["blend"]["digest"]["native"]
            )
            score = {k: v for r in by_method.values() for k, v in r["rmse"].items()}
            scores.append(score)
            best = min(v for k, v in score.items() if k != "blend")
            loss = score["blend"] / best - 1
            passed &= loss <= 0.03
            print(
                case,
                date,
                audit["n"],
                "alpha",
                round(by_method["blend"]["alpha"], 4),
                "native/LGB stages",
                by_method["native"]["stages"],
                by_method["lgbm"]["stages"],
                "removed",
                audit["removed"],
                "at cutoff",
                audit["at_cutoff"],
                "RMSE",
                {k: round(v, 4) for k, v in score.items()},
                "relative to best",
                round(100 * loss, 2),
            )
        avg = {k: mean(s[k] for s in scores) for k in scores[0]}
        for method in ("history", "lgbm", "native"):
            change = avg["blend"] / avg[method] - 1
            passed &= change <= -0.01
            print(
                case,
                "mean RMSE",
                method,
                avg[method],
                "blend",
                avg["blend"],
                "change %",
                round(100 * change, 2),
            )
        for method in times:
            rr: list[dict[str, Any]] = [
                r for r in rows if r["case"] == case and r["method"] == method
            ]
            print(
                case,
                method,
                "fit(s)",
                summary([r.get("fit_s", 0.0) for r in rr]),
                "predict(s)",
                summary([r["predict_s"] for r in rr]),
                "peak RSS(MiB)",
                summary(rss[method]),
            )
        time_ratio = median(times["blend"]) / median(times["native"])
        rss_ratio = median(rss["blend"]) / median(rss["native"])
        passed &= time_ratio <= 1.25 and rss_ratio <= 1.15
        print(
            case, "time ratio", round(time_ratio, 3), "RSS ratio", round(rss_ratio, 3)
        )
    print("Promotion gates passed:", passed)


if __name__ == "__main__":
    main()
