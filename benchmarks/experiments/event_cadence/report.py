"""Check all raw pairs and report the frozen family-level decisions."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def span(values: list[float]) -> str:
    """Format the median and observed range of a resource measurement."""
    return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def main() -> None:
    """Check coverage, equivalence across repeats and the prespecified thresholds."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "observations",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("observations.jsonl"),
    )
    rows = [json.loads(s) for s in p.parse_args().observations.read_text().splitlines()]
    idx = {(r["case"], r["origin"], r["method"], r["repeat"]): r for r in rows}
    assert len(idx) == len(rows) == 60
    passed = True
    for case in ("retail", "messages"):
        dates = sorted({r["origin"] for r in rows if r["case"] == case})
        assert len(dates) == 2
        for date in dates:
            audit = idx[case, date, "audit", 2]
            assert audit["checked_cutoffs"] == 9
            assert audit["removed"] > 0
            print(
                case,
                date,
                "train/test",
                audit["n_train"],
                audit["n"],
                "prevalence",
                round(audit["prevalence"], 5),
                "deleted",
                audit["removed"],
            )
            for method in (
                "rate",
                "hist-raw",
                "hist-support",
                "hist-cadence",
                "lgbm-raw",
                "lgbm-support",
                "lgbm-cadence",
            ):
                a, b = (idx[case, date, method, i] for i in (0, 1))
                for key in (
                    "train_digest",
                    "train_labels",
                    "test_digest",
                    "test_labels",
                ):
                    assert a[key] == b[key] == audit[key]
                for key in ("prediction", "ap", "brier"):
                    assert a[key] == b[key]
                print(method, "AP", round(a["ap"], 6), "Brier", round(a["brier"], 6))
            passed &= (
                idx[case, date, "hist-cadence", 0]["ap"]
                >= idx[case, date, "hist-raw", 0]["ap"] - 0.005
            )
        for model in ("hist", "lgbm"):
            method = f"{model}-cadence"
            for comp in ("raw", "support"):
                for metric in ("ap", "brier"):
                    delta = mean(
                        idx[case, d, method, 0][metric]
                        - idx[case, d, f"{model}-{comp}", 0][metric]
                        for d in dates
                    )
                    print(case, method, "minus", comp, metric, round(delta, 6))
                    if metric == "ap" and comp == "raw":
                        passed &= delta >= 0.005 if model == "hist" else delta > 0
                    if model == "hist" and comp == "support" and metric == "ap":
                        passed &= delta > 0
                    if model == "hist" and comp == "raw" and metric == "brier":
                        passed &= delta <= 0.002
        cost = {}
        for method in sorted(
            {r["method"] for r in rows if r["case"] == case and r["method"] != "audit"}
        ):
            rr = [idx[case, d, method, i] for d in dates for i in (0, 1)]
            fits = [r["fit_s"] for r in rr]
            preds = [r["predict_s"] for r in rr]
            rss = [max(r["fit_rss_mib"], r["predict_rss_mib"]) for r in rr]
            cost[method] = (
                median(f + p for f, p in zip(fits, preds, strict=True)),
                median(rss),
            )
            print(
                case,
                method,
                "fit s",
                span(fits),
                "predict s",
                span(preds),
                "peak RSS MiB",
                span(rss),
            )
        t, mem = cost["hist-cadence"]
        t0, m0 = cost["hist-raw"]
        print("time and RSS ratios", round(t / t0, 3), round(mem / m0, 3))
        passed &= t / t0 <= 1.25 and mem / m0 <= 1.15
    print("Promotion gates passed:", passed)


if __name__ == "__main__":
    main()
