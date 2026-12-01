"""Verify paired public features and predictions and evaluate the frozen gates."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from statistics import median


def span(v: Iterable[float], factor: float = 1) -> str:
    """Report a median and the observed range in the requested units."""
    values = [x * factor for x in v]
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def main() -> None:
    """Check observation coverage, output parity and promotion thresholds."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "records",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("observations.jsonl"),
    )
    rows = [json.loads(s) for s in p.parse_args().records.read_text().splitlines()]
    base = "56e25a401da21c17923eee39b9c631f5aae10f4e"
    (candidate,) = {r["revision"] for r in rows} - {base}
    index = {
        (r["case"], r["backend"], r["n"], r["seed"], r["revision"]): r for r in rows
    }
    assert len(index) == len(rows) == 48
    passed = True
    for case in ("har", "bike"):
        for backend in ("pandas", "polars"):
            for size in (32, 16384):
                pairs = [
                    (
                        index[case, backend, size, seed, base],
                        index[case, backend, size, seed, candidate],
                    )
                    for seed in (6197, 8221, 9349)
                ]
                for a, b in pairs:
                    other = index[
                        case,
                        "polars" if backend == "pandas" else "pandas",
                        size,
                        b["seed"],
                        candidate,
                    ]
                    for key in (
                        "order",
                        "features",
                        "names",
                        "prediction",
                        "score",
                        "n_train",
                        "n_test",
                    ):
                        assert a[key] == b[key] == other[key], (
                            case,
                            backend,
                            size,
                            key,
                        )
                    if case == "bike":
                        assert a["deleted_events"] == b["deleted_events"] > 0
                print(case, backend, size)
                for key in (
                    "fit_s",
                    "cold_s",
                    "predict_s",
                    "fit_rss_mib",
                    "predict_rss_mib",
                ):
                    factor = 1000 if key.endswith("_s") else 1
                    absolute = median(b[key] - a[key] for a, b in pairs)
                    relative = median(b[key] / a[key] - 1 for a, b in pairs)
                    print(
                        key,
                        span((a[key] for a, b in pairs), factor),
                        "to",
                        span((b[key] for a, b in pairs), factor),
                        "paired",
                        round(absolute * factor, 2),
                        round(100 * relative, 2),
                        "%",
                    )
                    if (
                        key in ("fit_s", "predict_s")
                        and absolute > 0.001
                        and relative > 0.12
                    ):
                        passed = False
                    if key.endswith("_rss_mib") and absolute > 16:
                        passed = False
                if case == "har" and size == 16384:
                    gain = median(
                        a["predict_rss_mib"] - b["predict_rss_mib"] for a, b in pairs
                    )
                    speed = median(
                        1 - b["predict_s"] / a["predict_s"] for a, b in pairs
                    )
                    passed &= gain >= 20 or speed >= 0.15
    print("Promotion gates passed:", passed)


if __name__ == "__main__":
    main()
