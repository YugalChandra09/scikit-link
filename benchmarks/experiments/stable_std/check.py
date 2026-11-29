"""Verify the preregistered numerical and ordinary-data controls on a replay."""

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any


def check_extremes(rows: list[dict[str, Any]]) -> None:
    """Verify the paired scales experiment, including its original timing bound."""
    index = {(r["case"], r["seed"], r["repeat"], r["variant"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    if (
        len(rows) != 48
        or len(index) != 48
        or seeds not in ([37171, 37172, 37173], [48781, 48782, 48783])
    ):
        raise ValueError(
            "Expected 48 distinct extreme-scale observations at the frozen seeds."
        )
    for case in ("wide", "history", "ordinary", "mixed"):
        ratios = []
        for seed in seeds:
            for repeat in range(2):
                base = index[case, seed, repeat, "base"]
                candidate = index[case, seed, repeat, "candidate"]
                if case in {"ordinary", "mixed"}:
                    assert candidate["outside_tolerance"] == 0
                    assert candidate["checked"] == base["checked"] == 4352
                    assert candidate["ordinary_digest"] == base["ordinary_digest"]
                    if case == "ordinary":
                        assert candidate["features_digest"] == base["features_digest"]
                else:
                    for key in (
                        "train_digest",
                        "test_digest",
                        "train_features_digest",
                        "prediction_digest",
                        "score",
                    ):
                        assert candidate[key] == base[key]
                    phases = ("features_s", "learner_s", "predict_s")
                    ratios.append(
                        sum(candidate[k] for k in phases) / sum(base[k] for k in phases)
                    )
        if ratios:
            assert median(ratios) <= 1.15, (
                f"{case}: {median(ratios):.4f} times baseline runtime"
            )
    print("All 48 extreme-scale records satisfy the numerical and runtime checks.")


def main() -> None:
    """Check each paired split, offset-invariance condition and ordinary control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--extreme-scales", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.observations.read_text().splitlines()]
    if args.extreme_scales:
        check_extremes(rows)
        return
    index = {
        (r["case"], r.get("origin"), r["seed"], r["repeat"], r["variant"]): r
        for r in rows
    }
    if len(rows) != 72 or len(index) != len(rows):
        raise ValueError("Expected 72 distinct benchmark observations.")
    for case in ("classification", "regression", "wide", "history"):
        time_ratios = []
        for seed in (14651, 14652, 14653):
            for repeat in range(2):
                for origin in (
                    ("zero", "large")
                    if case in {"classification", "regression"}
                    else (None,)
                ):
                    base = index[case, origin, seed, repeat, "base"]
                    candidate = index[case, origin, seed, repeat, "candidate"]
                    for key in ("train_digest", "test_digest"):
                        assert candidate[key] == base[key]
                    if origin is not None:
                        assert (
                            candidate["outside_tolerance"]
                            == candidate["constant_std"]
                            == 0
                        )
                        zero = index[case, "zero", seed, repeat, "candidate"]
                        for key in ("features_digest", "prediction_digest", "score"):
                            assert candidate[key] == zero[key]
                    else:
                        loss = (candidate["score"] - base["score"]) / base["score"]
                        assert (loss if case == "history" else -loss) <= 0.01
                        phases = ("features_s", "learner_s", "predict_s")
                        time_ratios.append(
                            sum(candidate[k] for k in phases)
                            / sum(base[k] for k in phases)
                        )
        if time_ratios:
            assert median(time_ratios) <= 1.15, (
                f"{case}: {median(time_ratios):.3f} times baseline runtime"
            )
    print("All 72 paired-run records satisfy the numerical and ordinary-data checks.")


if __name__ == "__main__":
    main()
