"""Verify the preregistered numerical and ordinary-data controls on a replay."""

import argparse
import json
from pathlib import Path
from statistics import median


def main() -> None:
    """Check each paired split, offset-invariance condition and ordinary control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.observations.read_text().splitlines()]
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
