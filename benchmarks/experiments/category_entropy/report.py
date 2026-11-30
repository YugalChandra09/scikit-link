"""Verify paired outputs and calculate the preregistered effects."""

import json
import sys
from pathlib import Path
from statistics import median


def main() -> None:
    """Print measured phase costs and the frozen decision."""
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    pairs = {(r["case"], r["block"], r["repeat"], r["variant"]): r for r in rows}
    assert len(rows) == 32
    assert len(pairs) == len(rows)
    passed = True
    for case, limit in (("dense", -10), ("sparse", 15), ("small", 15), ("movie", -5)):
        base = [pairs[case, i, j, "base"] for i in (0, 1) for j in (0, 1)]
        cand = [pairs[case, i, j, "candidate"] for i in (0, 1) for j in (0, 1)]
        speed, memory = [], []
        for a, b in zip(base, cand, strict=True):
            assert a["revision"].startswith("e9331e4")
            assert b["revision"].startswith("4b2b3cb")
            for key in (
                "train_digest",
                "test_digest",
                "features_digest",
                "test_features_digest",
                "missing_digest",
                "prediction_digest",
                "score",
            ):
                assert a[key] == b[key], (case, key)
            speed.append(100 * (b["transform_s"] / a["transform_s"] - 1))
            memory.append(b["transform_rss_mib"] - a["transform_rss_mib"])
        passed &= median(speed) <= limit and median(memory) < 8
        print(f"{case}: paired median [range], latency % and RSS MiB:")
        for values in (speed, memory):
            print(f"{median(values):+.2f} [{min(values):+.2f}, {max(values):+.2f}]")
        for phase in ("fit", "transform", "learner", "predict"):
            costs = [
                " → ".join(
                    f"{scale * median(r[phase + suffix] for r in variant):.2f}"
                    for variant in (base, cand)
                )
                for scale, suffix in ((1000, "_s"), (1, "_rss_mib"))
            ]
            print(f"| {case} | {phase} | {costs[0]} | {costs[1]} |")
        print(
            "scores",
            [(r["score"], r.get("reference_rmse")) for r in base if r["repeat"] == 0],
        )
    print("Promotion gate:", passed)


if __name__ == "__main__":
    main()
