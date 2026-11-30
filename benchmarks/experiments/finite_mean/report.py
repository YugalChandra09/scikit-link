"""Verify the numerical oracle and paired ordinary-workload controls."""

import json
import sys
from pathlib import Path
from statistics import median


def main() -> None:
    """Print medians across four matched process pairs per workload."""
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    assert len(rows) == 40
    index = {
        (r["workload"], r["block"], r["repeat"], r["implementation"]): r for r in rows
    }
    assert len(index) == len(rows)
    for case in ("ordinary", "mixed", "extreme", "wide", "movielens"):
        phases = (
            ("features", "learner", "predict")
            if case in ("wide", "movielens")
            else ("fit", "transform")
        )
        base = [index[case, b, r, "base"] for b in (0, 1) for r in (0, 1)]
        candidate = [index[case, b, r, "candidate"] for b in (0, 1) for r in (0, 1)]
        ratios = []
        for a, b in zip(base, candidate, strict=True):
            if case == "movielens":
                assert a["tree"].startswith("f30773e")
                assert b["tree"].startswith("bd8820c")
            else:
                assert a["revision"].startswith("e9331e4")
                assert b["revision"].startswith("c73e47b")
            if "transform" in phases:
                assert a["ordinary_digest"] == b["ordinary_digest"]
                assert b["exact_failures"] == 0
                assert b["nonfinite"] == 0
                assert a["nonfinite"] == a["extreme_groups"]
                ratios.append(b["transform_s"] / a["transform_s"])
            else:
                for key in (
                    "train_digest",
                    "test_digest",
                    "score",
                    "prediction_digest",
                    "features_digest"
                    if case == "movielens"
                    else "train_features_digest",
                ):
                    assert a[key] == b[key]
                ratios.append(
                    sum(b[p + "_s"] for p in phases) / sum(a[p + "_s"] for p in phases)
                )
        changes = [100 * (r - 1) for r in ratios]
        print(
            f"{case} paired time %, median [range]: {median(changes):+.2f} "
            f"[{min(changes):+.2f}, {max(changes):+.2f}]"
        )
        if case in ("ordinary", "wide", "movielens"):
            print("Ordinary workload time gate:", median(ratios) <= 1.15)
        for p in phases:
            values = [
                median(r[p + k] for r in sample) * scale
                for k, scale in (("_s", 1000), ("_rss_mib", 1))
                for sample in (base, candidate)
            ]
            print(
                f"| {case} | {p} | {values[0]:.2f} → {values[1]:.2f} | "
                f"{values[2]:.2f} → {values[3]:.2f} |"
            )
        if "score" in base[0]:
            print("Scores:", [r["score"] for r in base if r["repeat"] == 0])


if __name__ == "__main__":
    main()
