"""Audit parity and apply the prospective acceptance rule to completed runs."""

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any


def effect(vals: Sequence[float]) -> str:
    """Median and complete paired range."""
    return f"{median(vals):+.2f} [{min(vals):+.2f}, {max(vals):+.2f}]"


def main() -> None:
    """Print base/candidate medians, paired effects and the frozen decision."""
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    assert len(rows) == 16
    passing = True
    for case in ("synthetic", "pkdd"):
        observations: dict[tuple[int, int, str], dict[str, Any]] = {
            (r["index"], r["repeat"], r["variant"]): r
            for r in rows
            if r["case"] == case
        }
        assert len(observations) == 8
        base = [observations[i, r, "base"] for i in (1, 2) for r in (0, 1)]
        cand = [observations[i, r, "candidate"] for i in (1, 2) for r in (0, 1)]
        for a, b in zip(base, cand, strict=True):
            assert a["revision"].startswith("e9331e4")
            assert b["revision"].startswith("aa7c14c")
            for field in (
                "train_digest",
                "test_digest",
                "prediction_digest",
                "leaves_digest",
                "rmse",
                "auc",
                "ap",
            ):
                assert a.get(field) == b.get(field)
        for j in range(4):
            m = [a["conditions"][j] for a in base]
            n = [b["conditions"][j] for b in cand]
            diffs = []
            rss = []
            for a, b in zip(m, n, strict=True):
                assert (a["size"], a["cache_bytes"]) == (b["size"], b["cache_bytes"])
                diffs.append(100 * (b["latency_ms"] / a["latency_ms"] - 1))
                rss.append(b["predict_rss_mib"] - a["predict_rss_mib"])
            passing &= median(diffs) <= (-5 if j == 0 else 10) and median(rss) <= 4
            cost = " | ".join(
                f"{median(r[field] for r in m):.3f} → {median(r[field] for r in n):.3f}"
                for field in ("latency_ms", "predict_rss_mib")
            )
            growth = [r["rss_60_mib"] - r["rss_10_mib"] for r in n]
            print(
                f"| {case} | {('full', 'one')[j // 2]} | {('on', 'off')[j % 2]} | "
                f"{cost} | {effect(diffs)} | {effect(rss)} | "
                f"{min(growth):.2f}…{max(growth):.2f} |"
            )
    print("Frozen rule passed:", passing)


if __name__ == "__main__":
    main()
