"""Verify split and prediction consistency and apply the registered quality gate."""

import json
import sys
from pathlib import Path
from statistics import median

from benchmarks.experiments.successive_change.observe import METHODS


def main() -> None:
    """Report the held-out quality once per split and both paired cost ratios."""
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    assert len(rows) == 20
    advance = True
    for dataset in ("FordA", "ECG5000"):
        data = [r for r in rows if r["dataset"] == dataset]
        assert len({r["train_digest"] for r in data}) == 1
        assert len({r["test_digest"] for r in data}) == 1
        scores = {}
        times = {}
        for method in METHODS:
            records = sorted(
                (r for r in data if r["method"] == method), key=lambda r: r["repeat"]
            )
            a, b = records
            assert (a["repeat"], b["repeat"]) == (0, 1)
            assert a["prediction_digest"] == b["prediction_digest"]
            assert a["support"] == b["support"]
            scores[method] = a["balanced_accuracy"]
            times[method] = [
                sum(r[k + "_s"] for k in ("features", "learner", "predict"))
                for r in records
            ]
            cells = [
                f"{dataset} | {method}",
                f"{a['balanced_accuracy']:.5f}",
                f"{a['macro_f1']:.5f}",
            ]
            for k in ("features", "learner", "predict"):
                wall = median(r[k + "_s"] for r in records)
                rss = median(r[k + "_rss_mib"] for r in records)
                cells.append(f"{wall:.4f} / {rss:.2f}")
            print("| " + " | ".join(cells) + " |")
        gain = scores["successive_change"] - scores["base"]
        ablation = scores["successive_change"] - scores["absolute_deviation"]
        ratios = [
            c / b
            for c, b in zip(times["successive_change"], times["base"], strict=True)
        ]
        advance &= gain >= 0.01 and ablation > 0 and median(ratios) <= 1.35
        print(
            f"{dataset} change {100 * gain:+.3f} pp, "
            f"ablation {100 * ablation:+.3f} pp, "
            f"time ratios {ratios}"
        )
    print("Advance to library:", advance)


if __name__ == "__main__":
    main()
