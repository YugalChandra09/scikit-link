"""Check the registered comparisons and summarize origin and resource dispersion."""

import json
from pathlib import Path
from statistics import mean, median, pstdev

from benchmarks.experiments.history_offset.observe import ORIGINS


def main() -> None:
    """Apply the gate to full-precision RMSE and match input/output digests."""
    directory = Path(__file__).resolve().parent
    rows = [
        json.loads(s)
        for s in (directory / "observations.jsonl").read_text().splitlines()
    ]
    audits = [
        json.loads(s) for s in (directory / "audits.jsonl").read_text().splitlines()
    ]
    index = {(r["case"], r["origin"], r["method"], r["repeat"]): r for r in rows}
    assert len(index) == len(rows) == 36
    assert len(audits) == 6
    accept = True
    for case, dates in ORIGINS.items():
        all_scores = []
        for date in dates:
            group = [
                index[case, date, m, r]
                for m in ("history", "direct", "residual")
                for r in (0, 1)
            ]
            audit = next(a for a in audits if (a["case"], a["origin"]) == (case, date))
            assert audit["audited_origins"] == 9
            for key in ("train_digest", "test_digest"):
                assert {r[key] for r in group} == {audit[key]}
            assert (
                len({r["feature_digest"] for r in group if "feature_digest" in r}) == 1
            )
            for a, b in zip(group[::2], group[1::2], strict=True):
                assert a["prediction_digest"] == b["prediction_digest"]
                assert a.get("half_digest") == b.get("half_digest")
                assert a["rmse"] == b["rmse"]
                assert a.get("half_rmse") == b.get("half_rmse")
            h, d, r = group[::2]
            scores = (h["rmse"], d["rmse"], d["half_rmse"], r["rmse"], r["half_rmse"])
            all_scores.append(scores)
            accept &= scores[-1] <= 1.03 * min(scores[:2])
            print(
                f"| {case} {date} | {h['train_n']} / {h['test_n']} | "
                + " | ".join(f"{s:.4f}" for s in scores)
                + " |"
            )
        by_method = list(zip(*all_scores, strict=True))
        if case != "ml100k":
            accept &= mean(by_method[-1]) <= 0.99 * min(
                mean(by_method[0]), mean(by_method[1])
            )
        print(
            "Origin mean ± SD:",
            case,
            *(f"{mean(a):.4f} ± {pstdev(a):.4f}" for a in by_method),
        )
    print("Decision:", "pass" if accept else "reject")
    for case in ORIGINS:
        for method in ("history", "direct", "residual"):
            subset = [r for r in rows if r["case"] == case and r["method"] == method]
            features = [1000 * r.get("features_s", 0) for r in subset]
            learner = [1000 * r.get("learner_s", 0) for r in subset]
            pred = [1000 * r["predict_s"] for r in subset]
            fit_rss = [
                max(r.get("features_rss_mib", 0), r.get("learner_rss_mib", 0))
                for r in subset
            ]
            pred_rss = [r["predict_rss_mib"] for r in subset]

            def fmt(series: list[float]) -> str:
                return f"{median(series):.1f} [{min(series):.1f}, {max(series):.1f}]"

            costs = [fmt(a) for a in (features, learner, pred, fit_rss, pred_rss)]
            if method == "history":
                costs[0] = costs[1] = costs[3] = "—"
            print(f"| {case} | {method} | " + " | ".join(costs) + " |")


if __name__ == "__main__":
    main()
