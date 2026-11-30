"""Check paired digests, memory and time against the frozen protocol."""

import argparse
import json
from pathlib import Path
from statistics import median


def main() -> None:
    """Check six pairs per family and report the range of timing changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.observations.read_text().splitlines()]
    index = {(r["case"], r["seed"], r["repeat"], r["variant"]): r for r in rows}
    if len(rows) != 36 or len(index) != 36:
        raise ValueError("Expected 36 distinct observations.")
    for case in ("digits", "static", "temporal"):
        saved = []
        ratios = []
        for seed in (61701, 61702, 61703):
            for repeat in range(2):
                base = index[case, seed, repeat, "base"]
                candidate = index[case, seed, repeat, "candidate"]
                for key in (
                    "train_digest",
                    "test_digest",
                    "prediction_digest",
                    "score",
                    "n_test",
                    "n_query",
                ):
                    assert candidate[key] == base[key]
                assert candidate.get("classes") == base.get("classes")
                saved.append(base["predict_rss_mib"] - candidate["predict_rss_mib"])
                ratios.append(candidate["predict_s"] / base["predict_s"])
        if case == "digits":
            assert median(saved) >= 64, f"Only {median(saved):.2f} MiB saved."
        print(
            f"{case}: {median(saved):+.2f} MiB saved, "
            f"median time ratio {median(ratios):.4f}, "
            f"range {min(ratios):.4f} to {max(ratios):.4f}"
        )
        assert median(ratios) <= 1.15, f"{case} exceeds the 15% timing bound."


if __name__ == "__main__":
    main()
