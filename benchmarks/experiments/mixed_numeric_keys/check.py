"""Compare mixed-key histories with a Python oracle and a physical cutoff."""

import numpy as np
import pandas as pd

from sklink import Database, config_context
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Check both lookup directions at several signed magnitudes."""
    rng = np.random.default_rng(49021)
    epoch = pd.Timestamp("2020-01-01")
    cutoff = epoch + pd.Timedelta(2, "ns")
    for sign in (-1, 1):
        for exponent in (10, 52, 53, 58, 62):
            integer = np.sort(
                sign * (2**exponent + rng.choice(4096, 200, replace=False))
            )
            floating = np.unique(integer.astype(float))
            for keys, probes in ((integer, floating), (floating, integer)):
                probes = np.repeat(probes, 4)
                offsets = np.tile(np.arange(4), len(probes) // 4)
                events = pd.DataFrame(
                    {
                        "id": np.arange(len(probes)),
                        "owner": probes,
                        "time": epoch + pd.to_timedelta(offsets, unit="ns"),
                    }
                )
                query = pd.DataFrame({"key": keys, "cutoff": cutoff}).sample(
                    frac=1, random_state=630
                )
                counts: dict[int | float, int] = {}
                for value in events.loc[events.time < cutoff, "owner"].tolist():
                    counts[value] = counts.get(value, 0) + 1
                expected = [counts.get(key, 0) for key in query.key.tolist()]
                for children in (events, events.loc[events.time < cutoff]):
                    db = Database(
                        {"p": {"key": keys}, "events": children},
                        primary_keys={"p": "key", "events": "id"},
                        relationships=[("events.owner", "p.key")],
                        time_columns={"events": "time"},
                        orphans="ignore",
                    )
                    feature = RelationalFeaturizer(
                        db,
                        entity="p",
                        key="key",
                        time="cutoff",
                        include=["count(events)"],
                        passthrough=False,
                    )
                    with config_context(cache_bytes=0):
                        result = feature.fit_transform(query)[:, 0]
                        np.testing.assert_array_equal(result, expected)
                        np.testing.assert_array_equal(
                            feature.transform(query.iloc[:1])[:, 0], expected[:1]
                        )
    print("Exact foreign-key, strict temporal cutoff and batch checks passed")


if __name__ == "__main__":
    main()
