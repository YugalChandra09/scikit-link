"""Benchmark-only timing representations for return prediction."""

import numpy as np
import pandas as pd

DAY = 86400
WINDOWS = ("", "|7d", "|28d", "|56d")


def columns(frame: pd.DataFrame, variant: str) -> np.ndarray:
    """Convert absolute times to ages and optionally include one support-matched feature."""
    values = []
    origin = frame["origin_seconds"].to_numpy()
    for window in WINDOWS:
        count = frame[f"count(events{window})"].to_numpy()
        first = (origin - frame[f"min(events.seconds{window})"].to_numpy()) / DAY
        last = (origin - frame[f"max(events.seconds{window})"].to_numpy()) / DAY
        values.extend((count, first, last))
    if variant != "raw":
        count, first, last = values[-3:]
        valid = (count >= 2) & (first > last)
        added = np.full(len(frame), np.nan)
        if variant == "support":
            added[valid] = last[valid]
        elif variant == "cadence":
            added[valid] = (
                last[valid] * (count[valid] - 1) / (first[valid] - last[valid])
            )
        else:
            raise ValueError(f"Unknown feature variant {variant}")
        values.append(added)
    return np.column_stack(values)
