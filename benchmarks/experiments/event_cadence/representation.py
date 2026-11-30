"""Benchmark-only timing representations for return prediction."""

import numpy as np
import pandas as pd

DAY = 86400
WINDOWS = ("", "|7d", "|28d", "|56d")


def columns(frame: pd.DataFrame, variant: str) -> np.ndarray:
    """Convert timestamps to raw ages and the selected extra feature."""
    values: list[np.ndarray] = []
    origin = frame["origin_seconds"].to_numpy()
    for window in WINDOWS:
        count = frame[f"count(events{window})"].to_numpy()
        first = (origin - frame[f"min(events.seconds{window})"].to_numpy()) / DAY
        last = (origin - frame[f"max(events.seconds{window})"].to_numpy()) / DAY
        values.extend((count, first, last))
    if variant != "raw":
        count = frame["count(events|56d)"].to_numpy()
        latest = frame["max(events.seconds|56d)"].to_numpy()
        span = latest - frame["min(events.seconds|56d)"].to_numpy()
        valid = (count >= 2) & (span > 0)
        age = origin[valid] - latest[valid]
        added = np.full(len(frame), np.nan)
        if variant == "support":
            added[valid] = age / DAY
        elif variant == "cadence":
            # Subtract timestamps in seconds before converting any interval to days.
            added[valid] = age * (count[valid] - 1) / span[valid]
        else:
            raise ValueError(f"Unknown feature variant {variant}")
        values.append(added)
    return np.column_stack(values)
