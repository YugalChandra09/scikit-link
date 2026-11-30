"""Profile a fixed development pipeline independently of the reserved workloads."""

import cProfile
import pstats
from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def profile(phase: str, operation: Callable[[], object]) -> None:
    """Show elapsed time and the 13 functions with the greatest internal time."""
    profiler = cProfile.Profile()
    start = perf_counter()
    profiler.runcall(operation)
    print(phase, perf_counter() - start)
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(13)


def main() -> None:
    """Fit on 4,096 samples and profile predictions for all 24,000 queries."""
    rng = np.random.default_rng(137)
    values = rng.normal(size=(24000, 64))
    X = pd.DataFrame(values, columns=[f"v{j}" for j in range(values.shape[1])])
    X["id"] = np.arange(len(X)) % 1500
    events = pd.DataFrame(
        {
            "row": np.arange(12000),
            "owner": np.arange(12000) % 1500,
            "reading": rng.normal(size=12000),
        }
    )
    db = Database(
        {"owners": {"id": np.arange(1500)}, "events": events},
        primary_keys={"owners": "id", "events": "row"},
        relationships=[("events.owner", "owners.id")],
    )
    pipe = make_pipeline(
        RelationalFeaturizer(
            db,
            entity="owners",
            key="id",
            include=["mean(events.reading)", "count(events)"],
        ),
        DecisionTreeRegressor(max_depth=2, random_state=1),
    )
    profile("fit", lambda: pipe.fit(X.iloc[:4096], values[:4096, 0]))
    profile("predict", lambda: pipe.predict(X))


if __name__ == "__main__":
    main()
