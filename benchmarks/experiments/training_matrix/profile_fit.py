"""Profile training preparation separately from a whole public forest fit."""

import cProfile
import json
import pstats
import tracemalloc

import numpy as np

import sklink
from sklink.ensemble import RelationalRandomForestRegressor
from sklink.tree._data import _distinct_samples  # noqa: PLC2701


def main() -> None:
    """Measure a development input in a fresh process with the NumPy backend."""
    rng = np.random.default_rng(445)
    features = rng.normal(size=(4096, 512))
    target = features[:, 0] + rng.normal(size=len(features))
    tracemalloc.start()
    _distinct_samples(features, None, None)
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    model = RelationalRandomForestRegressor(
        n_estimators=8, max_depth=4, max_features=24, n_jobs=1, random_state=445
    )
    with sklink.config_context(tree_kernels="numpy"), cProfile.Profile() as profiler:
        model.fit(features, target)
    stats = pstats.Stats(profiler).get_stats_profile()
    print(
        json.dumps(
            {
                "distinct_traced_mib": peak,
                "fit_s": stats.total_tt,
                "prepare_s": stats.func_profiles["build_training_data"].cumtime,
                "distinct_s": stats.func_profiles["_distinct_samples"].cumtime,
            }
        )
    )


if __name__ == "__main__":
    main()
