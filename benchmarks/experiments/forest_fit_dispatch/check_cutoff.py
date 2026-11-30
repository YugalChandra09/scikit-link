"""Check the Bike fit after physically removing unavailable events."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.experiments.forest_fit_dispatch.observe import bike
from sklink import config_context, rebind
from sklink.ensemble import RelationalRandomForestRegressor
from sklink.inspection import export_text


def main() -> None:
    """Refit and rebind after truncating events at their prediction cutoffs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    X, y, train, test, options = bike(args.archive)
    db = options["database"]
    hours = db.table("hours", output="pandas")
    cutoffs = hours["day"].map(X.set_index("day")["cutoff"])
    visible = hours["closed"] < cutoffs
    assert (hours["closed"] == cutoffs).any()
    assert (hours["closed"] > cutoffs).any()
    trimmed = db.with_tables(hours=hours.loc[visible])
    options.update(n_estimators=32, max_depth=2, n_jobs=1, random_state=4169)
    with config_context(tree_kernels="numpy"):
        full = RelationalRandomForestRegressor(**options).fit(X.iloc[train], y[train])
        short = RelationalRandomForestRegressor(**{**options, "database": trimmed}).fit(
            X.iloc[train], y[train]
        )
        original = full.predict(X.iloc[test])
        np.testing.assert_array_equal(
            original, rebind(full, trimmed).predict(X.iloc[test])
        )
        np.testing.assert_array_equal(original, short.predict(X.iloc[test]))
        assert [export_text(t) for t in full.estimators_] == [
            export_text(t) for t in short.estimators_
        ]
    print(f"Removed {sum(~visible)} rows, identical trees and {len(test)} predictions.")


if __name__ == "__main__":
    main()
