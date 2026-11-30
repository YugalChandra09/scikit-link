"""Count false entity and foreign-key matches across import and lookup revisions."""

import numpy as np
import pandas as pd
import polars as pl

from sklink import Database, config_context
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Probe representable and adjacent IDs in both dataframe backends."""
    base = 2**53
    for backend in ("pandas", "polars"):
        if backend == "pandas":
            parents = pd.DataFrame(
                {"id": pd.Series([base + 1, base + 4], dtype=object), "value": [7, 8]}
            )
            children = pd.DataFrame(
                {"id": [1, 2, 3], "owner": [float(base), float(base + 4), np.nan]}
            )
            query = pd.DataFrame({"id": [float(base), float(base + 4)]})
            stored = pd.DataFrame({"id": pd.Series([base + 1, base + 4], dtype=object)})
        else:
            parents = pl.DataFrame(
                {
                    "id": pl.Series([base + 1, base + 4], dtype=pl.Object),
                    "value": [7, 8],
                }
            )
            children = pl.DataFrame(
                {"id": [1, 2, 3], "owner": [float(base), float(base + 4), None]}
            )
            query = pl.DataFrame({"id": [float(base), float(base + 4)]})
            stored = pl.DataFrame(
                {"id": pl.Series([base + 1, base + 4], dtype=pl.Object)}
            )
        db = Database(
            {"p": parents, "c": children},
            primary_keys={"p": "id", "c": "id"},
            relationships=[("c.owner", "p.id")],
            orphans="ignore",
        )
        with config_context(cache_bytes=0):
            feature = RelationalFeaturizer(
                db,
                entity="p",
                key="id",
                include=["value", "count(c)"],
                handle_unknown_entity="empty",
                passthrough=False,
            ).fit(stored)
            names = feature.get_feature_names_out().tolist()
            found = feature.transform(query)[:, names.index("value")]
            counts = feature.transform(stored)[:, names.index("count(c)")]
        assert found[1] == 8
        assert counts[1] == 1
        print(
            f"{backend}: false entity matches = {int(np.isfinite(found[0]))}, "
            f"misassigned foreign rows = {int(counts[0])}"
        )


if __name__ == "__main__":
    main()
