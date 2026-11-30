"""Audit nulls, temporal visibility and persisted public estimators across revisions."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.tree import DecisionTreeRegressor

from sklink import Database, config_context
from sklink.exceptions import SchemaError
from sklink.feature_extraction import RelationalFeaturizer


def fitted(
    *, large: bool, truncate: bool, polars: bool
) -> tuple[Pipeline, pd.DataFrame | pl.DataFrame]:
    """Fit a pipeline with nullable composite foreign keys and simultaneous events."""
    base = 2**53 if large else 0
    parent = np.array([base + 1, base + 2, base + 3])
    owners = [
        int(parent[0]),
        int(parent[1]),
        None,
        int(parent[2]),
        int(parent[0]),
        int(parent[1]),
    ]
    times = np.datetime64("2001-01-01", "ns") + np.array(
        [0, 1, 0, 1, 2, 3]
    ) * np.timedelta64(1, "ns")
    cutoff = np.datetime64("2001-01-01", "ns") + np.timedelta64(2, "ns")
    indices = np.arange(4 if truncate else 6)
    if polars:
        p = pl.DataFrame({"id": parent, "site": [1] * 3})
        e = pl.DataFrame(
            {
                "k": indices,
                "site": np.ones(len(indices), dtype=int),
                "time": times[indices],
                "owner": pl.Series(owners[: len(indices)], dtype=pl.Object),
            }
        )
        x = p.with_columns(pl.Series("cutoff", np.full(3, cutoff)))
    else:
        p = pd.DataFrame({"id": parent, "site": [1] * 3})
        e = pd.DataFrame(
            {
                "k": indices,
                "site": 1,
                "time": times[indices],
                "owner": pd.Series(owners[: len(indices)], dtype=object),
            }
        )
        x = p.assign(cutoff=cutoff)
    db = Database(
        {"p": p, "events": e},
        primary_keys={"p": ["site", "id"], "events": "k"},
        relationships=[(["events.site", "events.owner"], ["p.site", "p.id"])],
        time_columns={"events": "time"},
    )
    feature = RelationalFeaturizer(
        db,
        entity="p",
        key=["site", "id"],
        time="cutoff",
        include=["count(events)"],
        passthrough=False,
    )
    model = make_pipeline(feature, DecisionTreeRegressor(random_state=1277))
    return clone(model).fit(x, [1.0, 2.0, 3.0]), x


def main() -> None:
    """Write on main, then load the locally generated fixture on the candidate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["save", "verify"])
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    with config_context(cache_bytes=0):
        if args.mode == "save":
            model, x = fitted(large=False, truncate=False, polars=False)
            with args.fixture.open("xb") as stream:
                pickle.dump((model, x, model.predict(x), model[0].transform(x)), stream)
            return
        with args.fixture.open("rb") as stream:
            model, x, pred, features = pickle.load(stream)
        np.testing.assert_array_equal(model.predict(x), pred)
        np.testing.assert_array_equal(model[0].transform(x), features)
        for backend in (False, True):
            for truncate in (False, True):
                model, x = fitted(large=True, truncate=truncate, polars=backend)
                np.testing.assert_array_equal(model[0].transform(x)[:, 0], [1, 1, 1])
                np.testing.assert_array_equal(model[0].transform(x[:1])[:, 0], [1])
        for col in (
            pd.Series([None, 2**64 - 1], dtype="UInt64"),
            pl.Series("bad", [None, 2**64 - 1], dtype=pl.UInt64),
        ):
            table = (
                pd.DataFrame({"bad": col})
                if isinstance(col, pd.Series)
                else col.to_frame()
            )
            try:
                Database({"p": table}, primary_keys={"p": "bad"}, validate="none")
            except SchemaError as exc:
                message = str(exc)
            else:
                raise AssertionError("Accepted an unrepresentable present UInt64 key")
            assert "bad" in message
            assert str(2**64 - 1) not in message
        col = np.ma.array([2**64 - 1, 7], dtype=np.uint64, mask=[True, False])
        db = Database(
            {"p": {"id": [0, 1], "ref": col}},
            primary_keys={"p": "id"},
            column_types={"p": {"ref": "id"}},
        )
        assert db.table("p", output="numpy")["ref"].tolist() == [None, 7]
    print("Persistence, composite keys, overflow and cutoff checks passed")


if __name__ == "__main__":
    main()
