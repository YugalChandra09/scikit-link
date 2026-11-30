"""Exercise query lifetime, strict cutoffs and rebinding through a public forest."""

import gc
import weakref

import numpy as np
import pandas as pd
import psutil

from sklink import Database, config_context, rebind
from sklink.engine import clear_cache
from sklink.ensemble import RelationalRandomForestRegressor


def main() -> None:
    """Make visible and invisible edits on a second snapshot of the same schema."""
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    ids = np.arange(120)
    values = (ids % 2) * 10.0
    events = pd.DataFrame(dict(id=ids, owner=ids, time=dates[0], reading=values))
    query = pd.DataFrame(dict(owner=ids, cutoff=dates[1]))
    base = Database(
        {"owners": query[["owner"]], "events": events},
        primary_keys={"owners": "owner", "events": "id"},
        relationships=[("events.owner", "owners.owner")],
        time_columns={"events": "time"},
    )
    with config_context(tree_kernels="numpy"):
        model = RelationalRandomForestRegressor(
            base,
            entity="owners",
            key="owner",
            time="cutoff",
            n_estimators=8,
            max_conditions=0,
            max_features=1.0,
            max_depth=3,
            n_jobs=1,
            random_state=19,
        ).fit(query.iloc[:100], values[:100])
        held = query.iloc[100:].copy()
        expected = model.predict(held)
        np.testing.assert_allclose(expected, values[100:])
        later = pd.concat(
            [
                events,
                events.assign(id=ids + 120, time=dates[1], reading=1000.0),
                events.assign(id=ids + 240, time=dates[2], reading=-1000.0),
            ]
        )
        at_cutoff = rebind(
            model, base.with_tables(events=later[later.time <= dates[1]])
        )
        after_cutoff = rebind(
            model, base.with_tables(events=later[later.time != dates[1]])
        )
        hidden = rebind(model, base.with_tables(events=later))
        edited = later.copy()
        edited.loc[edited.time == dates[0], "reading"] = 10.0 - values
        visible = rebind(model, base.with_tables(events=edited))
        for limit in (0, 2**22):
            with config_context(cache_bytes=limit):
                for _ in range(2):
                    np.testing.assert_array_equal(at_cutoff.predict(held), expected)
                    np.testing.assert_array_equal(after_cutoff.predict(held), expected)
                    np.testing.assert_array_equal(hidden.predict(held), expected)
                    np.testing.assert_allclose(visible.predict(held), 10.0 - expected)
                    np.testing.assert_array_equal(model.predict(held), expected)
                query_one = held.iloc[:1].copy()
                ref = weakref.ref(query_one)
                query_one.iloc[0, 0] = held.iloc[1, 0]
                np.testing.assert_array_equal(model.predict(query_one), expected[1:2])
                query_one.iloc[0, 0] = held.iloc[0, 0]
                np.testing.assert_array_equal(model.predict(query_one), expected[:1])
                del query_one
                gc.collect()
                assert ref() is None
        with config_context(cache_bytes=65536):
            clear_cache()
            refs = []
            rss = {}
            process = psutil.Process()
            for i in range(256):
                current = held.assign(cutoff=dates[1] + pd.Timedelta(i, unit="ns"))
                refs.append(weakref.ref(current))
                np.testing.assert_array_equal(model.predict(current), expected)
                del current
                if i + 1 in (32, 128, 256):
                    gc.collect()
                    assert all(ref() is None for ref in refs)
                    rss[i + 1] = process.memory_info().rss / 2**20
            print("RSS (MiB) after 32, 128 and 256 distinct cutoffs:", rss)
    print("Cutoffs, visible edits, alternating snapshots and query release passed")


if __name__ == "__main__":
    main()
