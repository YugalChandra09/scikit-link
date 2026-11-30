"""Audit the candidate on visible, tied, missing and shuffled event times."""

from collections import defaultdict
from itertools import pairwise
from statistics import mean

import numpy as np
import pandas as pd
from sklearn.base import clone

from benchmarks.experiments.successive_change.observe import register
from sklink import Database, config_context, rebind
from sklink.feature_extraction import RelationalFeaturizer


def main() -> None:
    """Require agreement with an independent Python oracle, including at cutoffs."""
    register()
    origin = pd.Timestamp("2020-01-01")
    events = pd.DataFrame(
        dict(
            id=np.arange(16),
            owner=[0] * 8 + [1] * 3 + [2] * 2 + [3] * 3,
            value=[
                2,
                4,
                10,
                0,
                np.nan,
                20,
                999,
                -999,
                1,
                np.nan,
                3,
                4,
                8,
                np.nan,
                np.nan,
                np.nan,
            ],
            offset=[0, 0, 2, 1, 2, 3, 4, 5, 0, 1, 3, 0, 0, 0, 1, 2],
        )
    )
    events["time"] = origin + pd.to_timedelta(events.pop("offset"), unit="ns")
    entities = pd.DataFrame(dict(id=np.arange(5)))
    query = pd.DataFrame(
        dict(
            id=[1, 0, 3, 2, 0, 4, 0],
            cutoff=origin + pd.to_timedelta([4, 4, 4, 4, 2, 4, 4], unit="ns"),
        )
    )

    def oracle(owner: int, cutoff: pd.Timestamp) -> float:
        by_time: dict[pd.Timestamp, list[float]] = defaultdict(list)
        for e in events.itertuples():
            if e.owner == owner and e.time < cutoff and np.isfinite(e.value):
                by_time[e.time].append(float(e.value))
        v = [mean(by_time[t]) for t in sorted(by_time)]
        return mean(abs(a - b) for a, b in pairwise(v)) if len(v) > 1 else np.nan

    expected = [oracle(int(r.id), r.cutoff) for r in query.itertuples()]
    db = Database(
        {"series": entities, "events": events},
        primary_keys={"series": "id", "events": "id"},
        relationships=[("events.owner", "series.id")],
        time_columns={"events": "time"},
    )
    with config_context(cache_bytes=0):
        feature = RelationalFeaturizer(
            db,
            entity="series",
            key="id",
            time="cutoff",
            primitives=["successive_change"],
            conditional=False,
        ).fit(query.iloc[:2])
        np.testing.assert_allclose(feature.transform(query)[:, 0], expected)
        training = query.iloc[:2]
        db_train = db.with_tables(events=events[events.owner.isin(training.id)])
        training_only = clone(feature).set_params(database=db_train).fit(training)
        np.testing.assert_array_equal(
            feature.get_feature_names_out(), training_only.get_feature_names_out()
        )
        np.testing.assert_array_equal(
            feature.transform(training), training_only.transform(training)
        )
        shuffled = rebind(
            feature,
            db.with_tables(
                events=events.sample(frac=1, random_state=852).assign(
                    id=np.arange(len(events))
                )
            ),
        )
        np.testing.assert_allclose(shuffled.transform(query)[:, 0], expected)
        for i, row in enumerate(query.itertuples()):
            visible = db.with_tables(events=events[events.time < row.cutoff])
            single = query.iloc[[i]]
            np.testing.assert_allclose(
                rebind(feature, visible).transform(single)[:, 0], expected[i : i + 1]
            )
            np.testing.assert_allclose(
                feature.transform(single)[:, 0], expected[i : i + 1]
            )
    print("Independent tied-time, missingness, strict-cutoff and batch checks passed")


if __name__ == "__main__":
    main()
