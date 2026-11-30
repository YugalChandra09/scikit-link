"""Compare a public relational pipeline with its exact small-key counterpart."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

import sklink
from benchmarks.experiments.aggregation.movielens import read_ratings
from benchmarks.experiments.aggregation.phases import digest, measure
from sklink import Database, config_context
from sklink.feature_extraction import RelationalFeaturizer


def history(case: str, data: Path) -> pd.DataFrame:
    """Read event owners, timestamps and responses from verified inputs."""
    if case == "movies":
        src = read_ratings(data / "ml-100k.zip")
        return src[["film", "time", "stars"]].rename(
            columns={"film": "owner", "stars": "value"}
        )
    source = data / "pkdd99" / "trans.asc"
    with source.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != "75ab2f39df9d79d79c5c900de90ddd28248b689f214598ac9fa2ff0f574a70d2"
        ):
            raise ValueError("Unexpected financial transaction digest")
    events = pd.read_csv(source, sep=";", usecols=["account_id", "date", "amount"])
    events = events.rename(
        columns={"account_id": "owner", "date": "time", "amount": "value"}
    )
    events["time"] = pd.to_datetime(events.time.astype(str), format="%y%m%d")
    return events


def evaluate(
    parent: np.ndarray,
    foreign: np.ndarray,
    events: pd.DataFrame,
    last: pd.DataFrame,
    train: np.ndarray,
    test: np.ndarray,
    costs: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Fit and predict on disjoint owners using strictly earlier events."""
    entities = pd.DataFrame({"key": parent})
    children = events.assign(owner=foreign)
    query = pd.DataFrame({"key": parent, "cutoff": last.time.to_numpy()})
    db = measure(
        costs,
        "build",
        lambda: Database(
            {"entities": entities, "events": children},
            primary_keys={"entities": "key", "events": "id"},
            relationships=[("events.owner", "entities.key")],
            time_columns={"events": "time"},
            orphans="ignore",
        ),
    )
    feature = RelationalFeaturizer(
        db,
        entity="entities",
        key="key",
        time="cutoff",
        primitives=["count", "sum", "mean"],
        conditional=False,
    )
    model = make_pipeline(feature, DecisionTreeRegressor(max_depth=4, random_state=823))
    measure(costs, "fit", lambda: model.fit(query.iloc[train], last.value.iloc[train]))
    pred = measure(costs, "predict", lambda: model.predict(query.iloc[test]))
    return (
        feature.transform(query.iloc[train]),
        feature.transform(query.iloc[test]),
        pred,
        feature.get_feature_names_out().tolist(),
    )


def main() -> None:
    """Emit differences against an oracle that preserves integral equality exactly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["movies", "bank"])
    parser.add_argument(
        "layout", choices=["ordinary", "integer_parent", "float_parent"]
    )
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    events = history(args.dataset, args.data).reset_index(drop=True)
    events["id"] = np.arange(len(events))
    last = events.sort_values(["owner", "time", "id"]).drop_duplicates(
        "owner", keep="last"
    )
    rank = np.arange(len(last))
    origin = 0 if args.layout == "ordinary" else 2**53
    grid = origin + 4 * rank
    parent = child = grid
    if args.layout == "integer_parent":
        parent, child = grid + rank % 2, grid.astype(float)
    elif args.layout == "float_parent":
        parent, child = grid.astype(float), grid + rank % 2
    owner = np.searchsorted(last.owner, events.owner)
    foreign = child[owner]
    train, test = train_test_split(rank, test_size=0.25, random_state=823)
    costs: dict[str, Any] = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(sklink.__file__).parent
        ).strip()
    }
    with config_context(cache_bytes=0):
        a, b, p, names = evaluate(parent, foreign, events, last, train, test, costs)
        # Here all floats are finite integers with absolute value below 2**63.
        # The cast before subtraction preserves exactly the represented keys.
        x, y, q, expected_names = evaluate(
            parent.astype(np.int64) - origin,
            foreign.astype(np.int64) - origin,
            events,
            last,
            train,
            test,
            {},
        )
    assert names == expected_names

    def different(matrix: np.ndarray, expected: np.ndarray) -> int:
        same = (matrix == expected) | (np.isnan(matrix) & np.isnan(expected))
        return int(np.count_nonzero(~np.all(same, axis=1)))

    costs.update(
        dataset=args.dataset,
        layout=args.layout,
        owners=len(rank),
        events=len(events),
        test_size=len(test),
        train_diff=different(a, x),
        test_diff=different(b, y),
        prediction_diff=int(np.count_nonzero(p != q)),
        oracle_features=digest(y),
        oracle_prediction=digest(q),
        prediction=digest(p),
        split=digest(np.r_[train, test]),
        rmse=float(root_mean_squared_error(last.value.iloc[test], p)),
        oracle_rmse=float(root_mean_squared_error(last.value.iloc[test], q)),
    )
    print(json.dumps(costs, sort_keys=True))


if __name__ == "__main__":
    main()
