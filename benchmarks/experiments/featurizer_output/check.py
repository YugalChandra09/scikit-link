"""Check mixed sample columns, error parity and fitted featurizer persistence."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer


def exercise(source: str, old: dict[str, Any]) -> dict[str, Any]:
    """Exercise both labelled outputs and an independent writable numeric result."""

    def frame(df: pd.DataFrame) -> Any:
        return df if source == "pandas" else pl.from_pandas(df)

    db = Database(
        {"owners": {"id": [1, 2]}, "events": {"event": [1, 2, 3], "owner": [1, 2, 2]}},
        primary_keys={"owners": "id", "events": "event"},
        relationships=[("events.owner", "owners.id")],
    )
    train = pd.DataFrame(
        {
            "id": [1, 2, 1],
            "number": [1.0, np.nan, 2.0],
            "flag": pd.array([True, None, False], dtype="boolean"),
            "tag": pd.array(["blue", "red", None], dtype="string"),
            "stamp": pd.to_datetime(["2025-01-01", None, "2025-01-03"]),
        }
    )
    test = train.iloc[[2, 0, 1, 0]].reset_index(drop=True)
    test.loc[1, "tag"] = "new"
    result = {}
    for passthrough in (True, False):
        key = f"{source}/{passthrough}"
        model = old.get(key)
        if model is None:
            model = RelationalFeaturizer(
                db,
                entity="owners",
                key="id",
                include=["count(events)"],
                passthrough=passthrough,
            ).fit(frame(train))
            old[key] = model
        before = test.copy(deep=True)
        values = model.set_output(transform="default").transform(frame(test))
        np.testing.assert_array_equal(values[:, -1], [1, 1, 2, 1])
        if passthrough:
            assert np.isnan(values[1, 2])
            np.testing.assert_array_equal(values[:, 0], test.number)
        observed = {
            "names": model.get_feature_names_out().tolist(),
            "array": values.tolist(),
        }
        values[:] = 12345
        pd.testing.assert_frame_equal(test, before)
        assert model.transform(frame(test))[0, -1] == 1
        for output in ("pandas", "polars"):
            typed = model.set_output(transform=output).transform(frame(test))
            as_pandas = typed if output == "pandas" else typed.to_pandas()
            observed[output] = [
                list(map(str, typed.dtypes)),
                as_pandas.astype("string").fillna("<NA>").to_dict("list"),
            ]
        invalid = test.assign(number=["oops"] * len(test))
        try:
            model.transform(frame(invalid))
        except ValueError as error:
            observed["error"] = str(error)
        else:
            raise AssertionError("Invalid fitted numeric column was accepted")
        assert "was numeric during fit" in observed["error"]
        model.set_output(transform="default")
        result[key] = observed
    return result


def main() -> None:
    """Write parity signatures and optionally exercise fitted models saved on main."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--load", type=Path)
    args = parser.parse_args()
    models = {} if args.load is None else pickle.loads(args.load.read_bytes())
    result = {}
    for backend in ("pandas", "polars"):
        result.update(exercise(backend, models))
    if args.save:
        args.save.write_bytes(pickle.dumps(models))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
