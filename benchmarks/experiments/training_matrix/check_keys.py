"""Check duplicate IDs against an independent Python byte-key oracle."""

from itertools import product

import numpy as np

from sklink.tree import RelationalDecisionTreeRegressor
from sklink.tree._data import _distinct_samples  # noqa: PLC2701


def main() -> None:
    """Exercise alternate storage, missing payloads and relational group identity."""
    first_nan, other_nan = np.array(
        [0x7FF8000000000001, 0x7FF8000000000002], dtype=np.uint64
    ).view(np.float64)
    matrix = np.array(
        [[0.0, first_nan], [-0.0, first_nan], [0.0, other_nan], [0.0, first_nan]]
    )
    groups = np.array([0, 0, 0, 1], dtype=np.int64)
    weights = np.array([1.0, 0.25, 3.0, 2.0])
    for features, group, weight in product(
        (matrix, matrix.T.copy().T, matrix[::-1], matrix[:, ::2], matrix[:, :0]),
        (groups, None),
        (weights, None),
    ):
        keys = [
            row.tobytes() + (b"" if group is None else np.float64(group[i]).tobytes())
            for i, row in enumerate(features)
        ]
        order = {key: i for i, key in enumerate(sorted(set(keys)))}
        ids, unit = _distinct_samples(features, group, weight)
        np.testing.assert_array_equal(ids, [order[key] for key in keys])
        assert unit == (len(keys) if weight is None else sum(weight)) / len(order)
    values = np.arange(240.0).reshape(40, 6)
    for features in (values.copy(), np.asfortranarray(values), values.copy()[:, ::2]):
        test = features.copy()
        features.flags.writeable = False
        model = RelationalDecisionTreeRegressor(random_state=1).fit(
            features, values[:, 0]
        )
        initial = model.predict(test)
        np.testing.assert_array_equal(features, test)
        features.flags.writeable = True
        features[:] = 0.0
        np.testing.assert_array_equal(model.predict(test), initial)
    print("20 byte-key and weight comparisons and 3 public input layouts passed")


if __name__ == "__main__":
    main()
