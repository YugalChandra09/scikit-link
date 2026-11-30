"""Check batch indexing against individually built histograms for each column."""

import numpy as np

from sklink.tree._criteria import Entropy, Gini, SquaredError  # noqa: PLC2701
from sklink.tree._splitter import (  # noqa: PLC2701
    NodeStats,
    NumericBlock,
    best_numeric_blocks,
    best_numeric_splits,
)


def main() -> None:
    """Cover full and compressed batches, noncontiguous codes and shared gains."""
    rng = np.random.default_rng(95471)
    checked = 0
    for rows in (13, 256):
        for dtype in (np.uint8, np.uint16, np.uint32):
            for criterion in (Gini(), Entropy(), SquaredError()):
                blocks = []
                for width in (1, 3, 8):
                    limits = np.resize(np.array([251, 7, 43]), width)
                    codes = rng.integers(0, 252, (rows, width * 2), dtype=dtype)[:, ::2]
                    codes[:] = codes % limits
                    codes[::7] = limits
                    if width > 1:
                        codes[:, -1] = 0  # Constant column, no legal split.
                    weights = rng.integers(1, 4, rows)
                    if isinstance(criterion, SquaredError):
                        y = rng.integers(-4, 5, rows)
                        node = NodeStats(
                            np.column_stack(
                                (weights, weights * y, weights * y * y)
                            ).astype(float),
                            np.ones(rows),
                            None,
                            3,
                        )
                    else:
                        labels = rng.integers(0, 3, rows)
                        stats = np.eye(3)[labels] * weights[:, None]
                        node = NodeStats(stats, np.ones(rows), labels, 3)
                    cost = float(criterion.cost(node.stats.sum(axis=0)))
                    blocks.append(NumericBlock(codes, limits, node, cost, 2, 1.0))
                answers = best_numeric_blocks(blocks, criterion)
                for block, (gain, bins, missing_left) in zip(
                    blocks, answers, strict=True
                ):
                    for j in range(block.codes.shape[1]):
                        single_gain, single_bin, side, _, _ = best_numeric_splits(
                            block.codes[:, j : j + 1],
                            block.missing_codes[j : j + 1],
                            block.node,
                            criterion,
                            block.parent_cost,
                            min_samples_leaf=2,
                            min_weight_leaf=1.0,
                        )
                        np.testing.assert_array_equal(gain[j], single_gain[0])
                        if np.isfinite(gain[j]):
                            assert bins[j] == single_bin[0]
                            assert missing_left[j] == side[0]
                        checked += 1
    # Both cut positions have the same positive gain. Check the first-bin
    # tie break in full and compressed batches, including a strided view.
    for repeats in (3, 100):
        values = np.tile([0, 1, 2], repeats)
        codes = np.column_stack((values, values, values)).astype(np.uint8)[:, ::2]
        labels = (values == 1).astype(np.int64)
        node = NodeStats(np.eye(2)[labels], np.ones(len(values)), labels, 2)
        cost = float(Gini().cost(node.stats.sum(axis=0)))
        block = NumericBlock(codes, np.array([250, 251]), node, cost, 1, 0.0)
        gain, bins, missing_left = best_numeric_blocks([block], Gini())[0]
        assert np.all(gain > 0)
        np.testing.assert_array_equal(bins, [0, 0])
        np.testing.assert_array_equal(missing_left, [False, False])
    print(f"{checked} column comparisons and four tied cuts passed.")


if __name__ == "__main__":
    main()
