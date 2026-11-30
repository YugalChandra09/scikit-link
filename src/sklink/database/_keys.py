"""Lookup of key values (simple or composite) to row positions."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["KeyIndex", "key_kind"]


def key_kind(values: np.ndarray) -> str:
    """Return the comparable family of a key array: ``number`` or ``string``."""
    return "string" if values.dtype.kind in "UO" else "number"


def _integral_keys(
    values: np.ndarray,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Convert float64 keys exactly representable as int64 and mark valid entries."""
    # float(int64.max) is 2**63, so the upper bound must be exclusive.
    valid = (values >= -(2**63)) & (values < 2**63)
    integers = np.zeros(values.shape, dtype=np.int64)
    np.copyto(integers, values, where=valid, casting="unsafe")
    valid &= integers == values
    return integers, valid


def _search(vocabulary: np.ndarray, values: np.ndarray) -> npt.NDArray[np.int64]:
    """Position of each value in a sorted vocabulary, ``-1`` when absent."""
    if vocabulary.size == 0:
        return np.full(len(values), -1, dtype=np.int64)
    vocab = vocabulary
    valid = None
    if vocab.dtype.kind == "i" and values.dtype.kind == "f":
        values, valid = _integral_keys(values)
    elif key_kind(values) == "string" and values.dtype.kind == "O":
        values = values.astype(str)
    # Strings of different widths compare as they are: casting the values to
    # the vocabulary's width would truncate them and match the wrong key.
    pos = np.searchsorted(vocab, values)
    pos = np.minimum(pos, vocab.size - 1)
    matched = vocab[pos]
    if vocab.dtype.kind == "f" and values.dtype.kind == "i":
        # searchsorted can round the query to a neighboring float. Verify
        # the candidate in the integer domain before accepting that row.
        matched, valid = _integral_keys(matched)
    found = matched == values
    if valid is not None:
        found &= valid
    return np.where(found, pos, -1).astype(np.int64)


class KeyIndex:
    """Map key values of a table's primary key to row positions.

    Parameters
    ----------
    columns : sequence of ndarray
        Normalized primary key columns (no missing values), one per component.
    """

    def __init__(self, columns: Sequence[np.ndarray]) -> None:
        self.n_components = len(columns)
        self.kinds = [key_kind(c) for c in columns]
        # Canonical rows of a strictly increasing simple key already have their
        # vocabulary positions as row numbers. Reuse the database-owned column.
        self._order: npt.NDArray[np.intp] | None = None
        if len(columns) == 1 and np.all(columns[0][1:] > columns[0][:-1]):
            self.vocabularies = [columns[0]]
            return
        self.vocabularies = [np.unique(c) for c in columns]
        # Codes of the leading components after each step of a composite key.
        self._steps: list[npt.NDArray[np.int64]] = []
        codes = self._combine(
            [_search(v, c) for v, c in zip(self.vocabularies, columns, strict=True)],
            build=True,
        )
        self._order = np.argsort(codes, kind="stable")
        self._sorted = codes[self._order]

    def _combine(
        self, parts: list[npt.NDArray[np.int64]], *, build: bool = False
    ) -> npt.NDArray[np.int64]:
        """One code per row for the whole key, ``-1`` if any component is unknown.

        Components are folded in one at a time and the running code is
        re-encoded against the pairs present in the table, so it stays below the
        number of rows and never overflows, whatever the vocabulary sizes.
        """
        combined = parts[0]
        if len(parts) == 1:
            return combined
        invalid = combined < 0
        for step, (vocab, part) in enumerate(
            zip(self.vocabularies[1:], parts[1:], strict=True)
        ):
            invalid |= part < 0
            pair = np.maximum(combined, 0) * max(len(vocab), 1) + np.maximum(part, 0)
            if build:
                self._steps.append(np.unique(pair))
            combined = _search(self._steps[step], pair)
            invalid |= combined < 0
        combined = combined.copy()
        combined[invalid] = -1
        return combined

    def compatible(self, columns: Sequence[np.ndarray]) -> bool:
        """Whether the value families match the primary key's (number or string)."""
        return [key_kind(c) for c in columns] == self.kinds

    def duplicated(self) -> int:
        """Count rows whose key equals a previous row's key."""
        if self._order is None or self._sorted.size < 2:
            return 0
        return int(np.count_nonzero(self._sorted[1:] == self._sorted[:-1]))

    def lookup(
        self, columns: Sequence[np.ndarray], missing: np.ndarray | None = None
    ) -> npt.NDArray[np.int64]:
        """Row position of each key, ``-1`` for missing or unknown keys."""
        parts = [_search(v, c) for v, c in zip(self.vocabularies, columns, strict=True)]
        if self._order is None:
            positions = parts[0]
            if missing is not None:
                positions[missing] = -1
            return positions
        codes = self._combine(parts)
        if self._sorted.size == 0:
            return np.full(len(codes), -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self._sorted, codes), self._sorted.size - 1)
        found = (self._sorted[pos] == codes) & (codes >= 0)
        if missing is not None:
            found &= ~missing
        return np.where(found, self._order[pos], -1).astype(np.int64)
