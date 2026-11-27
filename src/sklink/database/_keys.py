"""Lookup of key values (simple or composite) to row positions."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["KeyIndex", "key_kind"]


def key_kind(values: np.ndarray) -> str:
    """Return the comparable family of a key array: ``number`` or ``string``."""
    return "string" if values.dtype.kind in "UO" else "number"


def _as_comparable(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if values.dtype == reference.dtype:
        return values
    if key_kind(values) == key_kind(reference) == "number":
        return values.astype(np.float64)
    return values.astype(reference.dtype)


def _search(vocabulary: np.ndarray, values: np.ndarray) -> npt.NDArray[np.int64]:
    """Position of each value in a sorted vocabulary, ``-1`` when absent."""
    if vocabulary.size == 0:
        return np.full(len(values), -1, dtype=np.int64)
    vocab = vocabulary
    if vocab.dtype != values.dtype and key_kind(vocab) == key_kind(values) == "number":
        vocab = vocab.astype(np.float64)
        values = values.astype(np.float64)
    else:
        values = _as_comparable(values, vocab)
    pos = np.searchsorted(vocab, values)
    pos = np.minimum(pos, vocab.size - 1)
    found = vocab[pos] == values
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
        self.vocabularies = [np.unique(c) for c in columns]
        self.kinds = [key_kind(c) for c in columns]
        codes = self._combine(
            [_search(v, c) for v, c in zip(self.vocabularies, columns, strict=True)]
        )
        self._order = np.argsort(codes, kind="stable")
        self._sorted = codes[self._order]

    def _combine(self, parts: list[npt.NDArray[np.int64]]) -> npt.NDArray[np.int64]:
        if len(parts) == 1:
            return parts[0]
        combined = np.zeros(len(parts[0]), dtype=np.int64)
        invalid = np.zeros(len(parts[0]), dtype=bool)
        for vocab, part in zip(self.vocabularies, parts, strict=True):
            invalid |= part < 0
            combined = combined * max(len(vocab), 1) + np.maximum(part, 0)
        combined[invalid] = -1
        return combined

    def compatible(self, columns: Sequence[np.ndarray]) -> bool:
        """Whether the value families match the primary key's (number or string)."""
        return [key_kind(c) for c in columns] == self.kinds

    def duplicated(self) -> int:
        """Count rows whose key equals a previous row's key."""
        if self._sorted.size < 2:
            return 0
        return int(np.count_nonzero(self._sorted[1:] == self._sorted[:-1]))

    def lookup(
        self, columns: Sequence[np.ndarray], missing: np.ndarray | None = None
    ) -> npt.NDArray[np.int64]:
        """Row position of each key, ``-1`` for missing or unknown keys."""
        parts = [_search(v, c) for v, c in zip(self.vocabularies, columns, strict=True)]
        codes = self._combine(parts)
        if self._sorted.size == 0:
            return np.full(len(codes), -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self._sorted, codes), self._sorted.size - 1)
        found = (self._sorted[pos] == codes) & (codes >= 0)
        if missing is not None:
            found &= ~missing
        return np.where(found, self._order[pos], -1).astype(np.int64)
