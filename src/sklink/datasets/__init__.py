"""Synthetic relational datasets and a small bundled example database.

The ``make_*`` generators return a triple ``(database, X, y)``: unlike
:mod:`sklearn.datasets`, the relational data cannot travel inside ``X``.
"""

from sklink.datasets._shop import load_shop
from sklink.datasets._synthetic import (
    make_relational_classification,
    make_relational_regression,
)

__all__ = [
    "load_shop",
    "make_relational_classification",
    "make_relational_regression",
]
