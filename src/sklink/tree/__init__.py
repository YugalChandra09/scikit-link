"""Decision trees that ask about aggregates of related tables."""

from sklink.tree._builder import RelationalTree
from sklink.tree._classes import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

__all__ = [
    "RelationalDecisionTreeClassifier",
    "RelationalDecisionTreeRegressor",
    "RelationalTree",
]
