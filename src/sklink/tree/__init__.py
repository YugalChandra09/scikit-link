"""Decision trees that ask about aggregates of related tables."""

from sklink.tree._builder import RelationalTree, SplitCandidates
from sklink.tree._classes import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

__all__ = [
    "RelationalDecisionTreeClassifier",
    "RelationalDecisionTreeRegressor",
    "RelationalTree",
    "SplitCandidates",
]
