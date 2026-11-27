"""Validation tools for relational data.

In the static case, the default, use the scikit-learn splitters unchanged
(``KFold``, ``StratifiedKFold``, ``GroupKFold``). :class:`TemporalCutoffSplit`
is for models in temporal mode.
"""

from sklink.model_selection._split import TemporalCutoffSplit

__all__ = ["TemporalCutoffSplit"]
