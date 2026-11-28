"""Combine relational estimators with scikit-learn transformers of tables.

- :class:`TransformedTablesEstimator` fits scikit-learn transformers on tables
  of the database, with the rows the training samples reach, before a
  relational estimator reads them.
"""

from sklink.compose._tables import TransformedTablesEstimator

__all__ = ["TransformedTablesEstimator"]
