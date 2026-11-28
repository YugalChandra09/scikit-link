"""Relational machine learning on multi-table data, compatible with scikit-learn."""

from sklink._config import config_context, get_config, set_config
from sklink._metadata import __version__
from sklink._show_versions import show_versions
from sklink.database import Database, Relationship, Schema, detach, rebind

__all__ = [
    "Database",
    "Relationship",
    "Schema",
    "__version__",
    "config_context",
    "detach",
    "get_config",
    "rebind",
    "set_config",
    "show_versions",
]
