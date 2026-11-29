"""Exceptions and warnings raised by scikit-link.

Every exception also derives from the standard exception a scikit-learn user
would expect (``ValueError`` or ``RuntimeError``), so code that catches the
standard type keeps working. Messages name tables, columns, relationships or
expressions and never contain row values.
"""

import os
import warnings

__all__ = [
    "BackendError",
    "DetachedDatabaseError",
    "InconsistentVersionWarning",
    "IntegrityError",
    "LeakageWarning",
    "PerformanceWarning",
    "SchemaError",
    "SklinkError",
    "SklinkWarning",
    "UnknownEntityError",
    "VisibilityError",
]


class SklinkError(Exception):
    """Base class of every exception raised by scikit-link."""


class SchemaError(SklinkError, ValueError):
    """A table, column, relationship or expression does not match the schema."""


class IntegrityError(SklinkError, ValueError):
    """The data violates a declared key or relationship."""


class VisibilityError(SklinkError, ValueError):
    """A model is evaluated under a visibility policy it was not fitted with."""


class UnknownEntityError(SklinkError, ValueError):
    """Keys of the population table do not exist in the entity table."""


class DetachedDatabaseError(SklinkError, RuntimeError):
    """An estimator was used after :func:`sklink.detach` without a new database."""


class BackendError(SklinkError, RuntimeError):
    """The evaluation backend is unavailable or failed."""


class SklinkWarning(UserWarning):
    """Base class of every warning emitted by scikit-link."""


class LeakageWarning(SklinkWarning):
    """A configuration may leak information between samples or from the future."""


class PerformanceWarning(SklinkWarning):
    """An operation is likely to be slow or memory hungry."""


class InconsistentVersionWarning(SklinkWarning):
    """A model saved with another version of scikit-link was loaded.

    Fitted estimators keep the version of scikit-link that saved them. Loading
    one with another version may fail or give other results, as with
    scikit-learn's own estimators: refit the model, or load it with the
    version that saved it.

    Parameters
    ----------
    estimator_name : str
        Class name of the estimator.
    current_version : str
        Version of scikit-link that loads the estimator.
    original_version : str
        Version of scikit-link that saved it.
    """

    def __init__(
        self, *, estimator_name: str, current_version: str, original_version: str
    ) -> None:
        self.estimator_name = estimator_name
        self.current_version = current_version
        self.original_version = original_version

    def __str__(self) -> str:
        """Return the message, the same for every estimator of a saved model.

        A forest and its trees then warn with one text, which the default
        warning filter shows once.
        """
        return (
            f"Loading a model saved with scikit-link {self.original_version} "
            f"with scikit-link {self.current_version}. It may fail or give "
            "other results: refit the model, or load it with the version "
            "that saved it."
        )


_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _warn(message: str | Warning, category: type[Warning]) -> None:
    """Emit a warning attributed to the first caller outside scikit-link.

    A fixed ``stacklevel`` points at the right frame only from one call depth;
    skipping the frames of the package works from any public entry point. The
    frames of scikit-learn's callback wrapper around ``fit`` are skipped too.
    """
    # Imported on use, so that importing this module does not import scikit-learn.
    from sklink._compat import CALLBACK_FRAME_PREFIXES

    warnings.warn(
        message,
        category,
        skip_file_prefixes=(_PACKAGE_DIR, *CALLBACK_FRAME_PREFIXES),
    )
