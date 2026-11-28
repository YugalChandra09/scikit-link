"""Version of the installed distribution.

The version is read from the installed metadata rather than from a file
written at build time, so every environment reports the version it was
installed with, and environments that share one source tree never overwrite
each other's version.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("scikit-link")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled tree
    __version__ = "0+unknown"
