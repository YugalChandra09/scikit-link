"""Environment report used in bug reports."""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version

_REQUIRED = ("scikit-link", "scikit-learn", "numpy", "scipy", "narwhals", "duckdb")
_OPTIONAL = ("pandas", "polars", "pyarrow", "numba")


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def show_versions() -> None:
    """Print the versions of scikit-link, its dependencies and the platform.

    Paste the output into bug reports. Optional dependencies that are not
    installed are listed as ``not installed``. Nothing is imported to build the
    report: versions are read from the installed package metadata.

    Examples
    --------
    >>> import sklink
    >>> sklink.show_versions()  # doctest: +ELLIPSIS
    System:
    ...
    """
    rows = [
        ("python", sys.version.replace("\n", " ")),
        ("platform", platform.platform()),
    ]
    print("System:")
    for name, value in rows:
        print(f"{name:>14}: {value}")

    print("\nDependencies:")
    for name in _REQUIRED:
        print(f"{name:>14}: {_installed_version(name) or 'not installed'}")

    print("\nOptional dependencies:")
    for name in _OPTIONAL:
        print(f"{name:>14}: {_installed_version(name) or 'not installed'}")
