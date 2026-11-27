"""The installed package exposes what a new user touches first."""

from importlib.metadata import version

import sklink


def test_version_matches_installed_metadata():
    assert sklink.__version__ == version("scikit-link")


def test_show_versions_reports_every_dependency(capsys):
    sklink.show_versions()

    report = capsys.readouterr().out
    for name in ("python", "scikit-link", "scikit-learn", "numpy", "duckdb", "polars"):
        assert f"{name}:" in report
    assert f"scikit-link: {sklink.__version__}" in report
