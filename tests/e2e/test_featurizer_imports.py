"""A-CMP-2: importing sklink loads no optional table library.

Checked in a fresh process, because this one already has them loaded.
"""

import subprocess
import sys

TABLE_LIBRARIES = ["pandas", "polars", "pyarrow"]


def loaded_after_import(modules, candidates):
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        f"print(sorted(set({candidates!r}) & set(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


CORE_MODULES = [
    "sklink",
    "sklink.database",
    "sklink.datasets",
    "sklink.engine",
    "sklink.expressions",
    "sklink.primitives",
]


def test_core_imports_load_no_table_library():
    """A-CMP-2 (DB-21, API-05): the package and its sklearn-free core import
    neither pandas, Polars nor PyArrow. One interpreter imports them all: any
    of them loading a library shows in the union."""
    assert loaded_after_import(CORE_MODULES, TABLE_LIBRARIES) == "[]"


def test_estimators_and_checks_load_no_polars_and_no_test_framework():
    """A-CMP-2: the estimators, inspection, model selection and
    ``sklink.utils.estimator_checks`` import no Polars, no Numba (loaded only
    when a tree is fitted or predicts) and no pytest or Hypothesis. pandas
    and PyArrow are not checked here: ``sklearn.utils.fixes`` imports pandas
    whenever it is installed."""
    modules = [
        "sklink.feature_extraction",
        "sklink.tree",
        "sklink.ensemble",
        "sklink.inspection",
        "sklink.model_selection",
        "sklink.utils.validation",
        "sklink.utils.estimator_checks",
    ]
    candidates = ["numba", "polars", "pytest", "hypothesis"]
    assert loaded_after_import(modules, candidates) == "[]"
