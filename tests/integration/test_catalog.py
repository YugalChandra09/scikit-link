"""Expression catalogs: the default enumeration, persistence and plug-ins.

A-EXP-1: the default catalog of the static shop database is a reviewed
snapshot, and nothing in it needs time. A-EXP-3 (EXP-14): the catalog of a
fitted featurizer, written as JSON, is read in a new process and the engine
gives the same matrix there. A-EXP-4 (PRIM-09): a primitive registered by an
installed package through the ``sklink.primitives`` entry point is listed and
used by a featurizer. A registered row primitive that requires time reads the
time of each aggregated row, and only tables with a time column get it.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from sklink.datasets import make_relational_classification
from sklink.expressions import enumerate_expressions
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import Primitive, get_primitive, register_primitive
from sklink.primitives import _registry as registry  # noqa: PLC2701

KEYS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 3]).reshape(-1, 1)

# Reviewed by hand: entity attributes, then every default primitive of each
# column of orders (depth 1) and order_items (depth 2), ordered by depth and
# canonical name. ``discount`` is all missing and is still aggregated; booleans
# get ``any``, ``all`` and ``mean``; key columns only ``nunique``.
DEFAULT_CATALOG = [
    "age",
    "segment",
    "vip",
    "all(orders.express)",
    "any(orders.express)",
    "count(orders)",
    "exists(orders)",
    "max(orders.amount)",
    "max(orders.discount)",
    "mean(orders.amount)",
    "mean(orders.discount)",
    "mean(orders.express)",
    "min(orders.amount)",
    "min(orders.discount)",
    "mode(orders.channel)",
    "nunique(orders.channel)",
    "std(orders.amount)",
    "std(orders.discount)",
    "sum(orders.amount)",
    "sum(orders.discount)",
    "count(orders.order_items)",
    "exists(orders.order_items)",
    "max(orders.order_items.quantity)",
    "mean(orders.order_items.quantity)",
    "min(orders.order_items.quantity)",
    "nunique(orders.order_items.product_id)",
    "std(orders.order_items.quantity)",
    "sum(orders.order_items.quantity)",
]


def run_python(code, *args, **env):
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_default_catalog_of_the_static_shop(shop_db):
    """A-EXP-1 (PRIM-01, EXP-16, TIME-02): exactly the reviewed list, no
    expression that needs time, and the featurizer starts from it."""
    expressions = enumerate_expressions(
        shop_db.schema, entity="customers", max_relationship_depth=2
    )
    assert [e.name for e in expressions] == DEFAULT_CATALOG
    for expression in expressions:
        primitive = getattr(expression, "primitive", None)
        assert primitive is None or not get_primitive(primitive).requires_time
    # With lookups, the columns of the products that order items look up are
    # aggregated too, as if at depth 3, and nothing else is added.
    with_lookups = enumerate_expressions(
        shop_db.schema,
        entity="customers",
        max_relationship_depth=2,
        max_lookup_depth=1,
    )
    assert sorted(set(e.name for e in with_lookups) - set(DEFAULT_CATALOG)) == [
        "max(orders.order_items.products.price)",
        "mean(orders.order_items.products.price)",
        "min(orders.order_items.products.price)",
        "mode(orders.order_items.products.category)",
        "nunique(orders.order_items.products.category)",
        "std(orders.order_items.products.price)",
        "sum(orders.order_items.products.price)",
    ]
    with pytest.raises(ValueError, match="max_lookup_depth must be >= 0"):
        enumerate_expressions(
            shop_db.schema,
            entity="customers",
            max_relationship_depth=2,
            max_lookup_depth=-1,
        )
    featurizer = RelationalFeaturizer(shop_db, entity="customers", key=0).fit(KEYS)
    names = [e.name for e in featurizer.expressions_]
    assert {e.name for e in with_lookups} <= set(names)
    # The rest are the category conditions learned from the training rows.
    assert all("[" in n for n in set(names) - {e.name for e in with_lookups})


def _span(group, values, n, params, context):
    """Days between the first and the last row of each group."""
    seconds = context.row_seconds
    first = np.full(n, np.inf)
    last = np.full(n, -np.inf)
    np.minimum.at(first, group, seconds)
    np.maximum.at(last, group, seconds)
    missing = ~np.isfinite(first)
    return np.where(missing, np.nan, (last - first) / 86_400), missing


def test_row_primitive_that_requires_time_reads_the_time_of_each_row(monkeypatch):
    """PRIM-09, TIME-02: a registered row primitive with ``requires_time``
    gets the time of each aggregated row in ``KernelContext.row_seconds``,
    and a temporal catalog uses it only on tables with a time column: the
    orders, not their order items."""
    # No public API unregisters a primitive: the registry is restored after.
    monkeypatch.setattr(registry, "_PRIMITIVES", dict(registry._PRIMITIVES))
    monkeypatch.setattr(registry, "_KERNELS", dict(registry._KERNELS))
    span = Primitive(
        "span", frozenset({"rows"}), "numeric", "missing", False, requires_time=True
    )
    register_primitive(span, backends={"numpy": _span})
    database, X, _ = make_relational_classification(
        60, with_time=True, output="numpy", random_state=0
    )
    primitives = ["count", "span", "time_since_first", "time_since_last"]
    names = {
        e.name
        for e in enumerate_expressions(
            database.schema,
            entity="customers",
            max_relationship_depth=2,
            primitives=primitives,
            temporal=True,
        )
    }
    assert "span(orders)" in names
    assert "count(orders.order_items)" in names
    assert "span(orders.order_items)" not in names
    featurizer = RelationalFeaturizer(
        database,
        entity="customers",
        key=0,
        time=1,
        primitives=primitives,
        max_categories=0,
    )
    features = featurizer.fit_transform(X)
    out = list(featurizer.get_feature_names_out())
    assert "span(orders.order_items)" not in out
    column = {name: features[:, out.index(name)] for name in out}
    # The days from the first visible order to the last one.
    expected = (
        column["time_since_first(orders.created_at)"]
        - column["time_since_last(orders.created_at)"]
    )
    assert np.isfinite(expected).sum() > 30
    np.testing.assert_allclose(column["span(orders)"], expected, atol=1e-6)


EVALUATE = """
import json, sys
import numpy as np
from sklink.engine import Population, Visibility, get_backend
from sklink.expressions import expression_from_dict
from sklink.utils._testing import make_shop_db

with open(sys.argv[1], encoding="utf-8") as file:
    expressions = [expression_from_dict(d) for d in json.load(file)]
keys = np.array(json.loads(sys.argv[2]))
database = make_shop_db()
population = Population([keys], np.zeros(len(keys), dtype=bool))
with get_backend().open(database) as session:
    resolved = session.resolve_population("customers", population, Visibility())
    block = session.evaluate(expressions, resolved, Visibility())
out = {}
for e in expressions:
    labels = block.categories.get(e.name)
    out[e.name] = [
        None if missing else (str(labels[int(v)]) if labels is not None else v)
        for v, missing in zip(block.values[e.name].tolist(), block.masks[e.name])
    ]
print(json.dumps(out))
"""


def test_catalog_written_as_json_gives_the_same_matrix_in_a_new_process(
    shop_db, tmp_path
):
    """A-EXP-3 (EXP-14): canonical definitions survive JSON and a new
    interpreter (another hash seed), and the engine evaluates them as the
    fitted featurizer does."""
    featurizer = RelationalFeaturizer(
        shop_db, entity="customers", key=0, conditional=True
    ).fit(KEYS)
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps([e.to_dict() for e in featurizer.expressions_]), encoding="utf-8"
    )
    keys = json.dumps(KEYS[:, 0].tolist())
    values = json.loads(run_python(EVALUATE, str(path), keys, PYTHONHASHSEED="123"))
    assert list(values) == [e.name for e in featurizer.expressions_]
    expected = featurizer.transform(KEYS)
    for j, (name, column) in enumerate(values.items()):
        labels = featurizer.categories_.get(name)
        if labels is not None:
            column = [np.nan if v is None else labels.tolist().index(v) for v in column]
        actual = np.array([np.nan if v is None else v for v in column], dtype=float)
        np.testing.assert_array_equal(actual, expected[:, j], err_msg=name)


PLUGIN = """
import numpy as np
from sklink.primitives import Primitive, register_primitive


def _value_range(group, values, n, params, ctx):
    high = np.full(n, -np.inf)
    low = np.full(n, np.inf)
    np.maximum.at(high, group, values)
    np.minimum.at(low, group, values)
    missing = np.bincount(group, minlength=n) == 0
    return np.where(missing, np.nan, high - low), missing


def register():
    register_primitive(
        Primitive("value_range", frozenset({"numeric"}), "numeric", "missing", False),
        backends={"numpy": _value_range},
    )
"""

USE_PLUGIN = """
import numpy as np
from sklink.feature_extraction import RelationalFeaturizer
from sklink.primitives import list_primitives
from sklink.utils._testing import make_shop_db

print("value_range" in list_primitives())
featurizer = RelationalFeaturizer(
    make_shop_db(), entity="customers", key=0, max_relationship_depth=1,
    primitives=["value_range", "max", "min"], passthrough=False,
)
keys = np.arange(1, 9).reshape(-1, 1)
out = featurizer.fit_transform(keys)
names = list(featurizer.get_feature_names_out())
spread = out[:, names.index("value_range(orders.amount)")]
expected = (
    out[:, names.index("max(orders.amount)")]
    - out[:, names.index("min(orders.amount)")]
)
print(np.array_equal(spread, expected, equal_nan=True), np.isnan(spread).any())
"""


def test_primitive_from_an_installed_package_is_listed_and_used(tmp_path):
    """A-EXP-4 (PRIM-09): the entry point of a package on ``sys.path`` registers
    ``value_range``; a featurizer computes it as ``max - min``. Run in a new
    process so the registry of this one is left alone."""
    (tmp_path / "sklink_range_plugin.py").write_text(
        textwrap.dedent(PLUGIN), encoding="utf-8"
    )
    info = tmp_path / "sklink_range_plugin-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sklink-range-plugin\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (info / "entry_points.txt").write_text(
        "[sklink.primitives]\nvalue_range = sklink_range_plugin:register\n",
        encoding="utf-8",
    )
    path = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    assert run_python(USE_PLUGIN, PYTHONPATH=path).split() == ["True", "True", "True"]
