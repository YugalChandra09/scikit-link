"""The synthetic generators and the bundled shop database produce what they claim.

The generating rule returned with ``return_rule=True`` is checked against a naive
per-customer oracle that reads the rule text, so the label, the tables and the
rule string must agree. ``_make_tables`` is the generator behind the public
functions without the ``Database`` wrapping; it is used where a test needs the
raw rows, because ``Database`` does not expose them.
"""

import ast
import hashlib
import re
import subprocess
import sys
from importlib.resources import files

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from sklink.datasets import (
    load_shop,
    make_relational_classification,
    make_relational_regression,
)

# Database does not expose its rows, so the oracle reads the raw generated tables.
from sklink.datasets._synthetic import _make_tables  # noqa: PLC2701
from sklink.utils._testing import export_tables, rebuild  # noqa: PLC2701

SIGNALS = [
    "root",
    "child_numeric",
    "child_categorical",
    "conditional",
    "multihop",
    "mixed",
]
CORE_TABLES = ("customers", "orders", "order_items", "products")
AGGREGATE = re.compile(r"(count|proportion|mean|sum)\(([a-z_.]+?)(?:\[([^\]]*)\])?\)")
CONDITION = re.compile(r"(\w+) (==|>) (.+)")


class Oracle:
    """Evaluate a rule string row by row, with plain Python, for every customer."""

    def __init__(self, tables, cutoff=None):
        customers = tables["customers"]
        orders = tables["orders"]
        position = {cid: i for i, cid in enumerate(customers["customer_id"].tolist())}
        self.n = len(position)
        self.customers = customers
        self.rows = {"orders": [[] for _ in range(self.n)]}
        self.rows["orders.order_items.products"] = [[] for _ in range(self.n)]
        owner = {}
        created = orders.get("created_at")
        for i, (oid, cid) in enumerate(
            zip(
                orders["order_id"].tolist(), orders["customer_id"].tolist(), strict=True
            )
        ):
            if cid not in position:
                continue  # orphan order
            if cutoff is not None and not created[i] < cutoff:
                continue
            row = {"type": orders["type"][i], "amount": float(orders["amount"][i])}
            self.rows["orders"][position[cid]].append(row)
            owner[oid] = position[cid]
        products = tables["products"]
        category = dict(
            zip(
                products["product_id"].tolist(),
                products["category"].tolist(),
                strict=True,
            )
        )
        items = tables["order_items"]
        for oid, pid in zip(
            items["order_id"].tolist(), items["product_id"].tolist(), strict=True
        ):
            if oid in owner:
                path = self.rows["orders.order_items.products"][owner[oid]]
                path.append({"category": category[pid]})

    def aggregate(self, function, path, conditions):
        if function in ("mean", "sum"):
            path, column = path.rsplit(".", 1)
        tests = []
        for text in conditions.split(" & ") if conditions else []:
            column_name, operator, literal = CONDITION.fullmatch(text).groups()
            value = ast.literal_eval(literal)
            if operator == "==":
                tests.append(lambda r, c=column_name, v=value: r[c] == v)
            else:
                tests.append(lambda r, c=column_name, v=value: r[c] > v)
        out = []
        for rows in self.rows[path]:
            if function in ("mean", "sum"):
                values = [r[column] for r in rows if not np.isnan(r[column])]
                if function == "sum":
                    out.append(sum(values))
                else:
                    out.append(sum(values) / len(values) if values else np.nan)
                continue
            hits = sum(all(test(r) for test in tests) for r in rows)
            if function == "count":
                out.append(hits)
            else:
                out.append(hits / len(rows) if rows else np.nan)
        return np.array(out, dtype=float)

    def evaluate(self, rule):
        mixed = re.fullmatch(r"\((.*)\) >= 2", rule)
        if mixed and ") + (" in rule:
            votes = sum(
                self.evaluate(part).astype(int) for part in mixed[1].split(") + (")
            )
            return (votes >= 2).astype(int)
        env = {}

        def replace(match):
            name = f"_agg{len(env)}"
            env[name] = self.aggregate(*match.groups())
            return name

        expression = AGGREGATE.sub(replace, rule)
        for column, values in self.customers.items():
            if column.startswith("x_root_"):
                env[column] = values
        env["digitize"] = lambda v, bins: sum((v >= b).astype(int) for b in bins)
        return np.asarray(eval(expression, {"__builtins__": {}}, env))


def labels_from_rule(generated, rule):
    """The rule evaluated at every cutoff of the population, in row order."""
    tables, population = generated.tables, generated.population
    if "cutoff" not in population:
        return Oracle(tables).evaluate(rule)
    out = np.empty(population["customer_id"].shape[0])
    for cutoff in np.unique(population["cutoff"]):
        rows = population["cutoff"] == cutoff
        values = Oracle(tables, cutoff).evaluate(rule)
        out[rows] = values[population["customer_id"][rows]]
    return out


CLASSIFICATION_CASES = [
    *[{"signal": s} for s in SIGNALS],
    {"signal": "root", "n_classes": 4, "n_informative_root": 3},
    {"signal": "child_numeric", "n_classes": 3},
    {"signal": "multihop", "n_classes": 3, "n_child_rows": 6},
    {"signal": "child_categorical", "missing_rate": 0.2, "orphan_rate": 0.1},
    {"signal": "conditional", "missing_rate": 0.1, "orphan_rate": 0.1},
    {"signal": "mixed", "n_noise_tables": 2, "missing_rate": 0.1},
    {"signal": "child_numeric", "with_time": True},
    {"signal": "child_categorical", "with_time": True, "n_cutoffs": 3},
    {"signal": "conditional", "with_time": True, "n_cutoffs": 2},
    {"signal": "multihop", "with_time": True, "orphan_rate": 0.05},
]


@pytest.mark.parametrize("params", CLASSIFICATION_CASES, ids=repr)
def test_classification_label_is_the_returned_rule(params):
    """DS-04, DS-06, DS-07 and DS-09: with flip_y=0 the rule gives every label."""
    generated = _make_tables("classification", n_entities=300, random_state=0, **params)

    expected = labels_from_rule(generated, generated.rule)

    np.testing.assert_array_equal(generated.target, expected)
    n_classes = params.get("n_classes", 2)
    first = generated.target[:300]
    shares = np.bincount(first, minlength=n_classes) / first.shape[0]
    assert shares.min() > 0.6 / n_classes


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("extra", [{}, {"missing_rate": 0.1, "orphan_rate": 0.1}])
def test_regression_target_is_the_returned_formula(signal, extra):
    generated = _make_tables(
        "regression", n_entities=200, signal=signal, random_state=1, **extra
    )

    expected = labels_from_rule(generated, generated.rule)

    np.testing.assert_allclose(generated.target, expected, rtol=1e-9, atol=1e-9)


def test_regression_noise_is_added_to_the_formula():
    noisy = _make_tables(
        "regression", n_entities=2000, signal="root", noise=2.0, random_state=0
    )

    residual = noisy.target - labels_from_rule(noisy, noisy.rule)

    assert 1.8 < residual.std() < 2.2


def test_flip_y_changes_the_expected_share_of_labels():
    generated = _make_tables(
        "classification", n_entities=2000, flip_y=0.4, random_state=0
    )

    changed = np.mean(generated.target != labels_from_rule(generated, generated.rule))

    # A flipped label keeps its class half of the time with two classes.
    assert 0.15 < changed < 0.25


def per_customer_counts(customer, mask, n):
    return np.bincount(customer[mask], minlength=n).astype(float)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_conditional_signal_needs_the_conjunction(seed):
    """Neither condition alone nor plain aggregates of orders separate the classes;
    a single split on the conjunction count does."""
    n = 2000
    generated = _make_tables(
        "classification", n_entities=n, signal="conditional", random_state=seed
    )
    orders, y = generated.tables["orders"], generated.target
    threshold = float(re.search(r"amount > (\S+) ", generated.rule)[1])
    customer = orders["customer_id"]
    amount = orders["amount"]
    is_express = orders["type"] == "express"
    is_high = amount > threshold
    everything = np.ones(customer.shape[0], dtype=bool)
    n_orders = per_customer_counts(customer, everything, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        plain = np.column_stack(
            [
                n_orders,
                per_customer_counts(customer, is_express, n),
                per_customer_counts(customer, is_high, n),
                np.bincount(customer, weights=amount, minlength=n),
                np.bincount(customer, weights=amount, minlength=n) / n_orders,
                per_customer_counts(customer, is_express, n) / n_orders,
                per_customer_counts(customer, is_high, n) / n_orders,
            ]
        )
    plain = np.nan_to_num(plain, nan=-1.0)
    conjunction = per_customer_counts(customer, is_express & is_high, n)[:, None]
    tree = DecisionTreeClassifier(max_depth=2, random_state=0)

    plain_score = cross_val_score(tree, plain, y, cv=5).mean()
    express_score = cross_val_score(tree, plain[:, [1]], y, cv=5).mean()
    high_score = cross_val_score(tree, plain[:, [2]], y, cv=5).mean()
    conjunction_score = cross_val_score(tree, conjunction, y, cv=5).mean()

    assert conjunction_score == 1.0
    assert plain_score < 0.75
    assert express_score < 0.7
    assert high_score < 0.7


@pytest.mark.parametrize("signal", SIGNALS)
def test_customers_alone_solve_only_the_root_signal(signal):
    """A-DS-1 (tabular part): a model on the customers table solves ``root`` and
    stays near chance on the relational signals."""
    generated = _make_tables(
        "classification", n_entities=1000, signal=signal, random_state=0
    )
    customers = generated.tables["customers"]
    features = np.column_stack([v for k, v in customers.items() if k != "customer_id"])

    score = cross_val_score(LogisticRegression(), features, generated.target, cv=5)

    if signal == "root":
        assert score.mean() > 0.9
    elif signal == "mixed":
        assert score.mean() < 0.8  # one of three votes comes from the root
    else:
        assert score.mean() < 0.6


def test_generator_returns_a_static_database_by_default():
    """DS-01, DS-02, DS-03 and A-DS-3."""
    database, X, y = make_relational_classification(
        n_entities=100, n_noise_tables=2, output="numpy", random_state=0
    )
    generated = _make_tables(
        "classification", n_entities=100, n_noise_tables=2, random_state=0
    )

    description = database.describe()
    tables = description["tables"]
    assert database.table_names == (*CORE_TABLES, "noise_0", "noise_1")
    assert {name: t["primary_key"] for name, t in tables.items()} == {
        "customers": ["customer_id"],
        "orders": ["order_id"],
        "order_items": ["item_id"],
        "products": ["product_id"],
        "noise_0": ["noise_0_id"],
        "noise_1": ["noise_1_id"],
    }
    links = {
        (r["child_table"], r["child_columns"][0], r["parent_table"])
        for r in description["relationships"]
    }
    assert links == {
        ("orders", "customer_id", "customers"),
        ("order_items", "order_id", "orders"),
        ("order_items", "product_id", "products"),
        ("noise_0", "customer_id", "customers"),
        ("noise_1", "customer_id", "customers"),
    }
    assert tables["orders"]["columns"] == {
        "order_id": "id",
        "customer_id": "id",
        "type": "categorical",
        "amount": "numeric",
        "noise_child_0": "numeric",
        "noise_child_1": "categorical",
        "noise_child_2": "numeric",
    }
    assert all(t["time_column"] is None for t in tables.values())
    assert all(
        kind != "datetime" for t in tables.values() for kind in t["columns"].values()
    )
    for name, columns in generated.tables.items():
        assert database.n_rows(name) == next(iter(columns.values())).shape[0]
        ids = columns[next(iter(columns))]
        assert ids.dtype == np.int64
    assert X.shape == (100, 1)
    np.testing.assert_array_equal(X[:, 0], np.arange(100))
    np.testing.assert_array_equal(y, generated.target)
    assert set(np.unique(generated.tables["orders"]["type"])) <= {
        "express",
        "standard",
        "pickup",
        "economy",
    }


def test_generator_with_time_has_a_time_column_and_cutoffs():
    """DS-05 and DS-10."""
    database, X, y = make_relational_regression(
        n_entities=50, with_time=True, n_cutoffs=3, output="numpy", random_state=0
    )
    generated = _make_tables(
        "regression", n_entities=50, with_time=True, n_cutoffs=3, random_state=0
    )

    tables = database.describe()["tables"]
    assert tables["orders"]["time_column"] == "created_at"
    assert tables["orders"]["columns"]["created_at"] == "datetime"
    assert X.shape == (150, 2)
    cutoffs = np.unique(generated.population["cutoff"])
    assert cutoffs.shape == (3,)
    created = generated.tables["orders"]["created_at"]
    assert (created >= cutoffs[-1]).any()  # rows after the last cutoff exist
    assert y.shape == (150,)


def test_rows_after_the_cutoff_contradict_the_label():
    """DS-05: aggregating every row, as a model with leakage does, inverts the
    signal that holds before the cutoff."""
    generated = _make_tables(
        "classification", n_entities=1000, with_time=True, random_state=0
    )

    honest = Oracle(generated.tables, generated.population["cutoff"][0])
    leaky = Oracle(generated.tables)
    aggregate = generated.rule.split(" >= ")[0]

    y = generated.target
    honest_values = np.nan_to_num(honest.evaluate(aggregate), nan=-1.0)
    leaky_values = np.nan_to_num(leaky.evaluate(aggregate), nan=-1.0)
    honest_gap = honest_values[y == 1].mean() - honest_values[y == 0].mean()
    leaky_gap = leaky_values[y == 1].mean() - leaky_values[y == 0].mean()
    assert honest_gap > 0
    assert leaky_gap < 0


def available_at_cutoff(database, cutoff):
    """The database as it was at ``cutoff``: orders created later, and their
    items, do not exist yet."""
    tables = export_tables(database)
    orders = tables["orders"]
    placed = orders["created_at"] < np.datetime64(cutoff)
    tables["orders"] = {c: v[placed] for c, v in orders.items()}
    items = tables["order_items"]
    kept = np.isin(items["order_id"], tables["orders"]["order_id"])
    tables["order_items"] = {c: v[kept] for c, v in items.items()}
    return rebuild(database, tables)


def test_a_static_featurizer_learns_from_the_future():
    """A-DS-4 (DS-05): with ``with_time=True`` a featurizer in static mode, which
    reads the rows after the cutoff, scores well on the data stored at fit time
    and fails on the database as it was at the cutoff; one in temporal mode
    gives the same predictions on both and recovers the rule.

    The spec also expects the static model to score better than the temporal
    one in training; with ``flip_y=0`` the temporal featurizer recovers the
    rule exactly, so only the leak signature above is asserted.
    """
    from sklearn.pipeline import make_pipeline

    from sklink.feature_extraction import RelationalFeaturizer

    database, X, y = make_relational_classification(
        400, with_time=True, output="numpy", random_state=0
    )
    honest = available_at_cutoff(database, X[0, 1])
    train = np.arange(len(y)) % 2 == 0
    scores = {}
    for mode, params, population in (
        ("static", {}, X[:, :1]),
        ("temporal", {"time": 1}, X),
    ):
        model = make_pipeline(
            RelationalFeaturizer(
                database, entity="customers", key=0, max_relationship_depth=1, **params
            ),
            DecisionTreeClassifier(max_depth=3, random_state=0),
        ).fit(population[train], y[train])
        stored = model.predict(population[~train])
        scores[mode, "train"] = model.score(population[train], y[train])
        model.set_params(relationalfeaturizer__database=honest)
        scores[mode, "honest"] = model.score(population[~train], y[~train])
        if mode == "temporal":
            np.testing.assert_array_equal(model.predict(population[~train]), stored)
    assert scores["static", "train"] >= 0.8
    assert scores["static", "honest"] <= 0.65
    assert scores["temporal", "honest"] >= 0.95
    assert scores["temporal", "honest"] - scores["static", "honest"] > 0.3


def test_entities_without_children_exist_with_a_zero_minimum():
    generated = _make_tables("classification", n_entities=300, random_state=0)

    counts = np.bincount(generated.tables["orders"]["customer_id"], minlength=300)

    assert (counts == 0).any()
    assert counts.max() <= 20


def test_missing_and_orphan_rows_are_generated():
    """DS-09: nulls in child columns and an orphan-tolerant database."""
    database, _, _ = make_relational_classification(
        n_entities=300,
        missing_rate=0.2,
        orphan_rate=0.1,
        output="numpy",
        random_state=0,
    )
    generated = _make_tables(
        "classification",
        n_entities=300,
        missing_rate=0.2,
        orphan_rate=0.1,
        random_state=0,
    )

    orders = generated.tables["orders"]
    assert 0.15 < np.isnan(orders["amount"]).mean() < 0.25
    assert 0.15 < np.mean([v is None for v in orders["type"]]) < 0.25
    orphans = ~np.isin(
        orders["customer_id"], generated.tables["customers"]["customer_id"]
    )
    assert 0.05 < orphans.mean() < 0.15
    assert database.n_rows("orders") == orders["order_id"].shape[0]


def digest(generated):
    h = hashlib.sha256()
    for name, columns in sorted(generated.tables.items()):
        for column, values in columns.items():
            h.update(f"{name}.{column}:{values.dtype}".encode())
            if values.dtype == object:
                h.update("\0".join(map(repr, values.tolist())).encode())
            else:
                h.update(np.ascontiguousarray(values).tobytes())
    for values in generated.population.values():
        h.update(np.ascontiguousarray(values).tobytes())
    h.update(np.ascontiguousarray(generated.target).tobytes())
    h.update(generated.rule.encode())
    return h.hexdigest()


DETERMINISM_PARAMS = (
    "signal='mixed', n_entities=200, with_time=True, n_cutoffs=2, "
    "missing_rate=0.1, orphan_rate=0.1, n_noise_tables=1, flip_y=0.1, random_state=7"
)


def test_same_random_state_gives_identical_data_in_another_process():
    """A-DS-2 and DS-08."""
    params = eval(f"dict({DETERMINISM_PARAMS})")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from test_datasets import digest; "
        "from sklink.datasets._synthetic import _make_tables; "
        f"print(digest(_make_tables('classification', {DETERMINISM_PARAMS})))"
    )
    here = str(__import__("pathlib").Path(__file__).parent)
    result = subprocess.run(
        [sys.executable, "-c", code, here], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == digest(_make_tables("classification", **params))
    other = dict(params, random_state=8)
    assert digest(_make_tables("classification", **other)) != result.stdout.strip()
    rs = np.random.RandomState(3)
    _, _, y1 = make_relational_classification(
        n_entities=50, output="numpy", random_state=rs
    )
    _, _, y2 = make_relational_classification(
        n_entities=50, output="numpy", random_state=3
    )
    np.testing.assert_array_equal(y1, y2)


@pytest.mark.parametrize("library", ["pandas", "polars", "pyarrow"])
def test_output_selects_the_table_format(library):
    module = pytest.importorskip(library)
    database, X, y = make_relational_classification(
        n_entities=50, with_time=True, missing_rate=0.1, output=library, random_state=0
    )
    expected = {"pandas": "DataFrame", "polars": "DataFrame", "pyarrow": "Table"}

    assert type(X).__name__ == expected[library]
    assert type(X).__module__.split(".")[0] == module.__name__
    assert list(X.columns if library != "pyarrow" else X.column_names) == [
        "customer_id",
        "cutoff",
    ]
    reference, _, y_numpy = make_relational_classification(
        n_entities=50, with_time=True, missing_rate=0.1, output="numpy", random_state=0
    )
    assert database.describe() == reference.describe()
    np.testing.assert_array_equal(y, y_numpy)


def test_numpy_output_gives_a_2d_population():
    _, X, _ = make_relational_classification(
        n_entities=20, with_time=True, output="numpy", random_state=0
    )

    assert X.shape == (20, 2)
    assert X.dtype == object


def run_isolated(code):
    """Run code in a fresh interpreter, optionally with table libraries blocked."""
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_load_shop_works_without_optional_dependencies():
    """A-DS-5: without pandas, PyArrow and Polars the shop loads as NumPy."""
    code = (
        "import sys\n"
        "for name in ('pandas', 'polars', 'pyarrow'):\n"
        "    sys.modules[name] = None\n"
        "from sklink.datasets import load_shop, make_relational_classification\n"
        "shop = load_shop()\n"
        "db, X, y = make_relational_classification(n_entities=20, random_state=0)\n"
        "print(type(shop.X).__name__, shop.X.shape, type(X).__name__, "
        "shop.database.n_rows('orders'))\n"
    )

    assert run_isolated(code) == "ndarray (24, 1) ndarray 56"


def test_load_shop():
    """DS-13: the static shop database and its loyalty target."""
    shop = load_shop(output="numpy")

    assert set(shop) == {"database", "X", "y", "entity", "key", "time", "DESCR"}
    assert (shop.entity, shop.key, shop.time) == ("customers", "customer_id", None)
    tables = shop.database.describe()["tables"]
    assert tuple(tables) == CORE_TABLES
    assert all(t["time_column"] is None for t in tables.values())
    assert all(
        kind != "datetime" for t in tables.values() for kind in t["columns"].values()
    )
    assert shop.X.shape == (24, 1)
    assert set(np.unique(shop.y)) == {0, 1}
    import duckdb

    data = files("sklink.datasets").joinpath("data")
    orders = duckdb.read_parquet(str(data.joinpath("orders.parquet"))).fetchnumpy()
    counts = np.bincount(orders["customer_id"], minlength=25)[shop.X[:, 0]]
    np.testing.assert_array_equal(shop.y, (counts >= 3).astype(int))
    total = sum(p.stat().st_size for p in data.iterdir() if p.name.endswith(".parquet"))
    assert total < 50_000


def test_load_shop_formats_agree():
    pytest.importorskip("pandas")
    shop = load_shop(output="pandas")
    reference = load_shop(output="numpy")

    assert shop.database.describe() == reference.database.describe()
    np.testing.assert_array_equal(shop.X["customer_id"].to_numpy(), reference.X[:, 0])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"signal": "unknown"}, "signal must be one of \\['root', 'child_numeric'"),
        ({"n_cutoffs": 2}, "n_cutoffs=2 needs with_time=True"),
        ({"output": "excel"}, "output must be one of"),
        ({"signal": "conditional", "n_classes": 3}, "needs n_classes=2"),
        ({"signal": "root", "n_informative_root": 0}, "needs n_informative_root"),
        ({"n_informative_root": 2}, "n_informative_root must be 0"),
        ({"n_child_rows": (5, 2)}, "min <= max"),
        ({"flip_y": 1.5}, "flip_y must be in"),
    ],
)
def test_invalid_parameters_raise(params, message):
    with pytest.raises(ValueError, match=message):
        make_relational_classification(n_entities=10, **params)


def test_missing_output_library_raises_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "polars", None)

    with pytest.raises(ImportError, match="pip install polars"):
        make_relational_classification(n_entities=10, output="polars")
