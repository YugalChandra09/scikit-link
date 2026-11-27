"""Synthetic relational datasets whose label follows a known rule."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sklink import Database

__all__ = ["make_relational_classification", "make_relational_regression"]

Signal = Literal[
    "root", "child_numeric", "child_categorical", "conditional", "multihop", "mixed"
]
Output = Literal["auto", "pandas", "polars", "pyarrow", "numpy"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Columns = dict[str, NDArray[Any]]

SIGNALS: tuple[str, ...] = (
    "root",
    "child_numeric",
    "child_categorical",
    "conditional",
    "multihop",
    "mixed",
)
OUTPUTS: tuple[str, ...] = ("auto", "pandas", "polars", "pyarrow", "numpy")

ORDER_TYPES = ("express", "standard", "pickup", "economy")
_EXPRESS, _STANDARD, _PICKUP, _ECONOMY = 0, 1, 2, 3
CATEGORIES = ("books", "clothing", "electronics", "garden", "grocery", "toys")
_TOYS = 5
NOISE_LEVELS = ("alpha", "beta", "gamma", "delta")
_PRODUCTS_PER_CATEGORY = 10
# Conditional signal: high amounts lie above this value, low amounts below it.
_AMOUNT_SPLIT = 100.0
_HIGH_AMOUNT_RATE = 0.4
_START = np.datetime64("2024-01-01T00:00:00", "us")
_PERIOD_SECONDS = 90 * 86_400
# With ``with_time=True`` the rows after a cutoff outnumber the rows before it.
_FUTURE_ROWS_FACTOR = 2

_PRIMARY_KEYS = {
    "customers": "customer_id",
    "orders": "order_id",
    "order_items": "item_id",
    "products": "product_id",
}
_RELATIONSHIPS = [
    ("orders.customer_id", "customers.customer_id"),
    ("order_items.order_id", "orders.order_id"),
    ("order_items.product_id", "products.product_id"),
]


# --------------------------------------------------------------------- output
def _resolve_output(output: str) -> str:
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {list(OUTPUTS)}, got {output!r}.")
    if output == "auto":
        return "pandas" if importlib.util.find_spec("pandas") is not None else "numpy"
    _require(output)
    return output


def _require(library: str) -> None:
    if library != "numpy" and importlib.util.find_spec(library) is None:
        raise ImportError(
            f"output={library!r} requires {library}, which is not installed. "
            f"Install it with `pip install {library}` or choose another output."
        )


def _to_frame(columns: Columns, output: str) -> Any:
    """Convert a table held as ``{column: 1-D array}`` to the requested format."""
    if output == "numpy":
        return dict(columns)
    if output == "pandas":
        import pandas as pd

        return pd.DataFrame(columns)
    if output == "polars":
        import polars as pl

        series = []
        for name, values in columns.items():
            if values.dtype == object:
                series.append(pl.Series(name, values.tolist(), dtype=pl.String))
            elif values.dtype.kind == "f":
                series.append(pl.Series(name, values, nan_to_null=True))
            else:
                series.append(pl.Series(name, values))
        return pl.DataFrame(series)
    import pyarrow as pa

    arrays = {}
    for name, values in columns.items():
        if values.dtype == object:
            arrays[name] = pa.array(values.tolist(), type=pa.string())
        else:
            arrays[name] = pa.array(values, from_pandas=values.dtype.kind == "f")
    return pa.table(arrays)


def _to_population(columns: Columns, output: str) -> Any:
    """Convert the population table; ``numpy`` gives a 2-D array."""
    if output != "numpy":
        return _to_frame(columns, output)
    values = list(columns.values())
    if len({v.dtype for v in values}) == 1:
        return np.column_stack(values)
    array = np.empty((values[0].shape[0], len(values)), dtype=object)
    for j, v in enumerate(values):
        array[:, j] = v.astype(object)
    return array


def _build_database(
    tables: dict[str, Columns], *, output: str, with_time: bool, orphans: bool
) -> Database:
    """Wrap the generated tables in a :class:`sklink.Database`."""
    from sklink import Database

    primary_keys = {name: _PRIMARY_KEYS.get(name, f"{name}_id") for name in tables}
    relationships = list(_RELATIONSHIPS)
    relationships += [
        (f"{name}.customer_id", "customers.customer_id")
        for name in tables
        if name not in _PRIMARY_KEYS
    ]
    return Database(
        tables={name: _to_frame(cols, output) for name, cols in tables.items()},
        primary_keys=primary_keys,
        relationships=relationships,
        time_columns={"orders": "created_at"} if with_time else None,
        orphans="ignore" if orphans else "error",
    )


# ---------------------------------------------------------------- rule format
def _fmt(value: float) -> str:
    """Format a number so that ``float(text) == value``."""
    if isinstance(value, int | np.integer):
        return str(int(value))
    return repr(float(value))


def _quote(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _condition(column: str, operator: str, value: float | str) -> str:
    literal = _quote(value) if isinstance(value, str) else _fmt(value)
    return f"{column} {operator} {literal}"


def _filtered(path: str, conditions: list[tuple[str, str, float | str]]) -> str:
    """Render ``path[cond & cond]`` with conditions sorted by column and operator."""
    ordered = sorted(conditions, key=lambda c: (c[0], c[1]))
    return f"{path}[{' & '.join(_condition(*c) for c in ordered)}]"


def _linear(weights: FloatArray) -> str:
    text = ""
    for j, weight in enumerate(weights):
        term = f"{_fmt(abs(float(weight)))} * x_root_{j}"
        if j == 0:
            text = f"-{term}" if weight < 0 else term
        else:
            text += f" - {term}" if weight < 0 else f" + {term}"
    return text


def _class_rule(aggregate: str, thresholds: list[float]) -> str:
    if len(thresholds) == 1:
        return f"{aggregate} >= {_fmt(thresholds[0])}"
    return f"digitize({aggregate}, [{', '.join(_fmt(t) for t in thresholds)}])"


# ----------------------------------------------------------------- thresholds
def _nice_between(low: float, high: float) -> float:
    """Shortest decimal strictly between ``low`` and ``high``.

    A margin keeps the threshold away from both values, so that an aggregate
    recomputed with another summation order lands on the same side.
    """
    for digits in range(16):
        scale = 10.0**digits
        candidate = (math.floor(low * scale) + 1) / scale
        margin = 1e-9 * max(1.0, abs(candidate))
        if low + margin < candidate < high - margin:
            return candidate
    return (low + high) / 2


def _class_thresholds(
    values: FloatArray, n_classes: int, *, integer: bool, what: str
) -> list[float]:
    """Thresholds that split ``values`` into ``n_classes`` balanced classes.

    Missing values (NaN) sort below every threshold, so they fall in class 0.
    """
    filled = np.where(np.isnan(values), -np.inf, values)
    unique, counts = np.unique(filled, return_counts=True)
    below = np.concatenate([[0], np.cumsum(counts)[:-1]])
    thresholds: list[float] = []
    previous = 0
    for j in range(1, n_classes):
        candidates = np.arange(previous + 1, unique.size)
        if candidates.size == 0:
            raise ValueError(
                f"Cannot form {n_classes} classes from {what}: it takes too few "
                "distinct values. Use more entities, more child rows or fewer classes."
            )
        target = j * filled.size / n_classes
        index = int(candidates[np.argmin(np.abs(below[candidates] - target))])
        high = float(unique[index])
        low = float(unique[index - 1])
        if integer:
            thresholds.append(int(high))
        else:
            if low == -np.inf:
                low = high - max(1.0, abs(high))
            thresholds.append(_nice_between(low, high))
        previous = index
    return thresholds


def _digitize(values: FloatArray, thresholds: list[float]) -> IntArray:
    label = np.zeros(values.shape[0], dtype=np.int64)
    for threshold in thresholds:
        label += np.greater_equal(
            values,
            threshold,
            where=~np.isnan(values),
            out=np.zeros(values.shape[0], dtype=bool),
        )
    return label


# ------------------------------------------------------------------- config
@dataclass(frozen=True)
class _Config:
    task: Literal["classification", "regression"]
    n_entities: int
    child_rows: tuple[int, int]
    signal: str
    n_classes: int
    n_informative_root: int
    n_noise_root: int
    n_noise_child: int
    n_noise_tables: int
    flip_y: float
    class_sep: float
    noise: float
    with_time: bool
    n_cutoffs: int
    missing_rate: float
    orphan_rate: float


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def _check_float(
    name: str, value: Any, low: float, high: float, *, high_open: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    number = float(value)
    if not (low <= number and (number < high if high_open else number <= high)):
        bracket = ")" if high_open else "]"
        raise ValueError(f"{name} must be in [{low}, {high}{bracket}, got {number}.")
    return number


def _make_config(
    *,
    task: Literal["classification", "regression"],
    n_entities: int = 1000,
    n_child_rows: int | tuple[int, int] = (0, 20),
    signal: str = "child_categorical",
    n_classes: int = 2,
    n_informative_root: int | None = None,
    n_noise_root: int = 2,
    n_noise_child: int = 3,
    n_noise_tables: int = 0,
    flip_y: float = 0.0,
    class_sep: float = 1.0,
    noise: float = 0.0,
    with_time: bool = False,
    n_cutoffs: int = 1,
    missing_rate: float = 0.0,
    orphan_rate: float = 0.0,
) -> _Config:
    if signal not in SIGNALS:
        raise ValueError(f"signal must be one of {list(SIGNALS)}, got {signal!r}.")
    n_entities = _check_int("n_entities", n_entities, 1)
    if isinstance(n_child_rows, tuple):
        if len(n_child_rows) != 2:
            raise ValueError("n_child_rows must be an integer or a (min, max) pair.")
        low = _check_int("n_child_rows[0]", n_child_rows[0], 0)
        high = _check_int("n_child_rows[1]", n_child_rows[1], 0)
        if low > high:
            raise ValueError(
                f"n_child_rows must satisfy min <= max, got {n_child_rows}."
            )
    else:
        low = high = _check_int("n_child_rows", n_child_rows, 0)
    n_classes = _check_int("n_classes", n_classes, 2)
    if n_classes > 2 and signal in ("conditional", "mixed"):
        raise ValueError(
            f"signal={signal!r} defines a binary rule and needs n_classes=2, "
            f"got {n_classes}."
        )
    uses_root = signal in ("root", "mixed")
    if n_informative_root is None:
        n_informative_root = 2 if uses_root else 0
    n_informative_root = _check_int("n_informative_root", n_informative_root, 0)
    if uses_root and n_informative_root == 0:
        raise ValueError(f"signal={signal!r} needs n_informative_root >= 1, got 0.")
    if not uses_root and n_informative_root > 0:
        raise ValueError(
            f"signal={signal!r} does not use the customers columns, so "
            f"n_informative_root must be 0, got {n_informative_root}."
        )
    if not isinstance(with_time, bool):
        raise TypeError(f"with_time must be a bool, got {type(with_time).__name__}.")
    n_cutoffs = _check_int("n_cutoffs", n_cutoffs, 1)
    if n_cutoffs > 1 and not with_time:
        raise ValueError(
            f"n_cutoffs={n_cutoffs} needs with_time=True: several cutoffs per "
            "entity only exist in temporal mode."
        )
    return _Config(
        task=task,
        n_entities=n_entities,
        child_rows=(low, high),
        signal=signal,
        n_classes=n_classes,
        n_informative_root=n_informative_root,
        n_noise_root=_check_int("n_noise_root", n_noise_root, 0),
        n_noise_child=_check_int("n_noise_child", n_noise_child, 0),
        n_noise_tables=_check_int("n_noise_tables", n_noise_tables, 0),
        flip_y=_check_float("flip_y", flip_y, 0.0, 1.0),
        class_sep=_check_float("class_sep", class_sep, 0.0, math.inf),
        noise=_check_float("noise", noise, 0.0, math.inf),
        with_time=with_time,
        n_cutoffs=n_cutoffs,
        missing_rate=_check_float(
            "missing_rate", missing_rate, 0.0, 1.0, high_open=True
        ),
        orphan_rate=_check_float("orphan_rate", orphan_rate, 0.0, 1.0, high_open=True),
    )


# ---------------------------------------------------------------- generation
def _sigmoid(x: FloatArray) -> FloatArray:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


@dataclass
class _Drives:
    """Per-entity shifts that steer how child rows are generated."""

    express: FloatArray
    pickup: FloatArray
    amount: FloatArray
    arrange: FloatArray
    toys: FloatArray


def _drives(cfg: _Config, latent: dict[str, FloatArray]) -> _Drives:
    zero = np.zeros(cfg.n_entities)
    signal = cfg.signal
    return _Drives(
        express=2.0 * latent["child"] if signal == "child_categorical" else zero,
        pickup=2.0 * latent["child"] if signal == "mixed" else zero,
        amount=0.6 * latent["child"] if signal == "child_numeric" else zero,
        arrange=3.0 * latent["cond"] if signal in ("conditional", "mixed") else zero,
        toys=2.0 * latent["child"] if signal == "multihop" else zero,
    )


@dataclass
class _Orders:
    """Columns of ``orders`` and ``order_items`` accumulated over periods."""

    customer: list[IntArray] = field(default_factory=list)
    type_code: list[IntArray] = field(default_factory=list)
    amount: list[FloatArray] = field(default_factory=list)
    created_at: list[NDArray[np.datetime64]] = field(default_factory=list)
    noise: list[list[NDArray[Any]]] = field(default_factory=list)
    item_order: list[IntArray] = field(default_factory=list)
    item_product: list[IntArray] = field(default_factory=list)
    item_quantity: list[IntArray] = field(default_factory=list)
    n_orders: int = 0

    def column(self, name: str) -> NDArray[Any]:
        return np.concatenate(getattr(self, name))


def _child_counts(rng: np.random.Generator, cfg: _Config, factor: int = 1) -> IntArray:
    low, high = cfg.child_rows
    return factor * rng.integers(low, high + 1, size=cfg.n_entities)


def _with_missing(
    rng: np.random.Generator, values: NDArray[Any], rate: float
) -> NDArray[Any]:
    if rate == 0.0:
        return values
    mask = rng.random(values.shape[0]) < rate
    return np.where(mask, np.nan if values.dtype.kind == "f" else -1, values)


def _with_orphans(
    rng: np.random.Generator, customer: IntArray, n_entities: int, rate: float
) -> IntArray:
    """Point a fraction ``rate`` of rows to customer ids that do not exist."""
    if rate == 0.0:
        return customer
    mask = rng.random(customer.shape[0]) < rate
    missing_ids = n_entities + rng.integers(0, n_entities, size=customer.shape[0])
    return np.where(mask, missing_ids, customer)


def _add_orders(
    rng: np.random.Generator,
    cfg: _Config,
    orders: _Orders,
    drives: _Drives,
    counts: IntArray,
    products: dict[str, IntArray],
    start: np.datetime64 | None,
) -> None:
    """Generate one period of orders and order items, vectorized over rows."""
    n = cfg.n_entities
    customer = np.repeat(np.arange(n, dtype=np.int64), counts)
    m = customer.shape[0]

    base_express = 0.4 if cfg.signal in ("conditional", "mixed") else 0.25
    is_express = (
        rng.random(m) < _sigmoid(_logit(base_express) + drives.express)[customer]
    )
    pickup = _sigmoid(_logit(1 / 3) + drives.pickup)[customer]
    u = rng.random(m)
    other = np.where(
        u < pickup,
        _PICKUP,
        np.where(u < pickup + (1 - pickup) / 2, _STANDARD, _ECONOMY),
    )
    type_code = np.where(is_express, _EXPRESS, other).astype(np.int64)

    if cfg.signal in ("conditional", "mixed"):
        # How many orders are high-amount is independent of the label; only
        # whether they coincide with express orders depends on it.
        n_high = np.bincount(
            customer, weights=rng.random(m) < _HIGH_AMOUNT_RATE, minlength=n
        )
        key = drives.arrange[customer] * np.where(is_express, 1.0, -1.0) + rng.gumbel(
            size=m
        )
        order = np.lexsort((-key, customer))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rank = np.empty(m, dtype=np.int64)
        rank[order] = np.arange(m) - starts[customer]
        high = rank < n_high[customer]
        size = np.abs(rng.normal(0.0, 0.5, size=m))
        amount = np.where(
            high,
            np.maximum(np.round(_AMOUNT_SPLIT * np.exp(size), 2), _AMOUNT_SPLIT + 0.01),
            np.minimum(
                np.round(_AMOUNT_SPLIT * np.exp(-size), 2), _AMOUNT_SPLIT - 0.01
            ),
        )
    else:
        location = math.log(60.0) + drives.amount[customer]
        amount = np.round(np.exp(location + 0.4 * rng.normal(size=m)), 2)

    noise: list[NDArray[Any]] = []
    for j in range(cfg.n_noise_child):
        if j % 2 == 0:
            noise.append(np.round(rng.normal(size=m), 3))
        else:
            noise.append(rng.integers(0, len(NOISE_LEVELS), size=m))

    n_items = rng.integers(1, 5, size=m)
    item_order = np.repeat(np.arange(m, dtype=np.int64), n_items)
    k = item_order.shape[0]
    p_toys = _sigmoid(_logit(1 / len(CATEGORIES)) + drives.toys)[customer[item_order]]
    is_toys = rng.random(k) < p_toys
    toys, others = products["toys"], products["others"]
    item_product = np.where(
        is_toys,
        toys[rng.integers(0, toys.shape[0], size=k)],
        others[rng.integers(0, others.shape[0], size=k)],
    )
    item_quantity = rng.integers(1, 4, size=k)

    rate = cfg.missing_rate
    amount = _with_missing(rng, amount, rate)
    type_code = _with_missing(rng, type_code, rate)
    noise = [_with_missing(rng, column, rate) for column in noise]
    customer = _with_orphans(rng, customer, n, cfg.orphan_rate)

    orders.customer.append(customer)
    orders.type_code.append(type_code)
    orders.amount.append(amount)
    orders.noise.append(noise)
    if start is not None:
        offsets = rng.integers(0, _PERIOD_SECONDS, size=m).astype("timedelta64[s]")
        orders.created_at.append(start + offsets)
    orders.item_order.append(item_order + orders.n_orders)
    orders.item_product.append(item_product)
    orders.item_quantity.append(item_quantity)
    orders.n_orders += m


# ---------------------------------------------------------------- aggregates
class _Aggregates:
    """Per-entity aggregates over the rows created before an optional cutoff."""

    def __init__(
        self,
        orders: _Orders,
        product_category: IntArray,
        n_entities: int,
        cutoff: np.datetime64 | None,
    ) -> None:
        self.n = n_entities
        self.customer = orders.column("customer")
        self.type_code = orders.column("type_code")
        self.amount = orders.column("amount")
        self.valid = self.customer < n_entities
        if cutoff is not None:
            self.valid &= orders.column("created_at") < cutoff
        item_order = orders.column("item_order")
        self.item_valid = self.valid[item_order]
        self.item_customer = self.customer[item_order]
        self.item_category = product_category[orders.column("item_product")]

    def _count(self, mask: NDArray[np.bool_]) -> FloatArray:
        mask = mask & self.valid
        return np.bincount(self.customer[mask], minlength=self.n).astype(np.float64)

    def _ratio(self, numerator: FloatArray, denominator: FloatArray) -> FloatArray:
        out = np.full(self.n, np.nan)
        np.divide(numerator, denominator, out=out, where=denominator > 0)
        return out

    def count_orders(self) -> FloatArray:
        return self._count(np.ones_like(self.valid))

    def count_type(self, code: int) -> FloatArray:
        return self._count(self.type_code == code)

    def proportion_type(self, code: int) -> FloatArray:
        return self._ratio(self.count_type(code), self.count_orders())

    def count_conditional(self, threshold: float) -> FloatArray:
        high = np.greater(
            self.amount,
            threshold,
            where=~np.isnan(self.amount),
            out=np.zeros(self.amount.shape[0], dtype=bool),
        )
        return self._count(high & (self.type_code == _EXPRESS))

    def sum_amount(self) -> FloatArray:
        mask = self.valid & ~np.isnan(self.amount)
        return np.bincount(
            self.customer[mask], weights=self.amount[mask], minlength=self.n
        )

    def mean_amount(self) -> FloatArray:
        present = self._count(~np.isnan(self.amount))
        return self._ratio(self.sum_amount(), present)

    def count_items_toys(self) -> FloatArray:
        mask = self.item_valid & (self.item_category == _TOYS)
        return np.bincount(self.item_customer[mask], minlength=self.n).astype(
            np.float64
        )

    def proportion_items_toys(self) -> FloatArray:
        total = np.bincount(self.item_customer[self.item_valid], minlength=self.n)
        return self._ratio(self.count_items_toys(), total.astype(np.float64))


def _amount_threshold(amount: FloatArray) -> float:
    """Value between the largest low amount and the smallest high amount."""
    low = amount[amount < _AMOUNT_SPLIT]
    high = amount[amount > _AMOUNT_SPLIT]
    if low.size == 0 or high.size == 0:
        return _AMOUNT_SPLIT
    return _nice_between(float(low.max()), float(high.min()))


_TYPE_PATH = "orders"
_ITEMS_PATH = "orders.order_items.products"


@dataclass
class _Rule:
    """The generating rule: evaluates the label or target at a cutoff."""

    text: str
    evaluate: Callable[[_Aggregates], NDArray[Any]]


def _root_score(x: FloatArray, weights: FloatArray) -> FloatArray:
    score: FloatArray = weights[0] * x[:, 0]
    for j in range(1, weights.shape[0]):
        score = score + weights[j] * x[:, j]
    return score


def _fit_rule(
    cfg: _Config, agg: _Aggregates, root: FloatArray, weights: FloatArray
) -> _Rule:
    """Choose the rule's thresholds from the data seen at the first cutoff."""
    signal = cfg.signal
    linear = _linear(weights)
    express = _filtered(_TYPE_PATH, [("type", "==", "express")])
    pickup = _filtered(_TYPE_PATH, [("type", "==", "pickup")])
    toys = _filtered(_ITEMS_PATH, [("category", "==", "toys")])
    threshold = _amount_threshold(agg.amount[agg.valid])
    conditional = _filtered(
        _TYPE_PATH, [("type", "==", "express"), ("amount", ">", threshold)]
    )

    if cfg.task == "regression":
        parts: dict[str, tuple[str, Callable[[_Aggregates], FloatArray]]] = {
            "root": (linear, lambda a: root),
            "child_numeric": ("sum(orders.amount)", _Aggregates.sum_amount),
            "child_categorical": (
                f"count({express})",
                lambda a: a.count_type(_EXPRESS),
            ),
            "conditional": (
                f"count({conditional})",
                lambda a: a.count_conditional(threshold),
            ),
            "multihop": (f"count({toys})", _Aggregates.count_items_toys),
            "mixed": (
                f"{linear} + count({pickup}) + count({conditional})",
                lambda a: root + a.count_type(_PICKUP) + a.count_conditional(threshold),
            ),
        }
        text, function = parts[signal]
        return _Rule(text, function)

    components: dict[str, tuple[str, Callable[[_Aggregates], FloatArray], bool]] = {
        "root": (linear, lambda a: root, False),
        "child_numeric": ("mean(orders.amount)", _Aggregates.mean_amount, False),
        "child_categorical": (
            f"proportion({express})",
            lambda a: a.proportion_type(_EXPRESS),
            False,
        ),
        "conditional": (
            f"count({conditional})",
            lambda a: a.count_conditional(threshold),
            True,
        ),
        "multihop": (f"proportion({toys})", _Aggregates.proportion_items_toys, False),
        "pickup": (
            f"proportion({pickup})",
            lambda a: a.proportion_type(_PICKUP),
            False,
        ),
    }

    def fitted(
        name: str, n_classes: int
    ) -> tuple[str, Callable[[_Aggregates], IntArray]]:
        text, function, integer = components[name]
        thresholds = _class_thresholds(
            function(agg), n_classes, integer=integer, what=text
        )
        return _class_rule(text, thresholds), lambda a: _digitize(
            function(a), thresholds
        )

    if signal != "mixed":
        text, label = fitted(signal, cfg.n_classes)
        return _Rule(text, label)
    rules = [fitted(name, 2) for name in ("root", "pickup", "conditional")]

    def vote(a: _Aggregates) -> IntArray:
        votes = sum(rule(a) for _, rule in rules)
        return (np.asarray(votes) >= 2).astype(np.int64)

    return _Rule(" + ".join(f"({text})" for text, _ in rules) + " >= 2", vote)


@dataclass
class _Generated:
    tables: dict[str, Columns]
    population: Columns
    target: NDArray[Any]
    rule: str


def _labels(levels: tuple[str, ...], codes: NDArray[Any]) -> NDArray[np.object_]:
    lookup: NDArray[np.object_] = np.array([*levels, None], dtype=object)
    return np.asarray(lookup[codes], dtype=object)


def _make_tables(
    task: Literal["classification", "regression"] = "classification",
    *,
    random_state: Any = None,
    **params: Any,
) -> _Generated:
    """Validate the parameters and generate the raw NumPy tables.

    It takes the parameters of the public generators (``output`` and
    ``return_rule`` excepted) and does not build a :class:`sklink.Database`.
    """
    return _generate(_make_config(task=task, **params), random_state)


def _generate(cfg: _Config, random_state: Any) -> _Generated:
    """Generate the tables, the population and the target as NumPy columns."""
    # scikit-learn is imported here: importing it loads pandas when installed.
    from sklearn.utils import check_random_state

    seed = check_random_state(random_state).randint(np.iinfo(np.int32).max)
    rng = np.random.default_rng(seed)
    n = cfg.n_entities
    k = cfg.n_classes

    # Latent drives. A classification class is drawn first, then turned into a
    # shift of size ``class_sep``; the label is recomputed from the data.
    def latent() -> FloatArray:
        if cfg.task == "regression":
            return rng.normal(size=n)
        z = rng.integers(0, k, size=n)
        return cfg.class_sep * (2.0 * z / (k - 1) - 1.0) + 0.25 * rng.normal(size=n)

    latents = {"root": latent(), "child": latent(), "cond": latent()}

    customers: Columns = {"customer_id": np.arange(n, dtype=np.int64)}
    weights = np.zeros(0)
    x_root = np.zeros((n, 0))
    if cfg.n_informative_root:
        magnitude = np.round(rng.uniform(0.5, 2.0, size=cfg.n_informative_root), 1)
        sign = np.where(rng.random(cfg.n_informative_root) < 0.5, -1.0, 1.0)
        weights = magnitude * sign
        x_root = rng.normal(size=(n, cfg.n_informative_root))
        if cfg.task == "classification":
            direction = weights / np.sqrt(np.sum(weights**2))
            x_root = x_root + latents["root"][:, None] * direction[None, :]
        for j in range(cfg.n_informative_root):
            customers[f"x_root_{j}"] = x_root[:, j]
    for j in range(cfg.n_noise_root):
        customers[f"noise_root_{j}"] = rng.normal(size=n)
    root = _root_score(x_root, weights) if weights.size else np.zeros(n)

    category = rng.permutation(
        np.repeat(np.arange(len(CATEGORIES)), _PRODUCTS_PER_CATEGORY)
    )
    n_products = category.shape[0]
    product_ids = np.arange(n_products, dtype=np.int64)
    products: Columns = {
        "product_id": product_ids,
        "category": _labels(CATEGORIES, category),
        "price": np.asarray(
            np.round(np.exp(math.log(20.0) + 0.7 * rng.normal(size=n_products)), 2),
            dtype=np.float64,
        ),
    }
    by_category = {
        "toys": product_ids[category == _TOYS],
        "others": product_ids[category != _TOYS],
    }

    orders = _Orders()
    cutoffs: list[np.datetime64 | None] = [None]
    if cfg.with_time:
        period = np.timedelta64(_PERIOD_SECONDS, "s")
        cutoffs = [_START + (j + 1) * period for j in range(cfg.n_cutoffs)]
    start = _START if cfg.with_time else None
    _add_orders(
        rng,
        cfg,
        orders,
        _drives(cfg, latents),
        _child_counts(rng, cfg),
        by_category,
        start,
    )

    rule: _Rule | None = None
    targets: list[NDArray[Any]] = []
    for cutoff in cutoffs:
        agg = _Aggregates(orders, category, n, cutoff)
        if rule is None:
            rule = _fit_rule(cfg, agg, root, weights)
        target = rule.evaluate(agg)
        if cfg.task == "classification":
            flip = rng.random(n) < cfg.flip_y
            target = np.where(flip, rng.integers(0, k, size=n), target)
            # Rows after the cutoff contradict the label: they follow the
            # pattern of the opposite class.
            opposite = cfg.class_sep * (2.0 * (k - 1 - target) / (k - 1) - 1.0)
        else:
            target = target.astype(np.float64)
            if cfg.noise:
                target = target + cfg.noise * rng.normal(size=n)
            spread = float(np.std(target))
            centered = target - float(np.mean(target))
            opposite = -centered / spread if spread > 0 else np.zeros(n)
        targets.append(target)
        if cutoff is not None:
            drives = _drives(cfg, {"child": opposite, "cond": opposite})
            counts = _child_counts(rng, cfg, _FUTURE_ROWS_FACTOR)
            _add_orders(rng, cfg, orders, drives, counts, by_category, cutoff)
    assert rule is not None

    n_orders = orders.n_orders
    order_columns: Columns = {
        "order_id": np.arange(n_orders, dtype=np.int64),
        "customer_id": orders.column("customer"),
        "type": _labels(ORDER_TYPES, orders.column("type_code")),
        "amount": orders.column("amount"),
    }
    for j in range(cfg.n_noise_child):
        values = np.concatenate([period[j] for period in orders.noise])
        name = f"noise_child_{j}"
        order_columns[name] = values if j % 2 == 0 else _labels(NOISE_LEVELS, values)
    if cfg.with_time:
        order_columns["created_at"] = orders.column("created_at")
    item_order = orders.column("item_order")
    tables: dict[str, Columns] = {
        "customers": customers,
        "orders": order_columns,
        "order_items": {
            "item_id": np.arange(item_order.shape[0], dtype=np.int64),
            "order_id": item_order,
            "product_id": orders.column("item_product"),
            "quantity": orders.column("item_quantity"),
        },
        "products": products,
    }
    for t in range(cfg.n_noise_tables):
        counts = _child_counts(rng, cfg)
        customer = np.repeat(np.arange(n, dtype=np.int64), counts)
        size = customer.shape[0]
        name = f"noise_{t}"
        tables[name] = {
            f"{name}_id": np.arange(size, dtype=np.int64),
            "customer_id": _with_orphans(rng, customer, n, cfg.orphan_rate),
            "value_num": _with_missing(
                rng, np.round(rng.normal(size=size), 3), cfg.missing_rate
            ),
            "value_cat": _labels(
                NOISE_LEVELS,
                _with_missing(
                    rng, rng.integers(0, len(NOISE_LEVELS), size=size), cfg.missing_rate
                ),
            ),
        }

    population: Columns = {
        "customer_id": np.tile(np.arange(n, dtype=np.int64), len(cutoffs))
    }
    if cfg.with_time:
        population["cutoff"] = np.repeat(np.array(cutoffs, dtype="datetime64[us]"), n)
    return _Generated(tables, population, np.concatenate(targets), rule.text)


def _finish(
    generated: _Generated, cfg: _Config, output: str
) -> tuple[Database, Any, NDArray[Any]]:
    database = _build_database(
        generated.tables,
        output=output,
        with_time=cfg.with_time,
        orphans=cfg.orphan_rate > 0,
    )
    return database, _to_population(generated.population, output), generated.target


# ------------------------------------------------------------------ public API
@overload
def make_relational_classification(
    n_entities: int = ...,
    *,
    n_child_rows: int | tuple[int, int] = ...,
    signal: Signal = ...,
    n_classes: int = ...,
    n_informative_root: int | None = ...,
    n_noise_root: int = ...,
    n_noise_child: int = ...,
    n_noise_tables: int = ...,
    flip_y: float = ...,
    class_sep: float = ...,
    with_time: bool = ...,
    n_cutoffs: int = ...,
    missing_rate: float = ...,
    orphan_rate: float = ...,
    return_rule: Literal[False] = ...,
    output: Output = ...,
    random_state: int | np.random.RandomState | None = ...,
) -> tuple[Database, Any, NDArray[np.int64]]: ...


@overload
def make_relational_classification(
    n_entities: int = ...,
    *,
    n_child_rows: int | tuple[int, int] = ...,
    signal: Signal = ...,
    n_classes: int = ...,
    n_informative_root: int | None = ...,
    n_noise_root: int = ...,
    n_noise_child: int = ...,
    n_noise_tables: int = ...,
    flip_y: float = ...,
    class_sep: float = ...,
    with_time: bool = ...,
    n_cutoffs: int = ...,
    missing_rate: float = ...,
    orphan_rate: float = ...,
    return_rule: Literal[True],
    output: Output = ...,
    random_state: int | np.random.RandomState | None = ...,
) -> tuple[Database, Any, NDArray[np.int64], str]: ...


def make_relational_classification(
    n_entities: int = 1000,
    *,
    n_child_rows: int | tuple[int, int] = (0, 20),
    signal: Signal = "child_categorical",
    n_classes: int = 2,
    n_informative_root: int | None = None,
    n_noise_root: int = 2,
    n_noise_child: int = 3,
    n_noise_tables: int = 0,
    flip_y: float = 0.0,
    class_sep: float = 1.0,
    with_time: bool = False,
    n_cutoffs: int = 1,
    missing_rate: float = 0.0,
    orphan_rate: float = 0.0,
    return_rule: bool = False,
    output: Output = "auto",
    random_state: int | np.random.RandomState | None = None,
) -> (
    tuple[Database, Any, NDArray[np.int64]]
    | tuple[Database, Any, NDArray[np.int64], str]
):
    """Generate a relational classification problem with a known rule.

    Unlike :func:`sklearn.datasets.make_classification`, this returns a
    **triple** ``(database, X, y)``: the relational data cannot travel in ``X``.
    ``X`` is the population table with one row per sample, holding the entity
    key ``customer_id`` and, only with ``with_time=True``, the ``cutoff`` column.

    The database always has the same tables:

    - ``customers(customer_id, x_root_*, noise_root_*)``, the entity table.
    - ``orders(order_id, customer_id, type, amount, noise_child_*)``, children
      of ``customers``. ``type`` is categorical (``'express'``,
      ``'standard'``, ``'pickup'``, ``'economy'``) and ``amount`` numeric.
      With ``with_time=True`` it also has the time column ``created_at``.
    - ``order_items(item_id, order_id, product_id, quantity)``, children of
      ``orders``.
    - ``products(product_id, category, price)``, parents of ``order_items``.
    - ``noise_0``, ``noise_1``, ...: ``n_noise_tables`` children of
      ``customers`` (``noise_<i>_id, customer_id, value_num, value_cat``)
      without signal.

    Identifiers are ``int64``. No table has a date column unless
    ``with_time=True``.

    Parameters
    ----------
    n_entities : int, default=1000
        Number of customers.
    n_child_rows : int or tuple of (int, int), default=(0, 20)
        Orders per customer: a fixed number, or an inclusive ``(min, max)``
        range drawn uniformly. With ``min=0`` some customers have no orders.
    signal : str, default="child_categorical"
        What the label depends on. The label is a deterministic function of
        the aggregate below (before ``flip_y``):

        - ``"root"``: a linear combination of the ``x_root_*`` columns.
        - ``"child_numeric"``: ``mean(orders.amount)``.
        - ``"child_categorical"``: ``proportion(orders[type == 'express'])``.
        - ``"conditional"``:
          ``count(orders[amount > t & type == 'express']) >= k``. The number
          of express orders and the number of orders above ``t`` have the same
          distribution in both classes; only their conjunction is informative.
        - ``"multihop"``: the proportion of order items whose product has
          ``category == 'toys'``, reached through ``orders`` and
          ``order_items``.
        - ``"mixed"``: majority vote of three rules, on the root columns, on
          ``proportion(orders[type == 'pickup'])`` and the conditional rule.

        Thresholds are chosen from the generated data so that classes are
        balanced. A customer whose aggregate is undefined (no rows) is in
        class 0.
    n_classes : int, default=2
        Number of classes, formed by quantile thresholds of the aggregate.
        ``"conditional"`` and ``"mixed"`` support only 2.
    n_informative_root : int or None, default=None
        Number of ``x_root_*`` columns the root rule uses. ``None`` means 2
        for ``"root"`` and ``"mixed"`` and 0 otherwise. It must be positive
        for those signals and 0 for the others.
    n_noise_root : int, default=2
        Number of ``noise_root_*`` columns of ``customers``, without signal.
    n_noise_child : int, default=3
        Number of ``noise_child_*`` columns of ``orders``, without signal.
        Even indices are numeric and odd indices categorical.
    n_noise_tables : int, default=0
        Number of extra child tables of ``customers`` without signal.
    flip_y : float, default=0.0
        Fraction of labels replaced by a random class after applying the rule.
    class_sep : float, default=1.0
        How far apart the classes are generated. Larger values move the
        aggregates of each class away from the rule's thresholds. With
        ``flip_y=0`` the rule separates the classes exactly for any value.
    with_time : bool, default=False
        Add the time column ``orders.created_at`` and the ``cutoff`` column of
        ``X``. The label is then the rule evaluated on the orders created
        before the cutoff, and each cutoff is followed by orders that follow
        the pattern of the opposite class: a model that ignores the cutoff
        learns from the future and fails on data available at prediction time.
    n_cutoffs : int, default=1
        Number of cutoffs, 90 days apart. ``X`` holds one row per customer
        and cutoff, sorted by cutoff. Values above 1 need ``with_time=True``.
    missing_rate : float, default=0.0
        Fraction of missing values in each of ``orders.type``,
        ``orders.amount``, ``orders.noise_child_*`` and the value columns of the
        noise tables. A comparison with a missing value is false.
    orphan_rate : float, default=0.0
        Fraction of rows of ``orders`` and of the noise tables whose
        ``customer_id`` does not exist in ``customers``. The database is then
        built with ``orphans="ignore"``.
    return_rule : bool, default=False
        Also return the generating rule as a string (see Notes).
    output : {"auto", "pandas", "polars", "pyarrow", "numpy"}, default="auto"
        Format of the tables and of ``X``. ``"auto"`` is ``"pandas"`` when
        pandas is installed and ``"numpy"`` otherwise. With ``"numpy"`` each
        table is a ``dict`` of 1-D arrays and ``X`` a 2-D array (``object``
        dtype when it mixes types).
    random_state : int, RandomState instance or None, default=None
        Seed for the generation. Pass an int for reproducible output.

    Returns
    -------
    database : Database
        The relational data.
    X : DataFrame or ndarray of shape (n_samples, 1 or 2)
        Population table: ``customer_id`` and, with ``with_time=True``,
        ``cutoff``. ``n_samples = n_entities * n_cutoffs``.
    y : ndarray of shape (n_samples,)
        Integer class labels.
    rule : str
        The generating rule. Only returned with ``return_rule=True``.

    Raises
    ------
    ValueError
        If ``signal`` is unknown, if ``n_cutoffs > 1`` without
        ``with_time=True`` or if a parameter is out of range.
    ImportError
        If ``output`` names a library that is not installed.

    Notes
    -----
    The rule is written as an aggregate followed by its threshold, such as
    ``count(orders[amount > 100.0 & type == 'express']) >= 3``:

    - Aggregates are ``count``, ``proportion``, ``mean`` and ``sum`` over a
      path of table names joined by ``.`` starting at the entity, such as
      ``orders`` or ``orders.order_items.products``. A column follows the
      path, as in ``mean(orders.amount)``.
    - Conditions go inside ``[...]``, joined by `` & ``, sorted by column name
      and then operator. ``proportion(path[cond])`` is the number of rows that
      meet the condition divided by the number of rows.
    - Numbers are written with :func:`repr`, so ``float(text)`` round-trips.
      Strings are single-quoted; a backslash or a single quote inside them is
      preceded by a backslash.
    - The root rule is a linear combination such as
      ``1.2 * x_root_0 - 0.7 * x_root_1 >= 0.05``.
    - With more than two classes the rule is ``digitize(<aggregate>, [t1, t2])``:
      the class is the number of thresholds the aggregate reaches.
    - ``"mixed"`` is ``(<rule>) + (<rule>) + (<rule>) >= 2``.

    With ``with_time=True`` the thresholds are chosen at the first cutoff and
    kept for the others.

    Examples
    --------
    >>> from sklink.datasets import make_relational_classification
    >>> database, X, y, rule = make_relational_classification(
    ...     n_entities=200, signal="conditional", return_rule=True, random_state=0
    ... )
    >>> database.table_names
    ('customers', 'orders', 'order_items', 'products')
    >>> X.shape, y.shape
    ((200, 1), (200,))
    >>> rule
    "count(orders[amount > 100.0 & type == 'express']) >= 1"
    """
    cfg = _make_config(
        task="classification",
        n_entities=n_entities,
        n_child_rows=n_child_rows,
        signal=signal,
        n_classes=n_classes,
        n_informative_root=n_informative_root,
        n_noise_root=n_noise_root,
        n_noise_child=n_noise_child,
        n_noise_tables=n_noise_tables,
        flip_y=flip_y,
        class_sep=class_sep,
        noise=0.0,
        with_time=with_time,
        n_cutoffs=n_cutoffs,
        missing_rate=missing_rate,
        orphan_rate=orphan_rate,
    )
    resolved = _resolve_output(output)
    generated = _generate(cfg, random_state)
    database, X, y = _finish(generated, cfg, resolved)
    if return_rule:
        return database, X, y, generated.rule
    return database, X, y


@overload
def make_relational_regression(
    n_entities: int = ...,
    *,
    n_child_rows: int | tuple[int, int] = ...,
    signal: Signal = ...,
    n_informative_root: int | None = ...,
    n_noise_root: int = ...,
    n_noise_child: int = ...,
    n_noise_tables: int = ...,
    noise: float = ...,
    with_time: bool = ...,
    n_cutoffs: int = ...,
    missing_rate: float = ...,
    orphan_rate: float = ...,
    return_rule: Literal[False] = ...,
    output: Output = ...,
    random_state: int | np.random.RandomState | None = ...,
) -> tuple[Database, Any, NDArray[np.float64]]: ...


@overload
def make_relational_regression(
    n_entities: int = ...,
    *,
    n_child_rows: int | tuple[int, int] = ...,
    signal: Signal = ...,
    n_informative_root: int | None = ...,
    n_noise_root: int = ...,
    n_noise_child: int = ...,
    n_noise_tables: int = ...,
    noise: float = ...,
    with_time: bool = ...,
    n_cutoffs: int = ...,
    missing_rate: float = ...,
    orphan_rate: float = ...,
    return_rule: Literal[True],
    output: Output = ...,
    random_state: int | np.random.RandomState | None = ...,
) -> tuple[Database, Any, NDArray[np.float64], str]: ...


def make_relational_regression(
    n_entities: int = 1000,
    *,
    n_child_rows: int | tuple[int, int] = (0, 20),
    signal: Signal = "child_categorical",
    n_informative_root: int | None = None,
    n_noise_root: int = 2,
    n_noise_child: int = 3,
    n_noise_tables: int = 0,
    noise: float = 0.0,
    with_time: bool = False,
    n_cutoffs: int = 1,
    missing_rate: float = 0.0,
    orphan_rate: float = 0.0,
    return_rule: bool = False,
    output: Output = "auto",
    random_state: int | np.random.RandomState | None = None,
) -> (
    tuple[Database, Any, NDArray[np.float64]]
    | tuple[Database, Any, NDArray[np.float64], str]
):
    """Generate a relational regression problem with a known target formula.

    Returns a **triple** ``(database, X, y)`` with the same tables and
    population as :func:`make_relational_classification`.

    Parameters
    ----------
    n_entities : int, default=1000
        Number of customers.
    n_child_rows : int or tuple of (int, int), default=(0, 20)
        Orders per customer: a fixed number, or an inclusive ``(min, max)``
        range drawn uniformly.
    signal : str, default="child_categorical"
        What the target is, before ``noise``. Every aggregate is defined for
        customers without rows:

        - ``"root"``: a linear combination of the ``x_root_*`` columns.
        - ``"child_numeric"``: ``sum(orders.amount)``.
        - ``"child_categorical"``: ``count(orders[type == 'express'])``.
        - ``"conditional"``: ``count(orders[amount > t & type == 'express'])``.
        - ``"multihop"``:
          ``count(orders.order_items.products[category == 'toys'])``.
        - ``"mixed"``: the root combination plus
          ``count(orders[type == 'pickup'])`` plus the conditional count.
    n_informative_root : int or None, default=None
        Number of ``x_root_*`` columns the root formula uses. ``None`` means 2
        for ``"root"`` and ``"mixed"`` and 0 otherwise.
    n_noise_root : int, default=2
        Number of ``noise_root_*`` columns of ``customers``.
    n_noise_child : int, default=3
        Number of ``noise_child_*`` columns of ``orders``.
    n_noise_tables : int, default=0
        Number of extra child tables of ``customers`` without signal.
    noise : float, default=0.0
        Standard deviation of the Gaussian noise added to the target.
    with_time : bool, default=False
        Add ``orders.created_at`` and the ``cutoff`` column of ``X``; the
        target uses only the orders created before the cutoff. See
        :func:`make_relational_classification`.
    n_cutoffs : int, default=1
        Number of cutoffs. Values above 1 need ``with_time=True``.
    missing_rate : float, default=0.0
        Fraction of missing values in the non-key columns of ``orders`` and of
        the noise tables.
    orphan_rate : float, default=0.0
        Fraction of rows of ``orders`` and of the noise tables whose
        ``customer_id`` does not exist in ``customers``.
    return_rule : bool, default=False
        Also return the target formula as a string, in the format described in
        :func:`make_relational_classification`, without a threshold.
    output : {"auto", "pandas", "polars", "pyarrow", "numpy"}, default="auto"
        Format of the tables and of ``X``.
    random_state : int, RandomState instance or None, default=None
        Seed for the generation. Pass an int for reproducible output.

    Returns
    -------
    database : Database
        The relational data.
    X : DataFrame or ndarray of shape (n_samples, 1 or 2)
        Population table: ``customer_id`` and, with ``with_time=True``,
        ``cutoff``.
    y : ndarray of shape (n_samples,)
        Float target.
    rule : str
        The target formula. Only returned with ``return_rule=True``.

    Raises
    ------
    ValueError
        If ``signal`` is unknown, if ``n_cutoffs > 1`` without
        ``with_time=True`` or if a parameter is out of range.
    ImportError
        If ``output`` names a library that is not installed.

    Examples
    --------
    >>> from sklink.datasets import make_relational_regression
    >>> database, X, y, rule = make_relational_regression(
    ...     n_entities=100, signal="multihop", return_rule=True, random_state=0
    ... )
    >>> rule
    "count(orders.order_items.products[category == 'toys'])"
    >>> y.dtype
    dtype('float64')
    """
    cfg = _make_config(
        task="regression",
        n_entities=n_entities,
        n_child_rows=n_child_rows,
        signal=signal,
        n_classes=2,
        n_informative_root=n_informative_root,
        n_noise_root=n_noise_root,
        n_noise_child=n_noise_child,
        n_noise_tables=n_noise_tables,
        flip_y=0.0,
        class_sep=1.0,
        noise=noise,
        with_time=with_time,
        n_cutoffs=n_cutoffs,
        missing_rate=missing_rate,
        orphan_rate=orphan_rate,
    )
    resolved = _resolve_output(output)
    generated = _generate(cfg, random_state)
    database, X, y = _finish(generated, cfg, resolved)
    if return_rule:
        return database, X, y, generated.rule
    return database, X, y
