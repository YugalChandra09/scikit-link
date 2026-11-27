---
title: Custom primitives and expressions
description: Extend scikit-link with your own aggregation primitive, written as a NumPy kernel, and read, build and validate expressions from their canonical names.
---

# Custom primitives and expressions

**A primitive is the function in front of an expression, such as `mean` or
`count`. You can add your own: describe it with `Primitive`, write a NumPy
kernel and register it. It then works in the featurizer and in canonical
names like the built-in ones.** This tutorial adds a `spread` primitive, the
difference between the largest and the smallest value.

## The built-in primitives

```python
from sklink.primitives import default_primitives, list_primitives

print(list_primitives())
print("numeric columns get", default_primitives("numeric"))
print("categorical columns get", default_primitives("categorical"))
```

<!-- output -->
```text
['all', 'any', 'count', 'entropy', 'exists', 'max', 'mean', 'median', 'min', 'mode', 'nunique', 'proportion', 'quantile', 'std', 'sum', 'time_since_first', 'time_since_last']
numeric columns get ('sum', 'mean', 'min', 'max', 'std')
categorical columns get ('nunique', 'mode')
```

`quantile`, `median`, `entropy` and the others outside the defaults are used
when you name them in `primitives`.

## Write a kernel

A kernel receives the rows reached by a path, already filtered by visibility
and by conditions, and computes one value per sample:

- `group`: for every row, the index of the sample it belongs to, sorted.
- `values`: the aggregated column as `float64`, with missing values removed.
- `n`: the number of samples.
- `params` and `ctx`: parameters of the primitive and extra context.

It returns the values and a mask of the samples whose result is missing.

```python
import numpy as np


def spread_kernel(group, values, n, params, ctx):
    low = np.full(n, np.inf)
    high = np.full(n, -np.inf)
    np.minimum.at(low, group, values)
    np.maximum.at(high, group, values)
    missing = np.bincount(group, minlength=n) == 0
    result = np.where(missing, np.nan, high - low)
    return result, missing
```

## Register the primitive

```python
from sklink.primitives import Primitive, register_primitive

register_primitive(
    Primitive(
        name="spread",
        input_types=frozenset({"numeric"}),
        output_type="numeric",
        empty_value="missing",
        decomposable=False,
    ),
    backends={"numpy": spread_kernel},
)
print("spread" in list_primitives())
```

<!-- output -->
```text
True
```

| `Primitive` field | Meaning |
| --- | --- |
| `name` | Lowercase identifier used in canonical names |
| `input_types` | Semantic types it accepts, or `{"rows"}` for row counts |
| `output_type` | Semantic type of the result, or `"same"` |
| `empty_value` | Result without rows: `"zero"`, `"false"` or `"missing"` |
| `decomposable` | Computable from running sums; only those take learned conditions in trees |
| `requires_time` | Needs temporal mode |
| `params` | Names of its parameters, such as `("q",)` for `quantile` |
| `needs_where` | Meaningless without a condition, like `proportion` |

A `"numpy"` kernel is required: it is the reference every backend can fall
back on.

## Use it

```python
from sklink.datasets import load_shop
from sklink.feature_extraction import RelationalFeaturizer

shop = load_shop()
featurizer = RelationalFeaturizer(
    shop.database,
    entity="customers",
    key="customer_id",
    max_relationship_depth=1,
    primitives=["count", "spread"],
)
features = featurizer.fit_transform(shop.X)
print(featurizer.get_feature_names_out())
print(features[:3, -1])
```

<!-- output -->
```text
['region' 'segment' 'count(orders)' "count(orders[type == 'express'])"
 "count(orders[type == 'pickup'])" "count(orders[type == 'standard'])"
 "proportion(orders[type == 'express'])"
 "proportion(orders[type == 'pickup'])"
 "proportion(orders[type == 'standard'])" 'spread(orders.amount)']
[116.94  78.03 117.62]
```

## Share it as a plugin

A package can register primitives when scikit-link loads, through the
`sklink.primitives` entry point group. The entry point names a function that
calls `register_primitive`:

<!-- skip -->
```toml
[project.entry-points."sklink.primitives"]
my_primitives = "my_package.primitives:register"
```

## Read and build expressions

`parse` reads a canonical name back into an expression, checked against the
schema. `format_expression` writes it again, and `to_dict` gives a JSON
definition.

```python
from sklink.expressions import format_expression, parse

expression = parse(
    "mean(orders.amount[type == 'express'])", shop.database.schema, entity="customers"
)
print(type(expression).__name__)
print(format_expression(expression))
print(expression.to_dict()["where"])
```

<!-- output -->
```text
Aggregate
mean(orders.amount[type == 'express'])
[{'column': 'type', 'op': '==', 'value': 'express'}]
```

A name that does not match the schema raises a `SchemaError` that names the
missing table or column. A name that does not follow the grammar raises a
`ValueError` with the position of the problem.

```python
from sklink.exceptions import SchemaError

try:
    parse("mean(orders.price)", shop.database.schema, entity="customers")
except SchemaError as error:
    print(error)
```

<!-- output -->
```text
Table 'orders' has no column 'price'.
```

The [API reference](../api/sklink.expressions) documents the expression
classes (`Aggregate`, `Attribute`, `Condition`, `Path`, `Window`) and helpers
such as `enumerate_expressions`.
