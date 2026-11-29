"""Expressions: the shared language of relational features.

An expression describes one value per sample computed by following
relationships from the entity table, such as ``mean(orders.amount)`` or
``count(orders[type == 'express'])``. Featurizers, trees, inspection and
persistence all speak in expressions; the engine evaluates them.
"""

from sklink.expressions._ast import (
    Aggregate,
    Attribute,
    Condition,
    Expression,
    Hop,
    LeafSum,
    Path,
    SampleFeature,
    Window,
    expression_from_dict,
)
from sklink.expressions._enumerate import (
    enumerate_expressions,
    enumerate_lookups,
    enumerate_paths,
)
from sklink.expressions._naming import format_expression, make_hop, parse
from sklink.expressions._validate import output_type, validate_expression

__all__ = [
    "Aggregate",
    "Attribute",
    "Condition",
    "Expression",
    "Hop",
    "LeafSum",
    "Path",
    "SampleFeature",
    "Window",
    "enumerate_expressions",
    "enumerate_lookups",
    "enumerate_paths",
    "expression_from_dict",
    "format_expression",
    "make_hop",
    "output_type",
    "parse",
    "validate_expression",
]
