"""Aggregation primitives: what an expression computes over related rows."""

from sklink.primitives import _kernels  # noqa: F401 - registers the built-ins
from sklink.primitives._registry import (
    KernelContext,
    Primitive,
    default_primitives,
    get_kernel,
    get_primitive,
    list_primitives,
    register_primitive,
)

__all__ = [
    "KernelContext",
    "Primitive",
    "default_primitives",
    "get_kernel",
    "get_primitive",
    "list_primitives",
    "register_primitive",
]
