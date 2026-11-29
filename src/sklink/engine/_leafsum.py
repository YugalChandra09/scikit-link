"""LeafSum expressions, evaluated by any session from the counts of their terms."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from sklink.expressions import Aggregate, Expression, LeafSum

__all__ = ["evaluate_groups_with_leaf_sums"]


def evaluate_groups_with_leaf_sums(
    session: Any,
    expressions: Sequence[Expression],
    resolved: Any,
    visibility: Any,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``session.evaluate_groups`` for expressions that may hold LeafSums.

    A session evaluates aggregates and attributes; a
    :class:`~sklink.expressions.LeafSum` is computed here from the counts of
    its terms, ``sum_l weight_l * count_l`` added in their order, divided by
    ``count(path)`` for the mean, which is missing (NaN, masked) without
    rows. Any backend thus serves models fitted with ``leaf_weights``.
    """
    if not any(isinstance(e, LeafSum) for e in expressions):
        return session.evaluate_groups(expressions, resolved, visibility)  # type: ignore[no-any-return]
    needed: dict[str, Expression] = {}
    for expression in expressions:
        parts: list[Expression] = [expression]
        if isinstance(expression, LeafSum):
            parts = [term for term, _ in expression.terms]
            if expression.primitive == "mean":
                parts.append(Aggregate("count", expression.path))
        for part in parts:
            needed.setdefault(part.name, part)
    values, masks, categories = session.evaluate_groups(
        list(needed.values()), resolved, visibility
    )
    out_values: dict[str, np.ndarray] = {}
    out_masks: dict[str, np.ndarray] = {}
    out_categories: dict[str, np.ndarray] = {}
    for expression in expressions:
        name = expression.name
        if not isinstance(expression, LeafSum):
            out_values[name], out_masks[name] = values[name], masks[name]
            if name in categories:
                out_categories[name] = categories[name]
            continue
        total = np.zeros(resolved.n_groups)
        for term, weight in expression.terms:
            count = np.where(masks[term.name], 0.0, values[term.name])
            total = total + weight * count
        missing = np.zeros(resolved.n_groups, dtype=bool)
        if expression.primitive == "mean":
            every = Aggregate("count", expression.path).name
            rows = np.where(masks[every], 0.0, values[every])
            missing = ~(rows > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                total = np.where(missing, np.nan, total / rows)
        total.flags.writeable = False
        missing.flags.writeable = False
        out_values[name], out_masks[name] = total, missing
    return out_values, out_masks, out_categories
