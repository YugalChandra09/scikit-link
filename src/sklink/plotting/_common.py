"""Wording shared by several figures: questions, conditions and expressions."""

from collections.abc import Mapping, Sequence
from typing import Any

from sklink.plotting._svg import fmt

__all__ = [
    "category_set",
    "condition_text",
    "duration",
    "label",
    "reads",
    "split_text",
    "words",
]


def words(name: str) -> str:
    """Return a class name in words.

    ``"RelationalDecisionTreeClassifier"`` reads
    ``"Relational decision tree classifier"``.
    """
    out = ""
    for i, char in enumerate(name):
        if char.isupper() and i and not name[i - 1].isupper():
            out += " "
        out += char
    return out[:1] + out[1:].lower()


def label(value: Any) -> str:
    """Return how a class label or a category reads in a figure."""
    if isinstance(value, str):
        return value
    return fmt(value) if isinstance(value, float) else str(value)


def _literal(value: Any) -> str:
    if isinstance(value, str):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if isinstance(value, list | tuple):
        return category_set(value)
    return label(value)


def category_set(values: Sequence[Any], limit: int | None = None) -> str:
    """Return ``{a, b, c}``, keeping the first ``limit`` values."""
    shown = list(values) if limit is None else list(values)[:limit]
    text = ", ".join(_literal(v) for v in shown)
    if limit is not None and len(values) > limit:
        text += f", +{len(values) - limit}"
    return "{" + text + "}"


def condition_text(condition: Mapping[str, Any]) -> str:
    """Return a condition of ``where`` as it is written in canonical names."""
    # A lookup condition reads a column of a parent row: products.category.
    column = ".".join(
        [*(hop["target"] for hop in condition.get("lookup", [])), condition["column"]]
    )
    return f"{column} {condition['op']} {_literal(condition['value'])}"


def duration(seconds: float) -> str:
    """Return a window length in the largest whole unit."""
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size and seconds % size == 0:
            amount = int(seconds // size)
            return f"{amount} {unit}{'s' if amount != 1 else ''}"
    return f"{fmt(seconds)} s"


def split_text(
    node: Mapping[str, Any],
    side: str,
    limit: int | None = None,
    *,
    plain: bool = False,
) -> str:
    """Return the condition that sends samples of ``node`` to ``side``.

    ``node`` is a split node of :func:`sklink.inspection.export_dict` and
    ``side`` is ``"left"`` or ``"right"``. ``limit`` keeps the first categories
    of a categorical split. ``plain`` writes ``<=`` instead of ``≤``, for text
    that may reach a console without Unicode.
    """
    split = node.get("split")
    if split == "categorical":
        categories = category_set(node.get("left_categories") or [], limit)
        return f"in {categories}" if side == "left" else f"not in {categories}"
    if split == "missing":
        return "is not missing" if side == "left" else "is missing"
    threshold = fmt(node.get("threshold"))
    return (
        f"{'<=' if plain else '≤'} {threshold}" if side == "left" else f"> {threshold}"
    )


def reads(definition: Mapping[str, Any], entity: str | None) -> list[tuple[str, str]]:
    """Describe what an expression reads, as ``(key, value)`` pairs.

    ``definition`` is the ``"definition"`` of an expression in
    :func:`sklink.inspection.export_dict`.
    """
    kind = definition.get("kind")
    if kind == "sample_feature":
        return [("reads", "a column of X"), ("column", str(definition["column"]))]
    tables = [entity or "entity"] + [hop["target"] for hop in definition["path"]]
    pairs = [("path", " → ".join(tables))]
    if kind == "attribute":
        pairs.insert(0, ("reads", "an attribute"))
        pairs.append(("column", f"{tables[-1]}.{definition['column']}"))
        return pairs
    pairs.insert(0, ("primitive", str(definition["primitive"])))
    column = definition.get("column")
    pairs.append(("column", f"{tables[-1]}.{column}" if column else "rows (no column)"))
    where = definition.get("where") or []
    pairs.append(
        ("filter", " and ".join(condition_text(c) for c in where) if where else "none")
    )
    if definition.get("window") is not None:
        pairs.append(("window", duration(float(definition["window"]))))
    return pairs
