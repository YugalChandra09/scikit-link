"""A minimal SVG writer: escaped markup, compact numbers and measured text.

Figures are laid out in Python, so that the SVG is complete without
JavaScript. Text that takes part in the layout is set in a monospace font,
whose advance is close to ``0.6`` em in every common monospace family, which
makes its width predictable without a font engine. Wide characters, such as
those of Chinese, Japanese and Korean, take two advances.
"""

import math
import unicodedata
from collections.abc import Iterable, Mapping
from html import escape
from typing import Any

__all__ = [
    "MONO_ADVANCE",
    "count",
    "curve",
    "esc",
    "fmt",
    "percent",
    "rows_text",
    "tag",
    "text_width",
    "ticks",
    "truncate",
    "wrap",
]

#: Advance of one monospace character, as a fraction of the font size.
MONO_ADVANCE = 0.6


def esc(value: Any) -> str:
    """Escape ``value`` for use in XML text or a quoted attribute."""
    return escape(str(value), quote=True)


def _attribute(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _number(value)
    return esc(value)


def _number(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def tag(name: str, attrs: Mapping[str, Any] | None = None, *content: str) -> str:
    """Return one element.

    Attribute names use ``_`` for ``-`` (``stroke_width``), ``class_`` for
    ``class``; ``None`` values are left out. ``content`` is inserted as is and
    must already be escaped.
    """
    parts = [name]
    for key, value in (attrs or {}).items():
        if value is None:
            continue
        key = "class" if key == "class_" else key.replace("_", "-")
        parts.append(f'{key}="{_attribute(value)}"')
    opening = " ".join(parts)
    if not content:
        return f"<{opening}/>"
    return f"<{opening}>{''.join(content)}</{name}>"


def curve(x1: float, y1: float, x2: float, y2: float) -> str:
    """Return the path data of a horizontal S-curve from one point to another."""
    mid = (x1 + x2) / 2
    return f"M{x1:.1f} {y1:.1f}C{mid:.1f} {y1:.1f} {mid:.1f} {y2:.1f} {x2:.1f} {y2:.1f}"


def _columns(char: str) -> int:
    """Return 2 for wide East Asian characters, which take two monospace cells."""
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def text_width(text: str, size: float) -> float:
    """Width in pixels of ``text`` set in a monospace font of ``size`` pixels."""
    return sum(_columns(char) for char in text) * size * MONO_ADVANCE


def fmt(value: Any) -> str:
    """Format a value with at most four significant digits.

    ``None`` reads ``"missing"`` and strings are returned unchanged.
    """
    if value is None:
        return "missing"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    number = float(value)
    if abs(number) < 1e-12:
        # Rounding residue of sums, such as -8.88e-16 for a mean of zero.
        number = 0.0
    if number == 0 or not math.isfinite(number):
        return "0" if number == 0 else str(number)
    magnitude = abs(number)
    if magnitude >= 1e6 or magnitude < 1e-3:
        return f"{number:.3g}"
    digits = max(0, 3 - math.floor(math.log10(magnitude)))
    text = f"{number:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def count(value: float) -> str:
    """Format a count with thousands separators."""
    rounded = round(value)
    if math.isclose(value, rounded):
        return f"{rounded:,}"
    return f"{value:,.1f}"


def rows_text(n: int) -> str:
    """Format a row count, including its unit."""
    return f"{count(n)} {'row' if n == 1 else 'rows'}"


def percent(share: float) -> str:
    """Format a share of 1 as a percentage with one decimal."""
    return f"{share * 100:.1f}%"


def truncate(text: str, width: int) -> str:
    """Cut ``text`` to ``width`` monospace cells, ending with an ellipsis if cut.

    Wide East Asian characters take two cells, as in :func:`text_width`.
    """
    if sum(_columns(char) for char in text) <= width:
        return text
    kept, used = "", 0
    for char in text:
        if used + _columns(char) > width - 1:
            break
        kept += char
        used += _columns(char)
    return kept + "…"


def _pieces(text: str) -> Iterable[str]:
    """Split ``text`` after spaces, brackets and commas, keeping every character."""
    piece = ""
    for char in text:
        piece += char
        if char in " ([,":
            yield piece
            piece = ""
    if piece:
        yield piece


def wrap(text: str, width: int) -> list[str]:
    """Break ``text`` into lines of at most ``width`` characters.

    Lines break after spaces, opening brackets and commas; a piece longer than
    a line is cut. Joining the lines gives back ``text`` without trailing
    spaces.
    """
    width = max(1, width)
    lines: list[str] = []
    line = ""
    for piece in _pieces(text):
        while len(piece.rstrip()) > width:
            if line:
                lines.append(line)
                line = ""
            lines.append(piece[:width])
            piece = piece[width:]
        if len(line) + len(piece.rstrip()) > width and line:
            lines.append(line)
            line = ""
        line += piece
    if line or not lines:
        lines.append(line)
    return [item.rstrip() for item in lines]


def ticks(low: float, high: float, n: int = 5) -> list[float]:
    """Return round values between ``low`` and ``high``, about ``n`` of them.

    The step is 1, 2, 2.5 or 5 times a power of ten. ``low == high`` gives that
    value alone.
    """
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return [low] if math.isfinite(low) else []
    raw = (high - low) / max(1, n)
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    last = math.floor(high / step + 1e-9)
    digits = max(0, 3 - math.floor(math.log10(step)))
    return [round(i * step, digits) for i in range(first, last + 1)]
