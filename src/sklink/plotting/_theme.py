"""Colors of the Atlas latente identity and the CSS that applies them.

Every figure scopes its rules to its own element id. The theme follows, in
order of precedence: an explicit ``theme`` argument, the theme of the host
(JupyterLab, VS Code, a VitePress page) and the color scheme of the system.
"""

from typing import Literal

__all__ = ["DARK", "LIGHT", "N_CLASS_COLORS", "Theme", "theme_css"]

Theme = Literal["auto", "light", "dark"]

LIGHT = {
    "ink": "#36203D",
    "paper": "#FFFFFF",
    "pattern": "#35877B",
    "sample": "#E8704F",
    "text": "#2B2230",
    "muted": "#6F6375",
    "line": "#E7E1EA",
    "soft": "#F7F5F8",
    "pattern-soft": "#9AC3BD",
    "pattern-tint": "rgba(53, 135, 123, 0.12)",
    "sample-tint": "rgba(232, 112, 79, 0.14)",
    "class-0": "#C5BAC9",
    "class-1": "#35877B",
    "class-2": "#5B3A66",
    "class-3": "#B8913F",
    "class-4": "#6F8FB8",
    "class-5": "#8C8C8C",
}
DARK = {
    "ink": "#EAD9EC",
    "paper": "#212127",
    "pattern": "#86CBBB",
    "sample": "#FF9979",
    "text": "#E6DDE8",
    "muted": "#A89CAF",
    "line": "#38343E",
    "soft": "#29282F",
    "pattern-soft": "#4F8A80",
    "pattern-tint": "rgba(134, 203, 187, 0.14)",
    "sample-tint": "rgba(255, 153, 121, 0.16)",
    "class-0": "#5D5465",
    "class-1": "#86CBBB",
    "class-2": "#D9B8E0",
    "class-3": "#D8B66A",
    "class-4": "#9DB8DC",
    "class-5": "#9A9A9A",
}
#: Classes beyond this number reuse the colors in order.
N_CLASS_COLORS = 6

FONTS = (
    "--serif:'Instrument Serif',Georgia,'Times New Roman',serif;"
    "--sans:Inter,ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;"
    "--mono:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
)


def _block(colors: dict[str, str]) -> str:
    return "".join(f"--{name}:{value};" for name, value in colors.items())


def theme_css(scope: str) -> str:
    """Return the custom properties of the palette for the element ``scope``.

    ``scope`` is a selector of one element, such as ``#skl-1``. Specificity,
    not order alone, makes an explicit ``data-theme`` win over the host theme,
    and the host theme win over the system color scheme: the system rule has
    the specificity of ``scope``, the host rules add one class or attribute
    (and an element) and the explicit rules add two attributes. Among host rules,
    ``html.dark`` outranks ``.vp-doc`` on a dark VitePress page, and the high
    contrast light theme of VS Code comes after its high contrast theme.
    """
    light = f"{{{_block(LIGHT)}color-scheme:light}}"
    dark = f"{{{_block(DARK)}color-scheme:dark}}"
    s = scope
    return (
        f"{s}{{{FONTS}}}{s}{light}"
        f"@media (prefers-color-scheme:dark){{{s}{dark}}}"
        f"body[data-jp-theme-light=true] {s},body.vscode-light {s},.vp-doc {s}{light}"
        f"body[data-jp-theme-light=false] {s},body.vscode-dark {s},"
        f"body.vscode-high-contrast {s},html.dark {s}{dark}"
        f"body.vscode-high-contrast-light {s}{light}"
        f"{s}[data-theme=light][data-theme]{light}"
        f"{s}[data-theme=dark][data-theme]{dark}"
    )
