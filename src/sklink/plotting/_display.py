"""Base class of every figure: rendering, notebook protocol, files and ``show``."""

import importlib
import json
import tempfile
import uuid
import webbrowser
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

from sklink._metadata import __version__
from sklink.plotting._environment import notebook_kind
from sklink.plotting._svg import esc, tag
from sklink.plotting._theme import N_CLASS_COLORS, Theme, theme_css

__all__ = ["FORMAT_VERSION", "Display", "Figure", "key"]

#: Version of the dictionaries returned by ``to_dict``.
FORMAT_VERSION = 1
_THEMES = ("auto", "light", "dark")


@dataclass
class Figure:
    """What a display draws, before it is wrapped for a host."""

    width: float
    height: float
    body: str
    label: str
    kicker: str
    title: str
    subtitle: str = ""
    svg_css: str = ""
    html_css: str = ""
    tools: str = ""
    after: str = ""
    #: Draw at the natural size and scroll, instead of fitting the width.
    natural_size: bool = False
    #: Classes of the ``svg`` element, such as ``"traced"``.
    svg_class: str = ""
    #: The body holds focusable controls, so the SVG is a group, not an image
    #: whose content assistive technologies skip.
    interactive: bool = False


_SVG_CSS = (
    "{s} text{{font-family:var(--sans);fill:var(--text)}}"
    "{s} .m,{s} .lbl{{font-family:var(--mono)}}"
    "{s} .lbl{{font-size:11px;fill:var(--muted)}}"
    "{s} .bg{{fill:var(--paper)}}"
    "{s} .ink{{fill:var(--ink)}}{s} .muted{{fill:var(--muted)}}"
    "{s} .pat{{fill:var(--pattern)}}{s} .smp{{fill:var(--sample)}}"
    "{s} .halo{{paint-order:stroke;stroke:var(--paper);stroke-width:4px;"
    "stroke-linejoin:round}}"
    "{s} .rule{{stroke:var(--line);fill:none}}"
) + "".join(f"{{s}} .c{i}{{{{fill:var(--class-{i})}}}}" for i in range(N_CLASS_COLORS))

_HTML_CSS = (
    "{s}{{font-family:var(--sans);font-size:13px;line-height:1.5;color:var(--text);"
    "background:var(--paper);border:1px solid var(--line);border-radius:12px;"
    "padding:18px 20px 20px;max-width:100%;box-sizing:border-box;margin:4px 0}}"
    "{s} *{{box-sizing:border-box;font-variant-ligatures:none}}"
    "{s} .skl-kicker{{font:500 11px var(--mono);letter-spacing:.08em;"
    "text-transform:uppercase;color:var(--muted)}}"
    "{s} .skl-title{{font-family:var(--serif);font-weight:400;font-size:26px;"
    "line-height:1.15;color:var(--ink);margin:2px 0}}"
    "{s} .skl-sub{{font:12px var(--mono);color:var(--muted)}}"
    "{s} .skl-tools{{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;"
    "margin:12px 0 4px;font:11px var(--mono);color:var(--muted)}}"
    "{s} .skl-key{{display:inline-flex;align-items:center;gap:6px}}"
    "{s} .skl-key i{{display:inline-block;width:12px;height:8px;border-radius:2px}}"
    "{s} .skl-scroll{{overflow:auto;margin-top:8px;max-height:{max_height}}}"
    "{s} .skl-scroll svg{{display:block}}"
    "{s} button:focus-visible,{s} [tabindex]:focus-visible{{outline:2px solid "
    "var(--ink);outline-offset:2px}}"
)


def key(color: str, text: str) -> str:
    """Return one entry of a legend: a swatch of ``color`` and its label."""
    swatch = tag("i", {"style": f"background:{color}"}, "")
    return tag("span", {"class_": "skl-key"}, swatch, esc(text))


class Display:
    """Base class of the figures of :mod:`sklink.plotting`.

    A display holds JSON data only. It draws itself as static SVG, which shows
    the whole figure without JavaScript, and as HTML that adds interaction
    where JavaScript runs. Notebooks show the HTML through the IPython display
    protocol, and terminals show :meth:`to_text`.
    """

    _kind: ClassVar[str] = ""

    # -- implemented by each figure ---------------------------------------------
    def _view(self) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _figure(self, uid: str) -> Figure:  # pragma: no cover - abstract
        raise NotImplementedError

    def to_text(self) -> str:  # pragma: no cover - abstract
        """Return a plain-text summary of the figure."""
        raise NotImplementedError

    # -- public API -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return the data of the figure as a JSON-serializable dictionary.

        Returns
        -------
        data : dict
            ``"format_version"``, ``"kind"`` (the figure), ``"sklink_version"``
            and ``"data"``, the inputs the figure is drawn from.
        """
        return {
            "format_version": FORMAT_VERSION,
            "kind": self._kind,
            "sklink_version": __version__,
            "data": self._view(),
        }

    def to_svg(self, *, theme: Theme = "auto") -> str:
        """Return the figure as a standalone SVG document, without interaction.

        Parameters
        ----------
        theme : {"auto", "light", "dark"}, default="auto"
            ``"auto"`` follows the host and the system color scheme.

        Returns
        -------
        svg : str
        """
        uid = _uid()
        return self._svg(self._figure(uid), uid, _check_theme(theme), standalone=True)

    def to_html(self, *, theme: Theme = "auto") -> str:
        """Return the figure as an HTML fragment with inline CSS and JavaScript.

        The fragment loads nothing from the network. Without JavaScript, as in
        an untrusted notebook or an exported page, it shows the same static
        figure.

        Parameters
        ----------
        theme : {"auto", "light", "dark"}, default="auto"
            ``"auto"`` follows the host and the system color scheme.

        Returns
        -------
        html : str
        """
        theme = _check_theme(theme)
        uid = _uid()
        figure = self._figure(uid)
        s = f"#{uid}"
        max_height = "720px" if figure.natural_size else "none"
        css = (
            theme_css(s)
            + _HTML_CSS.format(s=s, max_height=max_height)
            + figure.html_css.format(s=s)
        )
        head = (
            f'<div class="skl-kicker">{esc(figure.kicker)}</div>'
            f'<div class="skl-title">{esc(figure.title)}</div>'
            + (
                f'<div class="skl-sub">{esc(figure.subtitle)}</div>'
                if figure.subtitle
                else ""
            )
        )
        tools = f'<div class="skl-tools">{figure.tools}</div>' if figure.tools else ""
        svg = self._svg(figure, f"{uid}-svg", theme, standalone=False)
        script = (
            f"<script>{_script()}\nwindow.sklinkPlot&&window.sklinkPlot("
            f"{json.dumps(uid)});</script>"
        )
        attrs = {"class_": "skl", "id": uid, "data_kind": self._kind}
        if theme != "auto":
            attrs["data_theme"] = theme
        return tag(
            "div",
            attrs,
            f"<style>{css}</style>",
            head,
            tools,
            f'<div class="skl-scroll">{svg}</div>',
            figure.after,
            script,
        )

    def save(self, path: str | Path, *, theme: Theme = "auto") -> None:
        """Write the figure to a file chosen by its extension.

        Parameters
        ----------
        path : str or path-like
            ``.html`` writes a standalone page with interaction, ``.svg`` the
            static figure and ``.json`` the output of :meth:`to_dict`.
        theme : {"auto", "light", "dark"}, default="auto"
            Theme of HTML and SVG files.

        Raises
        ------
        ValueError
            If the extension is not ``.html``, ``.htm``, ``.svg`` or ``.json``.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".html", ".htm"):
            content = self._page(theme)
        elif suffix == ".svg":
            content = self.to_svg(theme=theme)
        elif suffix == ".json":
            content = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        else:
            raise ValueError(
                "save writes .html, .htm, .svg or .json files, got a path ending "
                f"in {suffix or 'no extension'!r}."
            )
        path.write_text(content, encoding="utf-8", newline="\n")

    def show(self, *, theme: Theme = "auto") -> None:
        """Show the figure where the code runs.

        In a notebook the figure is displayed in the output of the cell. In a
        script or a terminal, it is written to a temporary HTML file that opens
        in the web browser; if no browser can be opened, the text summary is
        printed instead.

        Parameters
        ----------
        theme : {"auto", "light", "dark"}, default="auto"
            ``"auto"`` follows the host and the system color scheme.
        """
        theme = _check_theme(theme)
        kind = notebook_kind()
        if kind == "jupyter":
            ipython = importlib.import_module("IPython.display")
            ipython.display(ipython.HTML(self.to_html(theme=theme)))
            return
        if kind == "marimo":
            marimo = importlib.import_module("marimo")
            marimo.output.append(marimo.Html(self.to_html(theme=theme)))
            return
        with tempfile.NamedTemporaryFile(
            "w", suffix=".html", prefix="sklink-", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(self._page(theme))
        if not webbrowser.open(Path(handle.name).as_uri()):
            print(self.to_text())

    # -- notebook protocol ------------------------------------------------------
    def _repr_html_(self) -> str:
        return self.to_html()

    def _repr_mimebundle_(
        self, include: Any = None, exclude: Any = None
    ) -> dict[str, str]:
        return {"text/html": self.to_html(), "text/plain": self.to_text()}

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: {self._summary()}>"

    def _summary(self) -> str:
        return self._kind

    # -- helpers ----------------------------------------------------------------
    def _page(self, theme: Theme) -> str:
        theme = _check_theme(theme)
        body = theme_css("body") + (
            "body{margin:0;padding:32px max(16px,4vw);background:var(--paper)}"
        )
        return (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{esc(type(self).__name__)} · scikit-link</title>"
            f"<style>{body}</style></head>"
            f"<body{'' if theme == 'auto' else f' data-theme={theme!r}'}>"
            f"{self.to_html(theme=theme)}</body></html>\n"
        )

    @staticmethod
    def _svg(figure: Figure, uid: str, theme: Theme, *, standalone: bool) -> str:
        s = f"#{uid}"
        css = theme_css(s) + _SVG_CSS.format(s=s)
        css += figure.svg_css.format(s=s)
        width, height = round(figure.width, 1), round(figure.height, 1)
        attrs: dict[str, Any] = {
            "xmlns": "http://www.w3.org/2000/svg",
            "id": uid,
            "viewBox": f"0 0 {width:g} {height:g}",
            "role": "group" if figure.interactive else "img",
            "aria_label": figure.label,
            "font_size": "12",
            "class_": figure.svg_class or None,
        }
        if theme != "auto":
            attrs["data_theme"] = theme
        if standalone or figure.natural_size:
            attrs["width"] = f"{width:g}"
            attrs["height"] = f"{height:g}"
        else:
            attrs["width"] = "100%"
            attrs["style"] = f"max-width:{width:g}px;height:auto"
        background = tag("rect", {"class_": "bg", "width": width, "height": height})
        return tag(
            "svg",
            attrs,
            tag("title", None, esc(figure.label)),
            f"<style>{css}</style>",
            background if standalone else "",
            figure.body,
        )


def _check_theme(theme: Any) -> Theme:
    if theme not in _THEMES:
        raise ValueError(f"theme must be one of {list(_THEMES)}, got {theme!r}.")
    return theme  # type: ignore[no-any-return]


def _uid() -> str:
    return f"skl-{uuid.uuid4().hex[:12]}"


def _script() -> str:
    return (
        resources.files("sklink.plotting")
        .joinpath("_static/plotting.js")
        .read_text(encoding="utf-8")
    )
