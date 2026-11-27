"""Generate the API reference pages from the docstrings of the package.

Writes one Markdown page per public module to docs/content/api/. The pages are
build output: they are not committed and are regenerated before every site build.

Usage: python docs/scripts/build_api.py
"""

import re
from pathlib import Path

import griffe
from griffe2md import ConfigDict, render_object_docs

PACKAGE = "sklink"
API_DIR = Path(__file__).parents[1] / "content" / "api"
CONFIG: ConfigDict = {
    "docstring_style": "numpy",
    "show_submodules": False,
    "show_signature_annotations": True,
    "heading_level": 1,
}
_HEADING = re.compile(r"^(#+) `([\w.]+)`$", flags=re.MULTILINE)


def public_modules(package: griffe.Module) -> list[griffe.Module]:
    """Return the package and its public submodules, at any depth."""
    modules = [package]
    for name, module in sorted(package.modules.items()):
        if not name.startswith("_") and not module.is_alias:
            modules += public_modules(module)
    return modules


def render_page(module: griffe.Module) -> str:
    body = render_object_docs(module, CONFIG)
    # griffe2md links to `#package.module.name`; give each heading that anchor.
    body = _HEADING.sub(r"\1 `\2` {#\2}", body)
    summary = module.docstring.value.splitlines()[0] if module.docstring else ""
    front_matter = [
        "---",
        f"title: {module.path}",
        f"description: API reference of {module.path}. {summary}".rstrip(),
        "editLink: false",
        "---",
    ]
    # v-pre: docstrings are text, never Vue templates.
    return "\n".join([*front_matter, "", "::: v-pre", "", body.strip(), "", ":::", ""])


def main() -> None:
    package = griffe.load(PACKAGE, docstring_parser="numpy")
    assert isinstance(package, griffe.Module)
    API_DIR.mkdir(parents=True, exist_ok=True)
    for stale in API_DIR.glob(f"{PACKAGE}*.md"):
        stale.unlink()
    for module in public_modules(package):
        page = API_DIR / f"{module.path}.md"
        page.write_text(render_page(module), encoding="utf-8", newline="\n")
        print(f"wrote {page.relative_to(API_DIR.parents[2])}")


if __name__ == "__main__":
    main()
