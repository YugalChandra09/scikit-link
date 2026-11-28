"""Turn pre-release wording into release wording before the first release.

Until scikit-link is on PyPI, the README and the site install it from GitHub
and link to the development docs at ``/dev/``. The README is frozen on PyPI and
the docs of a tag are frozen at ``/stable/``, so both must say the released
thing *before* the release is tagged. This script makes that change in one go:

- ``pip install "scikit-link[extra] @ git+https://…"`` becomes
  ``pip install "scikit-link[extra]"``, and the prose around it says so;
- links to ``https://scikit-link.rodrigo-arenas.com/dev/`` point to ``/stable/``;
- the README's ``<source srcset="docs/…">`` elements, which only render on
  GitHub while the repository is private, are removed, so that PyPI shows the
  absolute image URLs.

Usage:
    python tools/prepare_release.py            # rewrite the files
    python tools/prepare_release.py --check    # exit 1 if pre-release wording remains

The release workflow runs ``--check`` before it builds anything.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SITE = "https://scikit-link.rodrigo-arenas.com"
REPOSITORY = "https://github.com/rodrigo-arenas/scikit-link"

# Files a reader sees in a release: the README, the landing site, the
# documentation and the example notebook. The API pages are generated.
FILES = [
    ROOT / "README.md",
    *sorted((ROOT / "docs" / "site").rglob("*.md")),
    *sorted(
        path
        for path in (ROOT / "docs" / "content").rglob("*.md")
        if "api" not in path.parts
    ),
    *sorted((ROOT / "docs" / ".vitepress" / "theme" / "components").glob("*.vue")),
    *sorted((ROOT / "examples").glob("*.ipynb")),
]

INSTALL = re.compile(
    r'"scikit-link(\[[\w,]+\])? @ git\+' + re.escape(REPOSITORY) + r'"'
)
DEV_LINK = re.compile(re.escape(f"{SITE}/dev/"))
SOURCE = re.compile(r'<source srcset="(?!https?://)[^"]*">')

# Pre-release prose, and what it says once the package is on PyPI.
PROSE = {
    "Until the first release, install the\ndevelopment version from the repository:": (
        "Install it from PyPI:"
    ),
    "Install the development version of scikit-link, choose": (
        "Install scikit-link from PyPI, choose"
    ),
    (
        "Install the development\n"
        "version from GitHub with Git available on your machine."
    ): ("Install it from PyPI\nwith pip."),
    "To run the examples, install the development version with pandas.": (
        "To run the examples, install scikit-link with pandas."
    ),
    '<small v-if="i === 0">in development</small>': "",
    "| | scikit-link (in development) |": "| | scikit-link |",
    (
        "The library is available from GitHub ahead of its first PyPI release. Follow\n"
    ): "scikit-link is on PyPI. Follow\n",
    " The examples use the development version from GitHub.": "",
    # The roadmap: the first release is done.
    "What the first release of scikit-link will include, what comes next": (
        "What the first release of scikit-link includes, what comes next"
    ),
    "**The first release is planned to include a `Database` for related tables,": (
        "**The first release includes a `Database` for related tables,"
    ),
    (
        "shows how to try the development version from GitHub before the first PyPI\n"
        "release."
    ): "shows how to install it from PyPI.",
    "phase: 'First release',\n    status: 'In progress',": (
        "phase: 'First release',\n    status: 'Released',"
    ),
    "The matrix describes the current development version of scikit-link.": (
        "The matrix describes the latest release of scikit-link."
    ),
}


def rewrite(text: str, path: Path) -> str:
    """Return ``text`` with the release wording."""
    text = INSTALL.sub(
        lambda match: (
            f'"scikit-link{match.group(1)}"' if match.group(1) else "scikit-link"
        ),
        text,
    )
    text = DEV_LINK.sub(f"{SITE}/stable/", text)
    if path.name == "README.md":
        text = SOURCE.sub("", text)
    for before, after in PROSE.items():
        text = text.replace(before, after)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report the files that still have pre-release wording",
    )
    arguments = parser.parse_args()
    pending = []
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        new = rewrite(text, path)
        if new == text:
            continue
        pending.append(path.relative_to(ROOT))
        if not arguments.check:
            path.write_text(new, encoding="utf-8", newline="\n")
    verb = "has" if arguments.check else "rewrote"
    for path in pending:
        print(f"{verb} pre-release wording: {path}")
    if arguments.check and pending:
        print("Run `python tools/prepare_release.py` and commit before tagging.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
