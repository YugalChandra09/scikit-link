"""Run the Python examples of the documentation and check their printed output.

Every ```python block of a page runs in order, in one namespace per page, from a
temporary working directory. A ```text block that directly follows an
``<!-- output -->`` line, or that is titled ``[output]`` in a code group, holds
what the previous Python block prints; the check
fails when it differs. ``<!-- skip -->`` on the line before a block skips it.

An SVG that the examples save into the working directory is a figure of the
page when the page shows ``./figures/<the same name>``: the check fails when
the saved figure differs from that file, ignoring the random element ids, and
``--update`` rewrites it. A figure whose file contains ``<!-- Exported from``
was adjusted by hand after export and is left alone.

Pages run in parallel, one process each, on as many processes as there are
cores (``--jobs`` sets another number).

Usage:
    python docs/scripts/check_examples.py              # check every page
    python docs/scripts/check_examples.py PAGE...      # check some pages
    python docs/scripts/check_examples.py --update     # rewrite outputs and figures
    python docs/scripts/check_examples.py --jobs 1     # one page at a time
"""

import argparse
import concurrent.futures
import contextlib
import io
import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

DOCS = Path(__file__).parents[1]
ROOTS = [DOCS / "content", DOCS / "site"]
README = DOCS.parent / "README.md"
SKIPPED_DIRS = {"api", "node_modules", ".vitepress"}
FENCE = re.compile(r"^```(\w+)?([^\n]*)\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)
OUTPUT_MARK = "<!-- output -->"
SKIP_MARK = "<!-- skip -->"
FIGURE = re.compile(r"\./figures/([\w.-]+\.svg)")
# Displays give each figure a random id, so two drawings of the same figure differ.
RANDOM_ID = re.compile(r"skl-[0-9a-f]+")
# Marks a figure exported once and then adjusted by hand: it is not compared.
HAND_TUNED = "<!-- Exported from"


def pages(arguments: list[str]) -> list[Path]:
    if arguments:
        return [Path(argument).resolve() for argument in arguments]
    found = [README]
    for root in ROOTS:
        for page in sorted(root.rglob("*.md")):
            if not SKIPPED_DIRS.intersection(page.relative_to(root).parts):
                found.append(page)
    return found


def previous_line(text: str, position: int) -> str:
    before = text[:position].rstrip("\n")
    return before[before.rfind("\n") + 1 :].strip()


def normalize(output: str) -> str:
    return "\n".join(line.rstrip() for line in output.strip("\n").splitlines())


def normalize_figure(svg: str) -> str:
    """Drop what changes between two drawings, or under the pre-commit fixers."""
    lines = RANDOM_ID.sub("", svg).splitlines()
    return "\n".join(line.rstrip() for line in lines).strip()


def check_figures(page: Path, text: str, directory: Path, update: bool) -> list[str]:
    """Compare the figures the examples saved with those the page shows."""
    failures: list[str] = []
    for name in sorted(set(FIGURE.findall(text))):
        saved, shown = directory / name, page.parent / "figures" / name
        if not saved.exists():
            continue  # a figure drawn by hand, not by the examples
        if shown.exists() and HAND_TUNED in shown.read_text(encoding="utf-8"):
            continue  # an export adjusted by hand after drawing
        drawn = saved.read_text(encoding="utf-8")
        current = shown.read_text(encoding="utf-8") if shown.exists() else None
        if current is not None and normalize_figure(current) == normalize_figure(drawn):
            continue
        if update:
            shown.parent.mkdir(exist_ok=True)
            shown.write_text(drawn.rstrip() + "\n", encoding="utf-8", newline="\n")
        else:
            failures.append(
                f"{page.name}: figures/{name} differs from what the examples draw"
            )
    return failures


def run_page(page: Path, update: bool) -> list[str]:
    """Run the examples of one page and return its failures."""
    text = page.read_text(encoding="utf-8")
    blocks = list(FENCE.finditer(text))
    if not any(block.group(1) == "python" for block in blocks):
        return []
    failures: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    namespace: dict[str, object] = {"__name__": "__main__"}
    printed: str | None = None
    with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
        for block in blocks:
            language, title, code = block.group(1), block.group(2), block.group(3)
            marker = previous_line(text, block.start())
            if marker == SKIP_MARK:
                continue
            if language == "python":
                buffer = io.StringIO()
                line = text.count("\n", 0, block.start()) + 1
                try:
                    with contextlib.redirect_stdout(buffer), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        exec(compile(code, f"{page.name}:{line}", "exec"), namespace)
                except Exception as error:
                    failures.append(
                        f"{page.name}:{line}: {type(error).__name__}: {error}"
                    )
                    return failures
                printed = (printed or "") + buffer.getvalue()
            elif language == "text" and (marker == OUTPUT_MARK or "[output]" in title):
                if printed is None:
                    failures.append(
                        f"{page.name}: output block without a Python block before it"
                    )
                elif normalize(code) != normalize(printed):
                    if update:
                        replacements.append(
                            (block.start(3), block.end(3), normalize(printed) + "\n")
                        )
                    else:
                        line = text.count("\n", 0, block.start()) + 1
                        failures.append(
                            f"{page.name}:{line}: output differs\n"
                            f"--- expected\n{normalize(code)}\n"
                            f"--- printed\n{normalize(printed)}"
                        )
                printed = None
        failures += check_figures(page, text, Path(directory), update)
    for start, end, new in reversed(replacements):
        text = text[:start] + new + text[end:]
    if replacements:
        page.write_text(text, encoding="utf-8", newline="\n")
    return failures


def timed_run(page: Path, update: bool) -> tuple[list[str], float]:
    """Run one page; return its failures and how long it took."""
    start = time.perf_counter()
    failures = run_page(page, update)
    return failures, time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "pages", nargs="*", help="Markdown pages to check (default: all)"
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="rewrite output blocks with what the code prints",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="pages run at the same time (default: the number of cores)",
    )
    arguments = parser.parse_args()
    # Hash randomization is fixed at startup: restart once with a fixed seed so
    # that outputs depending on set or dict order of strings are reproducible.
    if os.environ.get("PYTHONHASHSEED") != "0":
        environment = {**os.environ, "PYTHONHASHSEED": "0"}
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)
    failures: list[str] = []
    found = pages(arguments.pages)
    jobs = max(1, min(arguments.jobs, len(found)))
    if jobs > 1:
        # Pages running side by side would each start one OpenMP thread per
        # core, and the threads would fight over the cores (many times slower).
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    # Each page runs in a fresh process, so that no page depends on state that
    # another left behind. Results are printed in page order.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=jobs, max_tasks_per_child=1
    ) as executor:
        runs = [
            (page, executor.submit(timed_run, page, arguments.update)) for page in found
        ]
        for page, run in runs:
            page_failures, elapsed = run.result()
            failures += page_failures
            status = "FAIL" if page_failures else "ok"
            shown = (
                page.relative_to(DOCS.parent)
                if page.is_relative_to(DOCS.parent)
                else page
            )
            print(f"{status:4} {elapsed:6.1f}s  {shown}", flush=True)
    for failure in failures:
        print(f"\n{failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
