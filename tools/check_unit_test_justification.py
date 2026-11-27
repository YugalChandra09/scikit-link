"""Fail when a test under tests/unit has no written justification.

The project prefers integration and end-to-end tests. A unit test is accepted only
when its docstring starts with ``Justification (<code>): <reason>``, where the
code is one of the accepted reasons listed in AGENTS.md.

Usage: python tools/check_unit_test_justification.py [UNIT_TEST_DIR]
"""

import ast
import re
import sys
from pathlib import Path

ACCEPTED_CODES = (
    "numeric-kernel",
    "persistent-format",
    "error-message",
    "regression",
    "cost",
)
_PATTERN = re.compile(r"Justification \((?P<code>[a-z-]+)\): \S")


def _problem(docstring: str | None) -> str | None:
    if docstring is None:
        return "has no docstring"
    match = _PATTERN.match(docstring)
    if match is None:
        return "docstring does not start with 'Justification (<code>): <reason>'"
    if match["code"] not in ACCEPTED_CODES:
        return f"unknown justification code {match['code']!r}"
    return None


def find_unjustified(unit_dir: Path) -> list[str]:
    """Return one message per test function without a valid justification."""
    messages = []
    # The file names pytest collects by default.
    paths = {*unit_dir.rglob("test_*.py"), *unit_dir.rglob("*_test.py")}
    for path in sorted(paths):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if not node.name.startswith("test"):
                continue
            problem = _problem(ast.get_docstring(node))
            if problem is not None:
                messages.append(f"{path}:{node.lineno}: {node.name} {problem}")
    return messages


def main(argv: list[str]) -> int:
    unit_dir = Path(argv[1]) if len(argv) > 1 else Path("tests/unit")
    if not unit_dir.is_dir():
        print(f"{unit_dir} does not exist: no unit tests to check.")
        return 0
    messages = find_unjustified(unit_dir)
    for message in messages:
        print(message)
    if messages:
        print(
            f"\n{len(messages)} unit test(s) without a valid justification. "
            f"Accepted codes: {', '.join(ACCEPTED_CODES)}. See AGENTS.md."
        )
        return 1
    print("Every unit test carries a justification.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
