"""The guard that keeps unjustified unit tests out must itself reject them."""

import subprocess
import sys
from pathlib import Path

GUARD = Path(__file__).parents[2] / "tools" / "check_unit_test_justification.py"

JUSTIFIED = '''
def test_prefix_sums():
    """Justification (numeric-kernel): offsets are easy to get wrong by one."""
'''
NO_DOCSTRING = """
def test_getter():
    assert True
"""
UNKNOWN_CODE = '''
class TestThing:
    def test_default(self):
        """Justification (coverage): raises the coverage number."""
'''


def run_guard(unit_dir):
    return subprocess.run(
        [sys.executable, str(GUARD), str(unit_dir)], capture_output=True, text=True
    )


def test_guard_accepts_justified_tests_and_rejects_the_rest(tmp_path):
    (tmp_path / "test_ok.py").write_text(JUSTIFIED, encoding="utf-8")
    assert run_guard(tmp_path).returncode == 0

    (tmp_path / "test_bad.py").write_text(NO_DOCSTRING, encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "test_code.py").write_text(UNKNOWN_CODE, encoding="utf-8")
    (tmp_path / "suffix_test.py").write_text(
        NO_DOCSTRING.replace("test_getter", "test_suffix"), encoding="utf-8"
    )
    result = run_guard(tmp_path)

    assert result.returncode == 1
    assert "test_getter has no docstring" in result.stdout
    assert "test_suffix has no docstring" in result.stdout
    assert "test_default unknown justification code 'coverage'" in result.stdout
    assert "test_prefix_sums" not in result.stdout


def test_guard_passes_when_there_are_no_unit_tests(tmp_path):
    assert run_guard(tmp_path / "missing").returncode == 0
