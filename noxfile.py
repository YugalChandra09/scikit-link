"""Automation sessions. Run `uv run nox -l` to list them.

Every session installs from `uv.lock`, so local runs and CI use the same versions.
"""

import shutil
from pathlib import Path

import nox

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint", "types", "tests"]
nox.options.reuse_existing_virtualenvs = True

PYTHONS = ["3.12", "3.13", "3.14", "3.15"]
MIN_PYTHON = PYTHONS[0]
ROOT = Path(__file__).parent
DOCS = ROOT / "docs"


def sync(session: nox.Session, *groups: str, extras: bool = False) -> None:
    """Install the project and the given dependency groups from the lock file."""
    args = ["uv", "sync", "--locked", "--no-default-groups"]
    for group in groups:
        args += ["--group", group]
    if extras:
        args.append("--all-extras")
    session.run_install(
        *args,
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )


@nox.session(python=MIN_PYTHON)
def lint(session: nox.Session) -> None:
    """Ruff, spelling, workflow audit and the unit-test justification guard."""
    sync(session, "lint")
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")
    session.run("codespell")
    session.run("zizmor", "--offline", ".github")
    session.run("python", "tools/check_unit_test_justification.py")


@nox.session(python=MIN_PYTHON)
def types(session: nox.Session) -> None:
    """Static type checking with mypy in strict mode."""
    sync(session, "types")
    session.run("mypy")


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Test suite with every optional dependency installed."""
    sync(session, "test", extras=True)
    session.run("pytest", "--cov", "--cov-report=term", *session.posargs)


@nox.session(python=MIN_PYTHON)
def tests_no_extras(session: nox.Session) -> None:
    """Test suite with only the required dependencies."""
    sync(session, "test")
    session.run("pytest", *session.posargs)


@nox.session(python=MIN_PYTHON)
def tests_min(session: nox.Session) -> None:
    """Test suite against the lowest versions allowed by pyproject.toml."""
    session.run_install(
        "uv",
        "pip",
        "install",
        "--resolution=lowest-direct",
        "--editable=.",
        "--group=test",
        f"--python={session.virtualenv.location}",
    )
    session.run("uv", "pip", "list", f"--python={session.virtualenv.location}")
    session.run("pytest", *session.posargs)


@nox.session(python=MIN_PYTHON)
def docs(session: nox.Session) -> None:
    """Generate the API reference and build the site (needs Node.js)."""
    sync(session, "docs")
    session.run("python", "docs/scripts/build_api.py")
    with session.chdir(DOCS):
        session.run("npm", "ci", external=True)
        session.run("npm", "run", "docs:build:all", external=True)


@nox.session(python=MIN_PYTHON)
def build(session: nox.Session) -> None:
    """Build sdist and wheel, validate metadata and smoke-test the wheel."""
    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    session.run("uv", "build", external=True)
    artifacts = sorted(str(path) for path in dist.glob("scikit_link-*"))
    session.run("uvx", "twine", "check", "--strict", *artifacts, external=True)
    wheel = next(path for path in artifacts if path.endswith(".whl"))
    session.run_install(
        "uv", "pip", "install", wheel, f"--python={session.virtualenv.location}"
    )
    session.run("python", "-c", "import sklink; sklink.show_versions()")
