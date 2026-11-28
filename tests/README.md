# Tests

Behavior is tested through the public API, at the highest level where it can be
reproduced at reasonable cost. Unit tests are the exception and need a written
justification. The full policy is in [AGENTS.md](../AGENTS.md#testing-policy).

| Folder | Contents |
|---|---|
| `contract/` | scikit-learn estimator checks, relational checks, metadata routing and interoperability with scikit-learn meta-estimators, parametrized over every public estimator |
| `e2e/` | Complete user flows and predictive-quality checks with fixed margins |
| `integration/` | Several real modules together: engine against a naive oracle, leakage, determinism, persistence, project tooling |
| `unit/` | Only tests whose docstring starts with `Justification (<code>): ...` |

`tools/check_unit_test_justification.py` fails the lint session when a test under
`unit/` has no justification. Tests marked `slow` or `network` do not run by
default. The browser tests of `sklink.plotting` need Playwright, which is in the
separate `browser` dependency group; without it they are skipped, and the
`tests_browser` session installs it with Chromium.

```powershell
uv run pytest                       # default suite
uv run pytest tests/e2e -k version  # a selection
uv run pytest -m slow               # long-running tests
uv run nox -s tests_browser         # figures of sklink.plotting in Chromium
```
