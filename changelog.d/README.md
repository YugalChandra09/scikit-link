# Changelog fragments

Every change that users can notice adds one file here. The release notes are
assembled from these files with [towncrier](https://towncrier.readthedocs.io/).

Name the file `<issue-or-PR-number>.<type>.md`, or `+<short-slug>.<type>.md` when
there is no issue. Types:

| Type | Use it for |
|---|---|
| `feature` | New behavior |
| `bugfix` | A fixed bug |
| `removal` | Deprecations and removals |
| `doc` | Documentation changes worth announcing |
| `misc` | Maintenance, such as packaging or tooling, with no change in behavior |

Write one or two sentences in the past tense, addressed to users:

```text
changelog.d/42.feature.md
Added `RelationalFeaturizer.get_feature_names_out`.
```

Preview the next release notes without changing any file:

```powershell
uv run towncrier build --draft --version X.Y.Z
```
