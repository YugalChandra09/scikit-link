"""Generate the API reference pages from the docstrings of the package.

Writes one Markdown page per public module to docs/content/api/, and the
overview api/index.md that lists every public object by topic. The pages are
build output: they are not committed and are regenerated before every site
build.

Cross-references are resolved after rendering: links to documented objects
point at their page and anchor, links to scikit-learn, NumPy and Python objects
point at their documentation, and links to anything else become plain text.
Sphinx roles such as :class:`~sklearn.pipeline.Pipeline` are converted the same
way.

Usage: python docs/scripts/build_api.py
"""

import builtins
import json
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
_ANCHOR = re.compile(r"\{#([\w.]+)\}")
_LINK = re.compile(r"\[([^\]]+)\]\(#([^)]+)\)")
_ROLE = re.compile(r":(?:py:)?(?:class|func|meth|attr|mod|data|exc|obj):`(~?)([\w.]+)`")

SKLEARN = "https://scikit-learn.org/stable/modules/generated/{}.html"
NUMPY = "https://numpy.org/doc/stable/reference/generated/{}.html"
# These public objects are documented on a guide or their parent class page.
EXTERNAL_PAGES = {
    "numpy.timedelta64": "https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.timedelta64",
    "sklearn.model_selection.BaseCrossValidator": "https://scikit-learn.org/stable/modules/cross_validation.html",
}
PYTHON_BUILTIN = "https://docs.python.org/3/library/functions.html#{}"
PYTHON_EXCEPTION = "https://docs.python.org/3/library/exceptions.html#{}"
# Built-in types documented with the standard types, not with the functions.
PYTHON_STDTYPE = "https://docs.python.org/3/library/stdtypes.html#{}"
STDTYPES = {"bytes", "dict", "frozenset", "list", "range"}
STDTYPES |= {"set", "str", "tuple"}
PYTHON_CONSTANT = "https://docs.python.org/3/library/constants.html#{}"
CONSTANTS = {"None", "True", "False", "Ellipsis", "NotImplemented"}
PYTHON_MODULES = {
    "datetime": "https://docs.python.org/3/library/datetime.html#{}",
    "typing": "https://docs.python.org/3/library/typing.html#{}",
    "collections": "https://docs.python.org/3/library/collections.abc.html#{}",
    "os": "https://docs.python.org/3/library/os.html#{}",
}

# Topics of the overview page: (title, one sentence, modules).
TOPICS = [
    ("Data", "Describe tables, keys and relationships.", ["sklink.database"]),
    (
        "Features",
        "Turn related tables into columns for any estimator.",
        ["sklink.feature_extraction"],
    ),
    (
        "Models",
        "Trees, forests, gradient boosting and isolation forests on related tables.",
        ["sklink.tree", "sklink.ensemble"],
    ),
    (
        "Clustering",
        "Group entities by their related rows, without labels.",
        ["sklink.cluster"],
    ),
    (
        "Composition",
        "Fit scikit-learn transformers on the tables of a database.",
        ["sklink.compose"],
    ),
    ("Evaluation", "Validation for temporal data.", ["sklink.model_selection"]),
    ("Inspection", "Read, explain and export fitted models.", ["sklink.inspection"]),
    (
        "Plotting",
        "Draw a schema, a fitted model or one prediction.",
        ["sklink.plotting"],
    ),
    (
        "Datasets",
        "Synthetic problems with known rules and a small example database.",
        ["sklink.datasets"],
    ),
    (
        "Extending",
        "Primitives, expressions and the evaluation engine.",
        ["sklink.primitives", "sklink.expressions", "sklink.engine"],
    ),
    (
        "Utilities",
        "Configuration, versions, errors, warnings and checks for estimator authors.",
        [
            "sklink",
            "sklink.exceptions",
            "sklink.utils.validation",
            "sklink.utils.estimator_checks",
        ],
    ),
]


# Pages of the user guide that teach each object, linked from its reference.
TUTORIALS = "../tutorials/"
GUIDES: dict[str, list[tuple[str, str]]] = {
    "Database": [
        ("Describe your database", TUTORIALS + "describe-your-database"),
        ("Load relational data", "../cookbook/loading-data"),
        ("Audit an entity join", "../cookbook/loading-data#audit-entity-joins"),
    ],
    "detach": [("Save, load and deploy", TUTORIALS + "save-and-deploy")],
    "rebind": [
        ("Save, load and deploy", TUTORIALS + "save-and-deploy"),
        ("Check a cutoff against a snapshot", "../cookbook/loading-data#audit-cutoff"),
    ],
    "set_config": [("Fit faster", "../cookbook/performance")],
    "RelationalFeaturizer": [
        ("Relational features", TUTORIALS + "relational-features"),
        ("Use with scikit-learn", "../guides/scikit-learn"),
    ],
    "RelationalDecisionTreeClassifier": [
        ("Relational decision trees", TUTORIALS + "relational-decision-trees"),
        ("Tune trees and forests", "../guides/tune-trees-and-forests"),
    ],
    "RelationalDecisionTreeRegressor": [
        ("Relational decision trees", TUTORIALS + "relational-decision-trees"),
        ("Tune trees and forests", "../guides/tune-trees-and-forests"),
    ],
    "RelationalRandomForestClassifier": [
        ("Relational random forests", TUTORIALS + "relational-random-forests"),
        ("Tune trees and forests", "../guides/tune-trees-and-forests"),
    ],
    "RelationalRandomForestRegressor": [
        ("Relational random forests", TUTORIALS + "relational-random-forests"),
        ("Tune trees and forests", "../guides/tune-trees-and-forests"),
    ],
    "RelationalGradientBoostingClassifier": [
        ("Relational gradient boosting", TUTORIALS + "relational-gradient-boosting"),
        ("Tune gradient boosting", "../guides/tune-gradient-boosting"),
        ("Case study: churn end to end", "../case-studies/subscription-churn"),
    ],
    "RelationalGradientBoostingRegressor": [
        ("Relational gradient boosting", TUTORIALS + "relational-gradient-boosting"),
        ("Tune gradient boosting", "../guides/tune-gradient-boosting"),
        (
            "Case study: forecasts with intervals",
            "../case-studies/machine-condition-intervals",
        ),
    ],
    "RelationalIsolationForest": [
        ("Find unusual entities", TUTORIALS + "anomaly-detection"),
        (
            "Case study: segments and anomalies",
            "../case-studies/segment-and-flag-accounts",
        ),
    ],
    "RelationalKMeans": [("Cluster entities", TUTORIALS + "clustering")],
    "RelationalClusteringTree": [
        ("Cluster entities", TUTORIALS + "clustering"),
        (
            "Case study: segments and anomalies",
            "../case-studies/segment-and-flag-accounts",
        ),
    ],
    "TransformedTablesEstimator": [
        (
            "Transform the tables with scikit-learn",
            "../guides/scikit-learn#transform-the-tables-with-scikit-learn",
        ),
    ],
    "TemporalCutoffSplit": [
        ("Time, cutoffs and temporal cross-validation", TUTORIALS + "time-and-cutoffs"),
        ("Model selection", TUTORIALS + "model-selection"),
    ],
    "aggregate_importances": [
        ("Inspect and explain", TUTORIALS + "inspect-and-explain")
    ],
    "describe_expressions": [
        ("Inspect and explain", TUTORIALS + "inspect-and-explain")
    ],
    "explain": [("Inspect and explain", TUTORIALS + "inspect-and-explain")],
    "export_text": [("Inspect and explain", TUTORIALS + "inspect-and-explain")],
    "export_dict": [("Inspect and explain", TUTORIALS + "inspect-and-explain")],
    "export_json": [("Inspect and explain", TUTORIALS + "inspect-and-explain")],
    "load_shop": [("Quickstart", "../getting-started/quickstart")],
    "make_relational_classification": [
        ("Case study: scikit-learn toolbox", "../case-studies/scikit-learn-toolbox"),
    ],
    "register_primitive": [("Custom primitives", TUTORIALS + "custom-primitives")],
    "Primitive": [("Custom primitives", TUTORIALS + "custom-primitives")],
    "parse": [("Custom primitives and expressions", TUTORIALS + "custom-primitives")],
}
for _display in [
    "SchemaDisplay",
    "TreeDisplay",
    "ForestDisplay",
    "ImportanceDisplay",
    "ExplanationDisplay",
    "SearchDisplay",
    "FeatureCoverageDisplay",
    "LeafSupportDisplay",
    "CutoffSplitDisplay",
    "LiveFit",
]:
    GUIDES[_display] = [("Plot schemas, trees and predictions", TUTORIALS + "plotting")]
_OBJECT = re.compile(r"^## `([\w.]+)` \{#[\w.]+\}$", flags=re.MULTILINE)


def _guides_line(pending: list[tuple[str, str]]) -> str:
    return "**Guides:** " + ", ".join(f"[{label}]({url})" for label, url in pending)


def add_guides(body: str) -> str:
    """Put a line of guide links before the parameters of each documented object."""
    out: list[str] = []
    pending: list[tuple[str, str]] = []
    for line in body.splitlines():
        match = _OBJECT.match(line)
        if pending and (match or line.startswith(("**Parameters:**", "### "))):
            out += [_guides_line(pending), ""]
            pending = []
        if match:
            pending = list(GUIDES.get(match.group(1).rsplit(".", 1)[-1], []))
        out.append(line)
    if pending:
        out += ["", _guides_line(pending)]
    return "\n".join(out)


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
    body = add_guides(body)
    # griffe2md puts a dash before member summaries and raised errors; use colons.
    return body.replace(") \u2013 ", "): ").replace("</code> \u2013 ", "</code>: ")


def public_path(target: str) -> str:
    """Drop private module segments, as in sklink.database._database.Database."""
    return ".".join(
        part
        for part in target.split(".")
        if not part.startswith("_") or part.startswith("__")
    )


def external_url(target: str) -> str | None:
    if target in EXTERNAL_PAGES:
        return EXTERNAL_PAGES[target]
    head, _, name = target.partition(".")
    last = target.rsplit(".", 1)[-1]
    if head == "sklearn":
        parent = target.rsplit(".", 1)[0]
        if parent.rsplit(".", 1)[-1][:1].isupper():
            return f"{SKLEARN.format(parent)}#{target}"
        # scikit-learn has pages for public objects, not for modules.
        return (
            SKLEARN.format(target)
            if last[:1].isupper() or target.count(".") >= 2
            else None
        )
    if head in {"numpy", "np"}:
        return (
            NUMPY.format("numpy." + name) if name and name != "typing.NDArray" else None
        )
    if head in PYTHON_MODULES and name:
        return PYTHON_MODULES[head].format(target)
    if "." not in target and hasattr(builtins, target):
        obj = getattr(builtins, target)
        if isinstance(obj, type) and issubclass(obj, BaseException):
            return PYTHON_EXCEPTION.format(target)
        if target in CONSTANTS:
            return PYTHON_CONSTANT.format(target)
        if target in STDTYPES:
            return PYTHON_STDTYPE.format(target)
        return PYTHON_BUILTIN.format(target)
    return None


def resolve(target: str, page: str, anchors: dict[str, str]) -> str | None:
    """URL of a cross-reference target, or None when it should be plain text."""
    for candidate in (target, public_path(target)):
        if candidate in anchors:
            owner = anchors[candidate]
            return f"#{candidate}" if owner == page else f"./{owner}#{candidate}"
    return external_url(target)


def link_references(text: str, page: str, anchors: dict[str, str]) -> str:
    def link(match: re.Match[str]) -> str:
        label, target = match.groups()
        url = resolve(target, page, anchors)
        return f"[{label}]({url})" if url else label

    def role(match: re.Match[str]) -> str:
        short, target = match.groups()
        label = f"`{target.rsplit('.', 1)[-1] if short else target}`"
        url = resolve(target, page, anchors)
        return f"[{label}]({url})" if url else label

    return _LINK.sub(link, _ROLE.sub(role, text))


def front_matter(module: griffe.Module) -> list[str]:
    summary = module.docstring.value.splitlines()[0] if module.docstring else ""
    description = f"API reference of {module.path}. {summary}".rstrip()
    return [
        "---",
        f"title: {module.path}",
        # JSON strings are valid YAML, and summaries may contain colons.
        f"description: {json.dumps(description)}",
        "editLink: false",
        "---",
    ]


def overview(modules: dict[str, griffe.Module]) -> str:
    lines = [
        "---",
        "title: API reference",
        "description: Every public class and function of scikit-link, grouped by "
        "what you use it for, with links to the reference generated from docstrings.",
        "editLink: false",
        "---",
        "",
        "# API reference",
        "",
        "**Look up parameters, return values and examples by class or function.**",
        "To fit your first model, follow the",
        "[shop quickstart](../getting-started/quickstart).",
        "If you already have a fitted model, [inspect its rules](#inspection) or",
        "[plot a prediction](#plotting).",
        "",
    ]
    for title, sentence, paths in TOPICS:
        lines += [
            f"## {title}",
            "",
            sentence,
            "",
            "| Object | Module | Summary |",
            "| --- | --- | --- |",
        ]
        for path in paths:
            module = modules[path]
            for name in sorted(module.exports or []):
                member = module.get_member(name)
                target = member.final_target if member.is_alias else member
                if path == "sklink" and public_path(target.parent.path) != "sklink":
                    continue  # re-exported from a submodule listed elsewhere
                if name.startswith("__"):
                    continue  # dunder exports, such as __version__, are not rendered
                docstring = (
                    target.docstring.value.strip().splitlines()[0]
                    if target.docstring
                    else ""
                )
                docstring = _ROLE.sub(
                    lambda m: f"`{m.group(2).rsplit('.', 1)[-1]}`", docstring
                )
                docstring = re.sub(r"``([^`]+)``", r"`\1`", docstring).replace(
                    "|", "\\|"
                )
                kind = "()" if target.is_function else ""
                lines.append(
                    f"| [`{name}{kind}`](./{path}#{path}.{name}) "
                    f"| `{path}` | {docstring} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    package = griffe.load(PACKAGE, docstring_parser="numpy")
    assert isinstance(package, griffe.Module)
    API_DIR.mkdir(parents=True, exist_ok=True)
    for stale in API_DIR.glob(f"{PACKAGE}*.md"):
        stale.unlink()
    modules = public_modules(package)
    bodies = {module.path: render_page(module) for module in modules}
    anchors = {
        anchor: page
        for page, body in bodies.items()
        for anchor in _ANCHOR.findall(body)
    }
    for module in modules:
        body = link_references(bodies[module.path], module.path, anchors)
        # v-pre: docstrings are text, never Vue templates.
        page_text = "\n".join(
            [*front_matter(module), "", "::: v-pre", "", body.strip(), "", ":::", ""]
        )
        page = API_DIR / f"{module.path}.md"
        page.write_text(page_text, encoding="utf-8", newline="\n")
        print(f"wrote {page.relative_to(API_DIR.parents[2])}")
    index = API_DIR / "index.md"
    index.write_text(
        overview({module.path: module for module in modules}),
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {index.relative_to(API_DIR.parents[2])}")


if __name__ == "__main__":
    main()
