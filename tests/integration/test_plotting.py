"""sklink.plotting on fitted relational trees, forests and databases.

The models are fitted once per module on a small seeded synthetic database. The
``mixed`` population adds to ``X`` a categorical column ``segment`` and a column
``score`` that is missing for a quarter of the samples of class 1, and the database has
missing values, so that trees ask categorical questions and questions on
missing values, and explanations meet missing values. ``X`` is a pandas
DataFrame when pandas is installed and a NumPy array otherwise.

Figures are checked through what they publish: the SVG parsed as XML, the HTML
fragment, the text summary and the JSON data.
"""

import importlib.util
import itertools
import json
import re
import subprocess
import sys
import tempfile
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from sklink import Database, detach
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import (
    aggregate_importances,
    describe_expressions,
    explain,
    export_dict,
    export_text,
)
from sklink.plotting import (
    ExplanationDisplay,
    FeatureCoverageDisplay,
    ImportanceDisplay,
    SchemaDisplay,
    TreeDisplay,
)
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)
from sklink.utils import _testing  # noqa: PLC2701

RELATIONAL = {"entity": "customers", "key": 0}
PANDAS = importlib.util.find_spec("pandas") is not None
SVG = "{http://www.w3.org/2000/svg}"
#: Class labels longer than a leaf card shows, one of them in wide characters.
LONG_LABELS = [
    "a customer who orders every single week of the year",
    "顧客は毎月一回だけ注文して残りの期間は何も買わない人たち",
    "occasional",
]


def head(X, n):
    return X.iloc[:n] if hasattr(X, "iloc") else X[:n]


@pytest.fixture(scope="module")
def mixed():
    db, X, y = make_relational_classification(
        160, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    rng = np.random.RandomState(0)
    segment = np.where(
        rng.rand(len(X)) < 0.5,
        np.where(y == 1, "a", "b"),
        rng.choice(["a", "b", "c"], len(X)),
    )
    score = np.where((y == 1) & (rng.rand(len(X)) < 0.25), np.nan, 1.0)
    if PANDAS:
        X = X.assign(segment=segment, score=score)
    else:
        X = np.column_stack(
            [X[:, 0].astype(object), segment.astype(object), score.astype(object)]
        )
    return db, X, y


@pytest.fixture(scope="module")
def models(mixed):
    db, X, y = mixed
    # One learned condition per aggregate: the panels below read the
    # categorical, missing-value and lookup splits these trees make with it.
    common = {**RELATIONAL, "max_conditions": 1, "random_state": 0}
    return {
        "tree": RelationalDecisionTreeClassifier(db, max_depth=5, **common).fit(X, y),
        "regressor": RelationalDecisionTreeRegressor(db, max_depth=4, **common).fit(
            X, y + 0.5 * np.arange(len(y)) / len(y)
        ),
        "forest": RelationalRandomForestClassifier(
            db, n_estimators=5, max_depth=3, **common
        ).fit(X, y),
        "multiclass": _multiclass_tree(),
    }


def _multiclass_tree():
    """A tree with three classes whose labels are longer than a leaf card."""
    db, X, y = make_relational_classification(120, n_classes=3, random_state=0)
    labels = np.array(LONG_LABELS, dtype=object)
    return RelationalDecisionTreeClassifier(
        db, **RELATIONAL, max_depth=3, random_state=0
    ).fit(X, labels[y])


def displays(models, mixed):
    """Every figure that the fitted models give, by name."""
    db, X, _ = mixed
    return {
        "schema-database": SchemaDisplay.from_database(db, entity="customers"),
        "schema-tree": SchemaDisplay.from_estimator(models["tree"]),
        "schema-forest": SchemaDisplay.from_estimator(models["forest"]),
        "tree": TreeDisplay.from_estimator(models["tree"], X),
        "tree-full": TreeDisplay.from_estimator(models["tree"], X, max_depth=None),
        "tree-multiclass": TreeDisplay.from_estimator(models["multiclass"]),
        "regressor": TreeDisplay.from_estimator(models["regressor"], X),
        "explanation": ExplanationDisplay.from_estimator(models["tree"], X, sample=3),
        "explanation-regressor": ExplanationDisplay.from_estimator(
            models["regressor"], X
        ),
        "explanation-forest": ExplanationDisplay.from_estimator(models["forest"], X),
        "importance": ImportanceDisplay.from_estimator(models["tree"]),
        "importance-forest": ImportanceDisplay.from_estimator(models["forest"], top=3),
    }


@pytest.fixture(scope="module")
def figures(models, mixed):
    return displays(models, mixed)


def parse_svg(display, **kwargs):
    return ET.fromstring(display.to_svg(**kwargs))


def classes(element):
    return set((element.get("class") or "").split())


def boxes(root, kind):
    """``(x, y, width, height)`` of the rects of class ``kind``."""
    return [
        tuple(float(r.get(k)) for k in ("x", "y", "width", "height"))
        for r in root.iter(f"{SVG}rect")
        if kind in classes(r)
    ]


def edge_labels(root):
    """``(box, text, title)`` of every edge label of a tree."""
    out = []
    for g in root.iter(f"{SVG}g"):
        if "elab" in classes(g):
            rect = g.find(f"{SVG}rect")
            box = tuple(float(rect.get(k)) for k in ("x", "y", "width", "height"))
            out.append((box, g.find(f"{SVG}text").text, g.find(f"{SVG}title").text))
    return out


def node_groups(root):
    """The groups of the drawn tree nodes, by node id."""
    return {
        int(g.get("data-node")): g
        for g in root.iter(f"{SVG}g")
        if g.get("data-node") is not None
    }


def panel(html, node):
    """The detail panel of ``node`` in the HTML of a tree."""
    return re.search(rf'data-panel="{node}"[^>]*>(.*?)</section>', html).group(1)


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


@pytest.mark.parametrize(
    "name",
    [
        "schema-database",
        "schema-tree",
        "schema-forest",
        "tree",
        "tree-full",
        "tree-multiclass",
        "regressor",
        "explanation",
        "explanation-regressor",
        "explanation-forest",
        "importance",
        "importance-forest",
    ],
)
def test_every_figure_renders_self_contained_svg_html_and_text(figures, name):
    """Each figure is valid SVG, an HTML fragment that loads nothing from the
    network, a text summary, and the bundle that notebooks show."""
    display = figures[name]
    root = parse_svg(display)
    assert root.tag == f"{SVG}svg"
    assert float(root.get("width")) > 0
    html = display.to_html()
    assert html.startswith('<div class="skl"')
    assert "<svg" in html
    assert "<script>" in html
    assert "sklinkPlot" in html
    urls = set(re.findall(r"https?://[^\s\"')]+", html))
    assert urls <= {"http://www.w3.org/2000/svg"}
    assert not re.search(r"\b(src|href)=", html)
    assert display.to_text().strip()
    bundle = display._repr_mimebundle_()
    assert set(bundle) == {"text/html", "text/plain"}
    assert bundle["text/plain"] == display.to_text()
    assert type(display).__name__ in repr(display)


@pytest.mark.parametrize("name", ["schema-tree", "tree", "explanation", "importance"])
def test_to_dict_is_json_and_rebuilds_the_same_figure(figures, name):
    """``to_dict`` is versioned JSON holding the inputs of the figure, so a
    figure can be saved and drawn again without the model."""
    display = figures[name]
    data = json.loads(json.dumps(display.to_dict()))
    assert data["format_version"] == 1
    assert data["kind"] == display._kind
    args = dict(data["data"])
    first = next(iter(args))
    rebuilt = type(display)(args.pop(first), **args)
    assert rebuilt.to_text() == display.to_text()
    assert rebuilt.to_dict() == data


@pytest.mark.parametrize("output", ["default", "pandas", "polars"])
def test_feature_coverage_counts_missing_values(shop_db, output):
    """A repeated row, unseen category and empty aggregate all count in coverage."""
    if output != "default":
        pytest.importorskip(output)
    featurizer = RelationalFeaturizer(
        shop_db,
        **RELATIONAL,
        handle_unknown_entity="empty",
        feature_names="safe",
        include=["age", "count(orders)", "mean(orders.amount)", "segment", "vip"],
    ).set_output(transform=output)
    featurizer.fit([[1], [2], [3]])
    X = [[99], [1], [7], [3], [99], [4]]
    display = FeatureCoverageDisplay.from_estimator(featurizer, X, top=3)
    data = json.loads(json.dumps(display.to_dict()))
    assert data["kind"] == "feature_coverage"
    assert data["data"] == {
        "missing_counts": {
            "age": 3,
            "count(orders)": 0,
            "mean(orders.amount)": 4,
            "segment": 4,
            "vip": 2,
        },
        "n_samples": 6,
        "top": 3,
    }
    rebuilt = FeatureCoverageDisplay(**data["data"])
    assert rebuilt.to_text() == display.to_text()
    assert "4 of 5 expressions with missing values" in display.to_text()
    root = parse_svg(rebuilt)
    assert root.findtext(f"{SVG}desc") == rebuilt.to_text()
    labels = [n.text for n in root.iter(f"{SVG}text")]
    assert labels.index("mean(orders.amount)") < labels.index("segment")
    assert labels.index("segment") < labels.index("age")
    assert "vip" not in labels
    assert "4 / 6 (66.7%)" in labels
    tracks = boxes(root, "track")
    bars = boxes(root, "missing")
    assert [bar[2] / track[2] for bar, track in zip(bars, tracks, strict=True)] == (
        pytest.approx([4 / 6, 4 / 6, 3 / 6], abs=0.0001)
    )


def test_feature_coverage_describes_a_complete_population(shop_db):
    X = [[1], [2]]
    featurizer = RelationalFeaturizer(
        shop_db, **RELATIONAL, include=["mean(orders.amount)"]
    ).fit(X)
    display = FeatureCoverageDisplay.from_estimator(featurizer, X)
    message = "No expression has missing values in 2 samples."
    assert message in display.to_text()
    assert message in "".join(parse_svg(display).itertext())


@pytest.mark.parametrize(
    ("counts", "n_samples", "message"),
    [
        ({"mean(orders.amount)": 0}, 0, "No samples to evaluate."),
        ({}, 5, "No expressions to evaluate."),
    ],
)
def test_feature_coverage_describes_an_empty_summary(counts, n_samples, message):
    display = FeatureCoverageDisplay(counts, n_samples)
    assert display.to_text() == message
    assert message in "".join(parse_svg(display).itertext())


def test_feature_coverage_renders_long_expression_names():
    name = "mean(orders.amount[" + "地域名" * 20 + " == 'a & b'])"
    display = FeatureCoverageDisplay({name: 2}, n_samples=3)
    root = parse_svg(display)
    labels = [n.text for n in root.iter(f"{SVG}text")]
    titles = [n.text for n in root.iter(f"{SVG}title")]
    assert f"{name} · 2 / 3 (66.7%) missing" in titles
    assert name not in labels
    assert "a & b'])" in "".join(labels)


@pytest.mark.parametrize("name", ["tree", "tree-full", "tree-multiclass", "regressor"])
def test_tree_cards_and_edge_labels_never_overlap(figures, name):
    """The layout keeps every node card and every edge label apart, whatever
    the depth and the length of the questions."""
    root = parse_svg(figures[name])
    cards = boxes(root, "card")
    assert len(cards) > 3
    for a, b in itertools.combinations(cards, 2):
        assert not overlap(a, b)
    labels = [box for box, _, _ in edge_labels(root)]
    assert labels
    for label, card in itertools.product(labels, cards):
        assert not overlap(label, card)
    for a, b in itertools.combinations(labels, 2):
        assert not overlap(a, b)


def test_tree_draws_the_decision_path_of_the_sample(models, mixed):
    """The cards and edges in the sample's decision path are the ones that
    explain gives, and the first drawn node of the path is selected."""
    _, X, _ = mixed
    tree = models["tree"]
    display = TreeDisplay.from_estimator(tree, head(X, 1), max_depth=None)
    [explanation] = explain(tree, head(X, 1))
    expected = {s["node"] for s in explanation["path"]} | {explanation["leaf"]}
    root = parse_svg(display)
    assert "traced" in classes(root)
    on_path = {
        int(g.get("data-node"))
        for g in root.iter(f"{SVG}g")
        if "path" in classes(g) and g.get("data-node") is not None
    }
    assert on_path == expected
    edges = [p for p in root.iter(f"{SVG}path") if {"edge", "path"} <= classes(p)]
    assert len(edges) == len(explanation["path"])
    html = display.to_html()
    shown = re.findall(r'<section class="skl-panel" data-panel="(\d+)">', html)
    assert shown == [str(explanation["leaf"])]


def test_tree_folds_subtrees_below_max_depth(models):
    """Below ``max_depth`` subtrees fold into their top node, which says how
    many nodes it hides; the text output folds at the same depth."""
    tree = models["tree"]
    full = export_dict(tree)
    nodes = full["nodes"]
    children = [nodes[nodes[0][side]] for side in ("left", "right")]
    folded = [c for c in children if not c["leaf"]]
    assert folded
    display = TreeDisplay(full, max_depth=1)
    drawn = node_groups(parse_svg(display))
    assert set(drawn) == {0} | {c["id"] for c in children}
    badges = re.findall(r">\+(\d+)<", display.to_svg())
    assert sum(int(b) for b in badges) == len(nodes) - 3
    assert len(badges) == len(folded)
    assert display.to_text().count("truncated branch") == len(folded)
    panels = re.findall(r'data-panel="(\d+)"', display.to_html())
    assert sorted(map(int, panels)) == sorted(drawn)


@pytest.mark.parametrize("max_depth", [1, 2])
def test_folded_node_badges_overlap_no_card_or_edge_label(models, max_depth):
    """The badge of a folded node sits in the gap after its card, clear of
    every card, every edge label and every other badge."""
    root = parse_svg(TreeDisplay.from_estimator(models["tree"], max_depth=max_depth))
    badges = [
        (float(c.get("cx")) - r, float(c.get("cy")) - r, 2 * r, 2 * r)
        for g in root.iter(f"{SVG}g")
        if "badge" in classes(g)
        for c in g.iter(f"{SVG}circle")
        for r in [float(c.get("r"))]
    ]
    assert badges
    others = boxes(root, "card") + [box for box, _, _ in edge_labels(root)]
    for badge, other in itertools.product(badges, others):
        assert not overlap(badge, other)
    for a, b in itertools.combinations(badges, 2):
        assert not overlap(a, b)
    width = float(root.get("width"))
    assert all(x + w <= width for x, _, w, _ in badges)


def test_tree_panels_describe_what_each_split_reads(models):
    """The detail of a split names its primitive, path and filter, as in
    describe_expressions, and lists the rules that lead to the node."""
    tree = models["tree"]
    html = TreeDisplay.from_estimator(tree, max_depth=None).to_html()
    entries = {e["name"]: e for e in describe_expressions(tree)}
    splits = [n for n in export_dict(tree)["nodes"] if not n["leaf"]]
    node, entry = next(
        (n, entries[n["expression_name"]])
        for n in splits
        if entries[n["expression_name"]]["primitive"]
        and entries[n["expression_name"]]["conditions"]
    )
    detail = panel(html, node["id"])
    assert "What it reads" in detail
    assert f"<dd>{entry['primitive']}</dd>" in detail
    assert f"<dd>customers → {entry['table']}</dd>" in detail
    assert f"<dd>{entry['table']}.{entry['column']}</dd>" in detail
    condition = entry["conditions"][0]
    assert f"{condition['column']} {condition['op']}" in detail
    assert "every sample starts here" in panel(html, 0)
    child = export_dict(tree)["nodes"][0]["left"]
    assert 'data-go="0"' in panel(html, child)


def _missing_split(tree):
    nodes = export_dict(tree)["nodes"]
    found = [n for n in nodes if not n["leaf"] and n["split"] == "missing"]
    assert found, "the fixture must give a split on missing values"
    return found[0]


def test_missing_value_splits_read_is_missing_everywhere(models):
    """A split on missing values reads ``is not missing`` / ``is missing`` on
    its edges, card, panel and rules, and every branch that receives missing
    values says ``or missing`` where export_text does."""
    tree = models["tree"]
    node = _missing_split(tree)
    name, left, right = node["expression_name"], node["left"], node["right"]
    display = TreeDisplay.from_estimator(tree, max_depth=None)
    root = parse_svg(display)
    labels = {(text, title) for _, text, title in edge_labels(root)}
    assert ("is not missing", "is not missing") in labels
    assert ("is missing", "is missing") in labels
    assert not any("inf" in text or "inf" in title for text, title in labels)
    group = node_groups(root)[node["id"]]
    assert group.find(f"{SVG}title").text.startswith(f"{name} is not missing;")
    assert group.get("aria-label").startswith(f"Node {node['id']}: {name} is not")
    html = display.to_html()
    assert f"{name} <span>is not missing</span>" in panel(html, node["id"])
    assert f"{name} is not missing</button>" in panel(html, left)
    assert f"{name} is missing</button>" in panel(html, right)
    ours = display.to_text().splitlines()
    theirs = export_text(tree).splitlines()
    assert len(ours) == len(theirs)
    assert f"{name} is not missing" in "\n".join(ours)
    for mine, reference in zip(ours, theirs, strict=True):
        assert mine.endswith("or missing") == reference.endswith("or missing")
        if " is missing" in reference or " is not missing" in reference:
            assert mine == reference
    assert any(line.endswith(" or missing") for line in ours)
    assert any(title.endswith(" or missing") for _, title in labels)


def test_explanations_read_missing_value_splits(models, mixed):
    """A sample whose value is missing reads ``is missing`` and the branch the
    tree learned for missing values; a present value reads ``is not
    missing``. Neither draws a number line."""
    _, X, _ = mixed
    tree = models["tree"]
    node = _missing_split(tree)
    name = node["expression_name"]
    seen = {}
    for explanation in explain(tree, X, max_samples=None):
        for step in explanation["path"]:
            if step["node"] == node["id"]:
                seen.setdefault(step["operator"], explanation["sample"])
    assert set(seen) == {"is missing", "is not missing"}
    missing = ExplanationDisplay.from_estimator(tree, X, sample=seen["is missing"])
    assert f"{name} is missing, goes right" in missing.to_text()
    present = ExplanationDisplay.from_estimator(tree, X, sample=seen["is not missing"])
    assert f"{name} = 1 is not missing, goes left" in present.to_text()
    for display, how in (
        (missing, "missing · learned to go right"),
        (present, "value 1 is not missing · goes left"),
    ):
        root = parse_svg(display)
        [row] = [
            g
            for g in root.iter(f"{SVG}g")
            if any(t.text == name for t in g.findall(f"{SVG}text"))
        ]
        assert how in ["".join(t.itertext()) for t in row.findall(f"{SVG}text")]
        assert row.find(f"{SVG}g") is None


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_explanation_of_an_infinite_value_draws_no_number_line(value):
    """An infinite value has no place on a number line: the row reads the
    value and the side it takes, and the figure draws without error."""
    step = {
        "node": 0,
        "expression": "max(orders.amount)",
        "value": value,
        "missing": False,
        "threshold": 2.5,
        "categories": None,
        "operator": ">" if value > 0 else "<=",
        "branch": "right" if value > 0 else "left",
    }
    explanation = {
        "sample": 0,
        "prediction": 1,
        "value": [0.4, 0.6],
        "leaf": 2,
        "path": [step],
    }
    display = ExplanationDisplay(explanation, classes=[0, 1])
    root = parse_svg(display)
    assert not [e for e in root.iter() if {"axis", "cut", "diamond"} & classes(e)]
    text = display.to_text()
    assert f"max(orders.amount) = {value} {step['operator']} 2.5" in text
    assert display.to_html()


def test_regression_values_near_zero_read_zero(models):
    """Rounding residue of a mean, such as -8.88e-16, reads ``0``."""
    data = export_dict(models["regressor"])
    leaf = next(n for n in data["nodes"] if n["leaf"])
    leaf["value"] = [-8.881784197001252e-16]
    display = TreeDisplay(data, max_depth=None)
    assert "|--- value: 0\n" in display.to_text() + "\n"
    texts = ["".join(t.itertext()) for t in node_groups(parse_svg(display))[leaf["id"]]]
    assert "value 0" in texts
    for output in (display.to_text(), display.to_html()):
        assert "e-16" not in output
    explanation = {
        "sample": 0,
        "prediction": -8.881784197001252e-16,
        "value": [-8.881784197001252e-16],
        "leaf": 1,
        "path": [],
    }
    assert ExplanationDisplay(explanation).to_text() == "sample 0: 0"


def test_leaf_cards_cut_long_class_labels_and_keep_them_in_the_detail(models):
    """A leaf card shows at most 30 characters of its class; its tooltip and
    its panel give the whole label."""
    tree = models["multiclass"]
    display = TreeDisplay.from_estimator(tree)
    html = display.to_html()
    groups = node_groups(parse_svg(display))
    data = export_dict(tree)
    labels = data["classes"]
    assert sorted(labels) == sorted(LONG_LABELS)
    leaves = [n for n in data["nodes"] if n["leaf"]]
    shown = set()
    for leaf in leaves:
        full = labels[int(np.argmax(leaf["value"]))]
        shown.add(full)
        group = groups[leaf["id"]]
        line = group.find(f"{SVG}text").text
        assert len(line) <= 30
        assert full.startswith(line.removeprefix("class ").rstrip("…"))
        assert line.endswith("…") == (len(f"class {full}") > 30)
        assert f"predicts class {full};" in group.find(f"{SVG}title").text
        assert f"class {full}" in panel(html, leaf["id"])
    assert len(shown) == 3


def test_interactive_figures_are_groups_of_named_buttons(figures):
    """Trees and importance flows are groups of focusable buttons with a
    name; the other figures are images."""
    for name in ("importance", "importance-forest"):
        root = parse_svg(figures[name])
        assert root.get("role") == "group"
        nodes = [g for g in root.iter(f"{SVG}g") if g.get("data-key")]
        assert len(nodes) > 3
        for g in nodes:
            assert g.get("role") == "button"
            assert g.get("tabindex") == "0"
            assert re.fullmatch(
                r"(table|column|primitive) .+: \d+\.\d%", g.get("aria-label")
            )
    root = parse_svg(figures["tree"])
    assert root.get("role") == "group"
    for g in node_groups(root).values():
        assert g.get("role") == "button"
        assert g.get("tabindex") == "0"
        assert g.get("aria-label").startswith(f"Node {g.get('data-node')}: ")
    for name in ("schema-tree", "explanation", "explanation-forest"):
        root = parse_svg(figures[name])
        assert root.get("role") == "img"
        assert root.get("aria-label") == root.find(f"{SVG}title").text


def test_importance_stages_match_aggregate_importances(models):
    """The three stages split the same total as aggregate_importances by table,
    column and primitive, so the figure and the function agree."""
    for model in (models["tree"], models["forest"]):
        text = ImportanceDisplay.from_estimator(model, top=100).to_text()
        expected = aggregate_importances(model, by="table")
        for table, value in expected.items():
            if value > 0:
                assert f"\n{table} {value * 100:.1f}%" in "\n" + text
        columns = aggregate_importances(model, by="column")
        for column, value in columns.items():
            if value > 0:
                assert f"    {column} {value * 100:.1f}%" in text
        primitives = aggregate_importances(model, by="primitive")
        line = text.splitlines()[-1]
        for primitive, value in primitives.items():
            if value > 0:
                assert f"{primitive} {value * 100:.1f}%" in line


def test_importance_folds_small_columns_into_other(models):
    """Only the ``top`` largest columns keep their name; the others of each
    table are drawn together, and every table keeps its total."""
    forest = models["forest"]
    text = ImportanceDisplay.from_estimator(forest, top=2).to_text()
    shares = {}
    table = None
    for line in text.splitlines()[:-1]:
        name, share = line.strip().rsplit(" ", 1)
        if line.startswith(" "):
            shares[table][1].append((name, float(share.rstrip("%"))))
        else:
            table = name
            shares[table] = (float(share.rstrip("%")), [])
    for total, columns in shares.values():
        assert sum(s for _, s in columns) == pytest.approx(total, abs=0.15)
    named = {c for _, columns in shares.values() for c, _ in columns}
    named.discard("other columns")
    by_column = aggregate_importances(forest, by="column")
    assert named == set(sorted(by_column, key=by_column.get, reverse=True)[:2])
    assert "other columns" in text


def test_schema_marks_the_columns_and_relationships_the_model_reads(models):
    """For a fitted model, the read columns are exactly those of
    describe_expressions, and the entity carries the target."""
    tree = models["tree"]
    display = SchemaDisplay.from_estimator(tree)
    read = {
        f"{table}.{line.split()[0]}"
        for table, line in _schema_lines(display.to_text())
        if "read by the model" in line
    }
    expected = set()
    for entry in describe_expressions(tree):
        if entry["kind"] == "sample_feature":
            continue
        columns = [entry["column"]] if entry["column"] else []
        columns += [c["column"] for c in entry["conditions"]]
        expected |= {f"{entry['table']}.{c}" for c in columns}
    assert read == expected
    assert display.target["task"] == "classification"
    assert sum(display.target["counts"]) == pytest.approx(160)
    root = parse_svg(display)
    used = [p for p in root.iter(f"{SVG}path") if {"link", "used"} <= classes(p)]
    assert used
    cards = boxes(root, "tbl")
    for a, b in itertools.combinations(cards, 2):
        assert not overlap(a, b)


def _schema_lines(text):
    table = None
    for line in text.splitlines():
        if not line.startswith(" "):
            table = line.split()[0]
        else:
            yield table, line.strip()


@pytest.fixture(scope="module")
def scattered():
    """Tables in three groups that no relationship joins: a table that
    references itself, a parent with its child, and a table on its own."""
    ids = np.arange(1, 5)
    tables = {
        "employees": {
            "employee_id": ids,
            "manager_id": np.array([1, 1, 2, 2]),
            "salary": np.array([1.0, 2.0, 3.0, 4.0]),
        },
        "offices": {
            "office_id": ids,
            "city": np.array(["a", "b", "c", "d"], dtype=object),
        },
        "desks": {"desk_id": ids, "office_id": np.array([1, 1, 2, 3])},
        "parts": {"part_id": ids, "weight": np.array([1.0, 2.0, 3.0, 4.0])},
    }
    return Database(
        tables,
        primary_keys={name: next(iter(columns)) for name, columns in tables.items()},
        relationships=[
            ("employees.manager_id", "employees.employee_id"),
            ("desks.office_id", "offices.office_id"),
        ],
    )


@pytest.mark.parametrize("entity", [None, "employees", "desks"])
def test_schema_lays_out_disconnected_and_self_referencing_tables(scattered, entity):
    """Without an entity, or with one in any group, every table is drawn once
    inside the figure, no two cards overlap, and every relationship, the one of
    a table to itself included, is drawn."""
    display = SchemaDisplay.from_database(scattered, entity=entity)
    root = parse_svg(display)
    cards = boxes(root, "tbl")
    assert len(cards) == 4
    for a, b in itertools.combinations(cards, 2):
        assert not overlap(a, b)
    width, height = float(root.get("width")), float(root.get("height"))
    for x, y, w, h in cards:
        assert x >= 0
        assert x + w <= width
        assert y >= 0
        assert y + h <= height
    names = {t.text for t in root.iter(f"{SVG}text") if "name" in classes(t)}
    assert names == {"employees", "offices", "desks", "parts"}
    links = [p for p in root.iter(f"{SVG}path") if "link" in classes(p)]
    assert len(links) == 2
    text = display.to_text()
    assert "employees.manager_id -> employees.employee_id (n to 1)" in text
    assert ("employees", "manager_id  FK") in set(_schema_lines(text))
    entities = boxes(root, "entity")
    assert len(entities) == (0 if entity is None else 1)


def test_schema_tags_datetime_columns_and_the_time_column():
    """A date column reads ``datetime``; the declared time column ``time``."""
    database = Database(
        _testing.make_shop_tables(with_time=True),
        **_testing.SHOP_OPTIONS,
        time_columns={"orders": "ordered_at"},
    )
    display = SchemaDisplay.from_database(database, entity="customers")
    lines = set(_schema_lines(display.to_text()))
    assert ("customers", "signup_at  datetime") in lines
    assert ("order_items", "added_at  datetime") in lines
    assert ("orders", "ordered_at  time") in lines
    tags = [
        t.text for t in parse_svg(display).iter(f"{SVG}text") if "tag" in classes(t)
    ]
    assert tags.count("datetime") == 2
    assert tags.count("time") == 1


def test_database_shows_its_schema_in_notebooks_without_importing_plotting(mixed):
    """``Database._repr_html_`` draws the schema; importing sklink does not
    import sklink.plotting."""
    db, _, _ = mixed
    html = db._repr_html_()
    assert 'data-kind="schema"' in html
    assert "customers" in html
    code = "import sys, sklink; print('sklink.plotting' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_figures_of_detached_models_and_pipelines(models, mixed):
    """A detached model draws its tree, importances and schema (without row
    counts), and a pipeline is unwrapped as by sklink.inspection."""
    _db, X, _ = mixed
    detached = detach(models["tree"])
    assert TreeDisplay.from_estimator(detached).to_text()
    assert ImportanceDisplay.from_estimator(detached).to_text()
    schema = SchemaDisplay.from_estimator(detached)
    assert schema.n_rows is None
    pipeline = Pipeline([("tree", models["tree"])])
    assert (
        TreeDisplay.from_estimator(pipeline, X).to_text()
        == TreeDisplay.from_estimator(models["tree"], X).to_text()
    )


def test_text_from_the_data_is_escaped():
    """Expression names and category labels come from the data and never
    become markup."""
    evil = "</text><script>alert(1)</script>"
    explanation = {
        "sample": 0,
        "prediction": evil,
        "value": [0.25, 0.75],
        "leaf": 2,
        "path": [
            {
                "node": 0,
                "expression": f"mode(orders.{evil})",
                "value": evil,
                "missing": False,
                "threshold": None,
                "categories": [evil, "b"],
                "operator": "in",
                "branch": "left",
            }
        ],
    }
    display = ExplanationDisplay(explanation, classes=["a", evil])
    ET.fromstring(display.to_svg())
    html = display.to_html()
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_save_writes_html_svg_and_json(figures, tmp_path):
    display = figures["tree"]
    display.save(tmp_path / "tree.html", theme="dark")
    page = (tmp_path / "tree.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert 'data-theme="dark"' in page
    display.save(tmp_path / "tree.svg")
    ET.parse(tmp_path / "tree.svg")
    display.save(tmp_path / "tree.json")
    data = json.loads((tmp_path / "tree.json").read_text(encoding="utf-8"))
    assert data["kind"] == "tree"
    with pytest.raises(ValueError, match=r"save writes \.html, \.htm, \.svg or \.json"):
        display.save(tmp_path / "tree.png")
    with pytest.raises(ValueError, match="theme must be one of"):
        display.to_html(theme="sepia")


def test_show_opens_a_browser_outside_notebooks(figures, monkeypatch, capsys, tmp_path):
    """Outside a notebook ``show`` writes a page and opens it; when no browser
    opens, it prints the text summary instead."""
    opened = []
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    display = figures["importance"]
    display.show()
    [url] = opened
    [page] = tmp_path.glob("sklink-*.html")
    assert url == page.as_uri()
    html = page.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert 'data-kind="importance"' in html
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    display.show()
    assert display.to_text() in capsys.readouterr().out


def test_show_displays_html_in_a_jupyter_kernel(figures, monkeypatch):
    """In an IPython kernel, ``show`` hands the HTML to IPython's display."""

    class ZMQInteractiveShell:
        pass

    shown = []
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = ZMQInteractiveShell
    display_module = types.ModuleType("IPython.display")
    display_module.HTML = lambda html: ("html", html)
    display_module.display = shown.append
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    monkeypatch.setattr("webbrowser.open", lambda url: pytest.fail("opened a browser"))
    figures["schema-tree"].show(theme="light")
    [(kind, html)] = shown
    assert kind == "html"
    assert 'data-theme="light"' in html


def test_invalid_inputs_raise_clear_errors(models, mixed):
    _, X, _ = mixed
    forest = models["forest"]
    with pytest.raises(TypeError, match=r"forest.estimators_\[0\]"):
        TreeDisplay.from_estimator(forest)
    with pytest.raises(ValueError, match="export of a forest"):
        TreeDisplay(export_dict(forest))
    with pytest.raises(ValueError, match="max_depth must be None or an int"):
        TreeDisplay(export_dict(models["tree"]), max_depth=-1)
    with pytest.raises(ValueError, match="sample must be an int"):
        ExplanationDisplay.from_estimator(models["tree"], X, sample=len(X))
    with pytest.raises(ValueError, match="describe_expressions of the same model"):
        ImportanceDisplay({"count(nothing)": 1.0}, [])
    with pytest.raises(ValueError, match="entity 'nope' is not a table"):
        SchemaDisplay.from_database(mixed[0], entity="nope")
    for sample in (True, 1.0, -1):
        with pytest.raises(ValueError, match="sample must be an int"):
            ExplanationDisplay.from_estimator(models["tree"], X, sample=sample)
    for top in (0, True, 2.0):
        with pytest.raises(ValueError, match="top must be an int >= 1"):
            ImportanceDisplay.from_estimator(forest, top=top)
    for database in (mixed[0].schema, "customers"):
        with pytest.raises(TypeError, match=r"expects a sklink\.Database"):
            SchemaDisplay.from_database(database)
    schema = mixed[0].schema.to_dict()
    with pytest.raises(ValueError, match="give one count per class"):
        SchemaDisplay(
            schema, target={"task": "classification", "classes": [0, 1], "counts": [3]}
        )
    with pytest.raises(ValueError, match=r"target\['task'\] must be"):
        SchemaDisplay(schema, target={"task": "ranking"})
    with pytest.raises(ValueError, match="2 labels and the explanation has 3"):
        ExplanationDisplay(
            {"prediction": 0, "value": [0.2, 0.3, 0.5], "leaf": 1, "path": []},
            classes=[0, 1],
        )
    assert TreeDisplay.from_estimator(forest.estimators_[0]).to_text()


def test_sample_and_top_accept_numpy_integers(models, mixed, figures):
    """``sample`` and ``top`` take NumPy integers, as positions computed with
    NumPy are, and the figures stay JSON."""
    _, X, _ = mixed
    explanation = ExplanationDisplay.from_estimator(
        models["tree"], X, sample=np.int64(3)
    )
    assert explanation.to_text() == figures["explanation"].to_text()
    importance = ImportanceDisplay.from_estimator(models["forest"], top=np.int32(3))
    assert importance.to_text() == figures["importance-forest"].to_text()
    for display in (explanation, importance):
        assert json.loads(json.dumps(display.to_dict())) == display.to_dict()


def test_schema_draws_the_fan_out_of_each_relationship(mixed):
    """From a database, each relationship gets a histogram of child rows per
    parent row built from Database.describe(statistics=True), whose bars add
    up to the number of parent rows."""
    db, _, _ = mixed
    display = SchemaDisplay.from_database(db, entity="customers")
    described = db.describe(statistics=True)["relationships"]
    assert set(display.statistics) == {r["name"] for r in described}
    root = parse_svg(display)
    bars = [r for r in root.iter(f"{SVG}rect") if "fan" in classes(r)]
    assert bars
    titles = [r.find(f"{SVG}title").text for r in bars]
    for r in described:
        parents = sum(n for _, n in r["statistics"]["children_per_parent"])
        drawn = sum(
            int(t.split(": ")[1].split()[0].replace(",", ""))
            for t in titles
            if t.endswith(f"{r['parent_table']} rows")
            and f" {r['child_table']} rows:" in t
        )
        assert drawn == parents
    assert "children per parent on average" in display.to_text()
    plain = SchemaDisplay(db.schema.to_dict())
    assert not [r for r in parse_svg(plain).iter(f"{SVG}rect") if "fan" in classes(r)]
    with pytest.raises(ValueError, match="not a relationship of the schema"):
        SchemaDisplay(db.schema.to_dict(), statistics={"nope": {}})
