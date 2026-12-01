"""sklink.plotting figures in a real browser: script errors, themes, text fit
and interaction.

Layout is computed in Python with an estimated width for monospace text; only a
browser, with real fonts, can check that every label fits in its card. The tests
need Playwright and a Chromium build (``uv run nox -s tests_browser`` installs
both) and are skipped without them, except in that session. Set
``SKLINK_CHROMIUM`` to the path of a Chromium executable to use one that
Playwright did not install.
"""

import importlib.util
import os

import numpy as np
import pytest
from sklearn.model_selection import KFold

from sklink import Database
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.feature_extraction import RelationalFeaturizer
from sklink.model_selection import TemporalCutoffSplit
from sklink.plotting import (
    CutoffSplitDisplay,
    ExplanationDisplay,
    FeatureCoverageDisplay,
    ForestDisplay,
    ImportanceDisplay,
    LeafSupportDisplay,
    LiveFit,
    SchemaDisplay,
    SearchDisplay,
    TreeDisplay,
)
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

#: Set by ``nox -s tests_browser`` so that a missing browser fails instead of skipping.
REQUIRED = bool(os.environ.get("SKLINK_REQUIRE_BROWSER"))
if REQUIRED:
    import playwright.sync_api as sync_api
else:
    sync_api = pytest.importorskip("playwright.sync_api")

RELATIONAL = {"entity": "customers", "key": 0}
#: Class labels longer than a leaf card shows, one of them in wide characters.
LONG_LABELS = [
    "a customer who orders every single week of the year",
    "顧客は毎月一回だけ注文して残りの期間は何も買わない人たち",
    "occasional",
]
HAS_CALLBACKS = importlib.util.find_spec("sklearn.callback") is not None
#: Figures without cards, whose texts must not run into each other.
FLAT = [
    "feature-coverage",
    "leaf-support",
    "explanation-forest",
    "forest",
    "forest-bare",
    "forest-many",
    "forest-median-last",
    "search",
    "cutoff",
    "cutoff-kfold",
    "cutoff-days",
    "cutoff-hours",
    "cutoff-legend",
    "cutoff-subsecond",
    "forest-notes",
    "search-round",
]
if HAS_CALLBACKS:
    FLAT.append("live")
LIGHT_PAPER = "rgb(255, 255, 255)"
DARK_PAPER = "rgb(33, 33, 39)"


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                executable_path=os.environ.get("SKLINK_CHROMIUM") or None
            )
        except Exception as error:
            if REQUIRED:
                raise
            pytest.skip(f"Chromium is not available: {error}")
        yield browser
        browser.close()


def wide_database():
    """Tables and columns named in wide (CJK) characters, which take two
    columns of monospace text each; one table name is as long as a card."""
    ids = np.arange(1, 4)
    customers = "顧客マスターテーブル東京本社営業部第一課販売促進担当者一覧"
    return Database(
        {
            customers: {
                "顧客番号": ids,
                "顧客の住んでいる地域の名前と区分と郵便番号の上三桁": np.array(
                    ["東京", "大阪", "京都"], dtype=object
                ),
            },
            "注文": {"注文番号": ids, "顧客番号": ids, "金額": np.array([1.0, 2, 3])},
        },
        primary_keys={customers: "顧客番号", "注文": "注文番号"},
        relationships=[("注文.顧客番号", f"{customers}.顧客番号")],
    )


def cutoffs(n, unit):
    """A population with ``n`` cutoffs a month, a day or an hour apart."""
    if unit == "M":
        values = (np.datetime64("2024-01", "M") + np.arange(n)).astype("datetime64[D]")
    elif unit == "D":
        values = np.datetime64("2024-01-01") + np.arange(n)
    else:
        values = np.datetime64("2024-01-01T00", "h") + np.arange(n)
        values = values.astype("datetime64[s]")
    X = np.empty((3 * n, 1), dtype=object)
    X[:, 0] = np.repeat(values, 3)
    return X


def synthetic_forest(leaves, scored, coverage=None):
    """A forest drawn from its export, with trees of the given leaf counts."""

    def chain(n):
        # Split 2k sends its left rows to leaf 2k + 1 and its right rows on.
        nodes = []
        for k in range(n - 1):
            nodes.append(
                {
                    "id": 2 * k,
                    "leaf": False,
                    "left": 2 * k + 1,
                    "right": 2 * k + 2,
                    "expression_name": f"x_{k % 3}",
                }
            )
            nodes.append({"id": 2 * k + 1, "leaf": True})
        nodes.append({"id": 2 * (n - 1), "leaf": True})
        return {"nodes": nodes}

    curve = np.linspace(0.7, 0.9, len(leaves)).tolist()
    if coverage is not None:
        curve = [0.8] * len(leaves)
    scores = {"metric": "accuracy", "oob": curve, "test": curve, "coverage": coverage}
    return ForestDisplay(
        {"estimators": [chain(n) for n in leaves], "params": {"max_depth": 9}},
        scores=scores if scored else None,
    )


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """One standalone HTML page per figure."""
    db, X, y = make_relational_classification(
        300, signal="mixed", missing_rate=0.05, random_state=0
    )
    tree = RelationalDecisionTreeClassifier(
        db, **RELATIONAL, max_depth=5, record_candidates=10, random_state=0
    ).fit(X, y)
    regressor = RelationalDecisionTreeRegressor(
        db, **RELATIONAL, max_depth=3, random_state=0
    ).fit(X, y + np.linspace(0, 1, len(y)))
    live = LiveFit(output="none")
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=8, max_depth=4, random_state=0
    )
    if HAS_CALLBACKS:
        forest.set_callbacks(live)
    forest.fit(X, y)
    db3, X3, y3 = make_relational_classification(120, n_classes=3, random_state=0)
    multiclass = RelationalDecisionTreeClassifier(
        db3, **RELATIONAL, max_depth=3, random_state=0
    ).fit(X3, np.array(LONG_LABELS, dtype=object)[y3])
    figures = {
        "schema": SchemaDisplay.from_estimator(tree),
        "schema-wide": SchemaDisplay.from_database(wide_database()),
        "tree": TreeDisplay.from_estimator(tree, X),
        "tree-multiclass": TreeDisplay.from_estimator(multiclass, X3),
        "regressor": TreeDisplay.from_estimator(regressor, X, max_depth=None),
        "explanation": ExplanationDisplay.from_estimator(tree, X, sample=1),
        "explanation-forest": ExplanationDisplay.from_estimator(forest, X),
        "importance": ImportanceDisplay.from_estimator(forest),
        "forest": ForestDisplay.from_estimator(forest, X, y, X_test=X, y_test=y),
        "forest-bare": ForestDisplay.from_estimator(forest),
        "search": SearchDisplay.from_estimator(tree),
        "feature-coverage": FeatureCoverageDisplay.from_estimator(
            RelationalFeaturizer(db, **RELATIONAL).fit(X), X
        ),
        "leaf-support": LeafSupportDisplay.from_estimator(tree, X[:30]),
        "cutoff": CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time=0, n_splits=4, label_horizon="45D", gap="10D"),
            cutoffs(24, "M"),
        ),
        "cutoff-kfold": CutoffSplitDisplay.from_splitter(
            KFold(4), cutoffs(24, "M"), time=0, label_horizon="30D"
        ),
        "cutoff-days": CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time=0, n_splits=5, gap="7D"), cutoffs(400, "D")
        ),
        "cutoff-hours": CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time=0, n_splits=3, label_horizon="2h"),
            cutoffs(48, "h"),
        ),
        "forest-many": synthetic_forest([2] * 103, scored=True),
        # The longest notes of the score panel: a flat curve, and every
        # sample scored only after a few trees.
        "forest-notes": synthetic_forest(
            [2] * 40, scored=True, coverage=[0.5] * 13 + [1.0] * 27
        ),
        # The best decrease is a round tick, at the end of the axis.
        "search-round": SearchDisplay(
            {
                "nodes": [
                    {
                        "id": 0,
                        "leaf": False,
                        "left": 1,
                        "right": 2,
                        "n_samples": 10,
                        "candidates": [
                            {
                                "expression": n,
                                "kind": "numeric",
                                "threshold": 1.0,
                                "improvement": g,
                            }
                            for n, g in (("x", 150.0), ("y", 75.0))
                        ],
                    },
                    {"id": 1, "leaf": True},
                    {"id": 2, "leaf": True},
                ]
            }
        ),
        "cutoff-legend": CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time=0, n_splits=3, gap="3D"),
            cutoffs(50, "D"),
            label_horizon="40D",
        ),
        "cutoff-subsecond": CutoffSplitDisplay(
            [f"2024-03-10T13:17:23.{k}23456789" for k in range(1, 7)],
            [1] * 6,
            [{"train": [[0, 1], [1, 1]], "test": [[2, 1]]}],
        ),
        "forest-median-last": synthetic_forest([2, 9, 9, 9], scored=True),
    }
    if HAS_CALLBACKS:
        figures["live"] = live
    folder = tmp_path_factory.mktemp("figures")
    out = {}
    for name, display in figures.items():
        path = folder / f"{name}.html"
        display.save(path)
        out[name] = path.as_uri()
    return out


def open_page(browser, url, scheme="light"):
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, color_scheme=scheme
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    return page, errors


def fill(page, selector):
    return page.eval_on_selector(selector, "e => getComputedStyle(e).fill")


@pytest.mark.parametrize(
    "name",
    [
        "schema",
        "tree",
        "explanation",
        "importance",
        "forest",
        "search",
        "feature-coverage",
        "leaf-support",
        "cutoff",
        *(["live"] if HAS_CALLBACKS else []),
    ],
)
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_figures_load_without_errors_in_both_color_schemes(
    browser, pages, name, scheme
):
    """A figure of each kind runs its script without errors and follows the
    system color scheme. The script and the palette are shared by every
    figure and branch only on the kind; the other figures are checked for
    script errors by the layout tests below."""
    page, errors = open_page(browser, pages[name], scheme)
    assert errors == []
    assert page.locator(".skl.js").count() == 1
    background = page.eval_on_selector(
        ".skl", "e => getComputedStyle(e).backgroundColor"
    )
    assert background == (LIGHT_PAPER if scheme == "light" else DARK_PAPER)
    page.close()


@pytest.mark.parametrize(
    "name", ["tree", "tree-multiclass", "regressor", "schema", "schema-wide"]
)
def test_text_stays_inside_its_card(browser, pages, name):
    """With real fonts, every text of a tree node or a table card fits inside
    the card and clears the other texts of its line: the monospace width that
    the layout assumes holds, also for long class labels and for wide
    characters, which take two columns."""
    page, errors = open_page(browser, pages[name])
    checked, overflow, clashes = page.evaluate(
        """() => {
          const overflow = [], clashes = [];
          let checked = 0;
          for (const g of document.querySelectorAll("svg g")) {
            const card = g.querySelector(":scope > rect.card, :scope > rect.tbl");
            if (!card) continue;
            const c = card.getBBox();
            const texts = [...g.querySelectorAll(":scope > text")];
            for (const t of texts) {
              checked += 1;
              const b = t.getBBox();
              // The ENTITY kicker sits above its card on purpose.
              const above = t.classList.contains("kick");
              if (b.x < c.x - 0.5 || b.x + b.width > c.x + c.width + 0.5
                  || (!above && b.y < c.y - 0.5)
                  || b.y + b.height > c.y + c.height + 0.5)
                overflow.push(t.textContent);
            }
            for (const [i, a] of texts.entries()) {
              for (const b of texts.slice(i + 1)) {
                if (a.getAttribute("y") !== b.getAttribute("y")) continue;
                const p = a.getBBox(), q = b.getBBox();
                if (p.x < q.x + q.width && q.x < p.x + p.width)
                  clashes.push([a.textContent, b.textContent]);
              }
            }
          }
          return [checked, overflow, clashes];
        }"""
    )
    assert checked > 5
    assert overflow == []
    assert clashes == []
    assert errors == []
    page.close()


@pytest.mark.parametrize("name", FLAT)
def test_texts_of_flat_figures_neither_clash_nor_overflow(browser, pages, name):
    """With real fonts, no two texts of a figure overlap and every text stays
    inside the figure: the measured layout of labels, axes, legends and row
    summaries holds."""
    page, errors = open_page(browser, pages[name])
    checked, outside, clashes = page.evaluate(
        """() => {
          const svg = document.querySelector("svg");
          const box = svg.viewBox.baseVal;
          const texts = [...svg.querySelectorAll("text")].filter(t => t.textContent);
          const boxes = texts.map(t => t.getBBox());
          const outside = [], clashes = [];
          texts.forEach((t, i) => {
            const b = boxes[i];
            if (b.x < -0.5 || b.x + b.width > box.width + 0.5
                || b.y < -0.5 || b.y + b.height > box.height + 0.5)
              outside.push(t.textContent);
            for (let j = i + 1; j < texts.length; j++) {
              const q = boxes[j];
              if (t.contains(texts[j]) || texts[j].contains(t)) continue;
              const dx = Math.min(b.x + b.width, q.x + q.width) - Math.max(b.x, q.x);
              const dy = Math.min(b.y + b.height, q.y + q.height) - Math.max(b.y, q.y);
              if (dx > 1 && dy > 2) clashes.push([t.textContent, texts[j].textContent]);
            }
          });
          return [texts.length, outside, clashes];
        }"""
    )
    assert checked > 5
    assert outside == []
    assert clashes == []
    assert errors == []
    page.close()


def test_clicking_a_node_shows_its_detail(browser, pages):
    """Clicking a node, pressing Enter on it or following a rule selects it and
    shows only its panel."""
    page, errors = open_page(browser, pages["tree"])
    visible = "[data-panel]:not([hidden])"
    page.click('[data-node="0"]')
    assert page.locator(visible).get_attribute("data-panel") == "0"
    assert page.locator('[data-node="0"]').get_attribute("aria-pressed") == "true"
    child = page.locator('[data-node="0"]').evaluate(
        "() => document.querySelector('[data-panel=\"0\"] ~ [data-panel]')"
        ".getAttribute('data-panel')"
    )
    page.focus(f'[data-node="{child}"]')
    page.keyboard.press("Enter")
    assert page.locator(visible).get_attribute("data-panel") == child
    page.locator(f'[data-panel="{child}"] [data-go="0"]').click()
    assert page.locator(visible).count() == 1
    assert page.locator(visible).get_attribute("data-panel") == "0"
    page.uncheck(".skl-trace")
    assert "traced" not in (page.locator("svg").get_attribute("class") or "")
    assert errors == []
    page.close()


def test_hovering_a_sankey_node_highlights_its_flows(browser, pages):
    """Hovering a table, or focusing a column from the keyboard, highlights
    the flows into and out of it, and only those; leaving clears them."""
    page, errors = open_page(browser, pages["importance"])
    node = page.locator("[data-key^='t:']").first
    key = node.get_attribute("data-key")
    node.hover()
    assert "focus" in page.locator("svg").get_attribute("class")
    lit = page.locator(".flow.on")
    assert lit.count() > 0
    assert set(lit.evaluate_all("es => es.map(e => e.dataset.a)")) == {key}
    page.mouse.move(0, 0)
    assert page.locator(".flow.on").count() == 0
    column = page.locator("[data-key^='c:']").first
    key = column.get_attribute("data-key")
    column.focus()
    ends = lit.evaluate_all("es => es.map(e => [e.dataset.a, e.dataset.b])")
    assert {"in", "out"} == {"in" if b == key else "out" for a, b in ends}
    assert all(key in (a, b) for a, b in ends)
    column.blur()
    assert page.locator(".flow.on").count() == 0
    assert errors == []
    page.close()


def test_host_and_explicit_themes_take_precedence(browser, pages):
    """A JupyterLab dark theme wins over a light system scheme, and an explicit
    theme wins over both."""
    page, _ = open_page(browser, pages["tree"], "light")
    page.evaluate("document.body.setAttribute('data-jp-theme-light', 'false')")
    assert fill(page, ".card") == DARK_PAPER
    page.evaluate(
        "for (const e of document.querySelectorAll('.skl, .skl svg'))"
        " e.setAttribute('data-theme', 'light')"
    )
    assert fill(page, ".card") == LIGHT_PAPER
    page.close()
