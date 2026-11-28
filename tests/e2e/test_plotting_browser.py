"""sklink.plotting figures in a real browser: script errors, themes, text fit
and interaction.

Layout is computed in Python with an estimated width for monospace text; only a
browser, with real fonts, can check that every label fits in its card. The tests
need Playwright and a Chromium build (``uv run nox -s tests_browser`` installs
both) and are skipped without them, except in that session. Set
``SKLINK_CHROMIUM`` to the path of a Chromium executable to use one that
Playwright did not install.
"""

import os

import numpy as np
import pytest

from sklink import Database
from sklink.datasets import make_relational_classification
from sklink.ensemble import RelationalRandomForestClassifier
from sklink.plotting import (
    ExplanationDisplay,
    ImportanceDisplay,
    SchemaDisplay,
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


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """One standalone HTML page per figure."""
    db, X, y = make_relational_classification(
        300, signal="mixed", missing_rate=0.05, random_state=0
    )
    tree = RelationalDecisionTreeClassifier(
        db, **RELATIONAL, max_depth=5, random_state=0
    ).fit(X, y)
    regressor = RelationalDecisionTreeRegressor(
        db, **RELATIONAL, max_depth=3, random_state=0
    ).fit(X, y + np.linspace(0, 1, len(y)))
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=8, max_depth=4, random_state=0
    ).fit(X, y)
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
    }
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
        "schema-wide",
        "tree",
        "tree-multiclass",
        "regressor",
        "explanation",
        "explanation-forest",
        "importance",
    ],
)
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_figures_load_without_errors_in_both_color_schemes(
    browser, pages, name, scheme
):
    """Every figure runs its script without errors and follows the system color
    scheme."""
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


def test_host_and_explicit_themes_take_precedence(browser, pages, tmp_path):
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
