"""A-ENG-9: hostile table, column and category names are evaluated correctly.

Spaces, quotes, backticks, backslashes, brackets, operators, reserved words of
the name grammar and of SQL, dots in a table name and non-ASCII text. Values
match the oracle and every canonical name parses back to its expression.
"""

import json

import numpy as np

from sklink import Database, Schema
from sklink.expressions import expression_from_dict, parse
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import export_tables  # noqa: PLC2701

ENTITY = "select"
CATEGORIES = [
    "it's",
    "a\\b",
    "ünïcödé ✓",
    "x]y",
    "q & r",
    "' OR 1=1 --",
    "`tick`",
    "in",
    "null",
    "a == b",
    "(paren)",
    "x|30d",
    "日本",
]


def hostile_tables():
    rng = np.random.default_rng(0)
    n_children = 40
    return {
        ENTITY: {
            "id": np.arange(1, 7),
            "in": np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]),
            "nombre del cliente": np.array(
                ["ana", "luis", "it's", None, "ana", "ünï"], dtype=object
            ),
            "naïve`col": np.array([True, False, True, True, False, False]),
        },
        "order items": {
            "line no": np.arange(n_children),
            "select id": rng.integers(1, 6, size=n_children),
            "amount; DROP TABLE": rng.normal(size=n_children).round(3),
            "kind's": np.array(
                [CATEGORIES[i % len(CATEGORIES)] for i in range(n_children)],
                dtype=object,
            ),
            "true": rng.integers(0, 2, size=n_children).astype(bool),
            "コード": rng.integers(1, 4, size=n_children),
        },
        "日本語": {
            "コード": np.array([1, 2, 3]),
            "名前": np.array(["a'b", "c\\d", "e]f"], dtype=object),
        },
        "v2.archive": {
            "pk": np.arange(5),
            "sel": np.array([1, 1, 2, 3, 3]),
            "is": np.array(["yes", "no", "yes", "no", "yes"], dtype=object),
        },
    }


def hostile_db():
    return Database(
        hostile_tables(),
        primary_keys={
            ENTITY: "id",
            "order items": "line no",
            "日本語": "コード",
            "v2.archive": "pk",
        },
        relationships=[
            ("order items.select id", f"{ENTITY}.id"),
            ("order items.コード", "日本語.コード"),
            ("v2.archive.sel", f"{ENTITY}.id"),
        ],
    )


def test_hostile_names_match_the_oracle_and_round_trip(oracle, expected):
    """A-ENG-9: values, canonical names, ``parse`` and ``to_dict`` round trips."""
    db = hostile_db()
    X = np.array([1, 2, 3, 4, 5, 6, 3, 99]).reshape(-1, 1)
    featurizer = RelationalFeaturizer(
        db,
        entity=ENTITY,
        key=0,
        max_categories=len(CATEGORIES),
        conditional=True,
        handle_unknown_entity="empty",
    ).fit(X)
    names = featurizer.get_feature_names_out().tolist()
    assert len(set(names)) == len(names)
    assert "`in`" in names
    assert "mean(`order items`.`amount; DROP TABLE`)" in names
    assert "count(`v2.archive`)" in names
    assert "mode(`order items`.`日本語`.`名前`)" in names

    for expression, name in zip(featurizer.expressions_, names, strict=True):
        assert parse(name, db.schema, entity=ENTITY) == expression, name
        data = json.loads(json.dumps(expression.to_dict()))
        assert expression_from_dict(data) == expression, name

    out = featurizer.transform(X)
    naive = oracle(export_tables(db), db.schema)
    keys = [(k,) for k in X[:, 0].tolist()]
    for j, expression in enumerate(featurizer.expressions_):
        categories = (
            featurizer.categories_[expression.name]
            if featurizer.categorical_features_[j]
            else None
        )
        np.testing.assert_allclose(
            out[:, j],
            expected(naive.evaluate(expression, ENTITY, keys), categories),
            rtol=1e-9,
            equal_nan=True,
            err_msg=expression.name,
        )
    counts = {
        label: f"count(`order items`[`kind's` == {_quote(label)}])"
        for label in CATEGORIES
    }
    for label, name in counts.items():
        assert name in names, label


def _quote(label):
    return "'" + label.replace("\\", "\\\\").replace("'", "\\'") + "'"


def test_hostile_schema_round_trips_through_json():
    """A-ENG-9, DB-08: the schema of hostile names survives JSON unchanged."""
    db = hostile_db()
    assert Schema.from_json(db.schema.to_json()) == db.schema
