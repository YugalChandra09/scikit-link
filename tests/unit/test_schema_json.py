"""Schema JSON: lossless round trip over arbitrary schemas."""

import json
from typing import get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sklink.database import (
    ColumnSchema,
    Relationship,
    Schema,
    SemanticType,
    TableSchema,
)

SEMANTIC_TYPES = get_args(SemanticType)

names = st.text(min_size=1, max_size=8)
# A relationship side is written "table.column" and split at the last dot, so
# relationship columns cannot contain dots (table names can).
key_names = names.filter(lambda n: "." not in n)


@st.composite
def tables(draw, name):
    column_names = draw(st.lists(key_names, min_size=1, max_size=5, unique=True))
    columns = tuple(
        ColumnSchema(
            c,
            draw(st.sampled_from(SEMANTIC_TYPES)),
            draw(
                st.sampled_from(
                    ["int64", "float64", "string", "bool", "datetime64[ns]"]
                )
            ),
            draw(st.none() | st.sampled_from(["UTC", "Europe/Paris"])),
        )
        for c in column_names
    )
    primary_key = draw(
        st.none()
        | st.lists(st.sampled_from(column_names), min_size=1, unique=True).map(tuple)
    )
    times = [c.name for c in columns if c.semantic_type == "datetime"]
    time_column = draw(st.none() | st.sampled_from(times)) if times else None
    excluded = draw(st.frozensets(st.sampled_from(column_names)))
    return TableSchema(name, columns, primary_key, time_column, excluded)


@st.composite
def schemas(draw):
    table_names = draw(st.lists(names, min_size=1, max_size=4, unique=True))
    items = [draw(tables(n)) for n in table_names]
    parents = [t for t in items if t.primary_key is not None]
    relationships: dict[str, Relationship] = {}
    for _ in range(draw(st.integers(0, 4)) if parents else 0):
        parent = draw(st.sampled_from(parents))
        assert parent.primary_key is not None
        child = draw(st.sampled_from(items))
        width = len(parent.primary_key)
        if len(child.columns) < width:
            continue
        columns = draw(
            st.lists(
                st.sampled_from(child.column_names),
                min_size=width,
                max_size=width,
                unique=True,
            )
        )
        child_side = [f"{child.name}.{c}" for c in columns]
        parent_side = [f"{parent.name}.{c}" for c in parent.primary_key]
        rel = Relationship(
            child_side[0] if width == 1 else child_side,
            parent_side[0] if width == 1 else parent_side,
            name=draw(st.none() | names),
        )
        relationships.setdefault(rel.key, rel)
    return Schema(items, relationships.values())


@given(schemas())
def test_schema_json_round_trip(schema):
    """Justification (persistent-format): ``Schema.to_json`` is stored with
    fitted models and checked again on rebind; ``None`` primary keys, composite
    and named relationships, excluded columns and unusual names never appear
    together in the example databases. Covers U-DB-1 and DB-08 (arbitrary
    table and column names)."""
    text = schema.to_json()
    restored = Schema.from_json(text)
    assert restored == schema
    assert restored.to_json() == text
    assert restored.table_names == schema.table_names
    for name in schema.table_names:
        assert restored.table(name) == schema.table(name)
    assert [r.to_dict() for r in restored.relationships] == [
        r.to_dict() for r in schema.relationships
    ]
    assert not schema.missing_from(restored)
    assert not restored.missing_from(schema)


def test_newer_format_versions_are_refused():
    """Justification (persistent-format): a schema written by a newer release
    must fail with an upgrade message, not be read wrongly. Covers U-DB-1."""
    data = json.loads(Schema([]).to_json())
    data["format_version"] += 1
    with pytest.raises(ValueError, match="upgrade scikit-link"):
        Schema.from_json(json.dumps(data))
