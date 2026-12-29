import pytest

from app.db.setup import SCHEMA_PATH, render_schema


def test_sets_the_embedding_dimension():
    rendered = render_schema(SCHEMA_PATH.read_text(), 768)
    assert "VECTOR(768)" in rendered and "VECTOR(384)" not in rendered


def test_every_create_statement_is_idempotent():
    for line in SCHEMA_PATH.read_text().splitlines():
        if line.startswith("CREATE "):
            assert "IF NOT EXISTS" in line, line


@pytest.mark.parametrize("sql", ["CREATE TABLE t (x INT);", "a VECTOR(3); b VECTOR(3);"])
def test_needs_exactly_one_vector_column(sql):
    with pytest.raises(ValueError):
        render_schema(sql, 384)


def test_rejects_non_positive_dimension():
    with pytest.raises(ValueError):
        render_schema("e VECTOR(384)", 0)
