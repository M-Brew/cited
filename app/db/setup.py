import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

VECTOR_COLUMN = re.compile(r"VECTOR\(\d+\)")


def render_schema(sql: str, dimension: int) -> str:
    """Return the schema with its embedding column set to the given dimension."""
    if dimension <= 0:
        raise ValueError("Embedding dimension must be a positive integer")

    rendered, count = VECTOR_COLUMN.subn(f"VECTOR({dimension})", sql)
    if count != 1:
        raise ValueError(f"Expected exactly one VECTOR(n) column in the schema, found {count}")
    return rendered


def embedding_column_dimension(connection) -> int | None:
    """Return the dimension of chunks.embedding, or None if the table does not exist yet."""
    # pgvector stores a vector column's dimension as its type modifier.
    row = connection.execute(
        """
        SELECT atttypmod
        FROM pg_attribute
        WHERE attrelid = to_regclass('public.chunks')
          AND attname = 'embedding'
          AND NOT attisdropped
        """
    ).fetchone()
    return row[0] if row else None


def initialize_database(connection, dimension: int) -> None:
    """Create the extension, tables and indexes that are missing.

    Takes a plain psycopg connection: get_connection() needs the vector type,
    which this function is what creates. Refuses to run if chunks.embedding
    already exists with a different dimension, since existing embeddings
    would not fit the new one.
    """
    existing = embedding_column_dimension(connection)
    if existing is not None and existing != dimension:
        raise RuntimeError(
            f"chunks.embedding has {existing} dimensions but EMBEDDING_DIMENSION is {dimension}. "
            "Either set EMBEDDING_DIMENSION back, or reset the database "
            "(docker compose down -v) and ingest the documents again."
        )

    connection.execute(render_schema(SCHEMA_PATH.read_text(), dimension))
