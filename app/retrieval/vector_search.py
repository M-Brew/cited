import numpy as np
from psycopg.rows import dict_row

from app.retrieval.models import SearchResult


class VectorSearch:

    def __init__(self, connection):
        # Expects a connection from app.db.connection.get_connection (pgvector registered).
        self.connection = connection

    def search(
        self,
        query_vector,
        limit=20,
        document_version_ids=None,
    ) -> list[SearchResult]:
        """Return the closest chunks from READY versions, nearest first.

        document_version_ids=None searches every READY version; a list restricts
        the search to those versions (an empty list matches nothing).
        """
        sql = """
            SELECT c.id, c.document_version_id, d.source_name, c.content, c.metadata,
                   c.embedding <=> %(query)s AS distance
            FROM chunks c
            JOIN document_versions v ON v.id = c.document_version_id
            JOIN documents d ON d.id = v.document_id
            WHERE v.status = 'READY'
        """
        if document_version_ids is not None:
            sql += " AND c.document_version_id = ANY(%(version_ids)s::uuid[])"
        sql += " ORDER BY distance LIMIT %(limit)s"

        params = {
            "query": np.asarray(query_vector, dtype=np.float32),
            "version_ids": [str(v) for v in document_version_ids or []],
            "limit": limit,
        }

        with self.connection.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(sql, params).fetchall()

        return [
            SearchResult(
                chunk_id=str(row["id"]),
                document_version_id=str(row["document_version_id"]),
                content=row["content"],
                metadata=row["metadata"],
                source_name=row["source_name"],
                vector_distance=row["distance"],
            )
            for row in rows
        ]
