from psycopg.rows import dict_row

from app.retrieval.models import SearchResult


class KeywordSearch:

    def __init__(self, connection):
        self.connection = connection

    def search(
        self,
        query,
        limit=20,
        document_version_ids=None,
    ) -> list[SearchResult]:
        """Return chunks from READY versions matching the query's words, best match first.

        Filters work like VectorSearch: None searches every READY version, a list
        restricts the search to those versions (an empty list matches nothing).
        """
        # plainto_tsquery safely turns free text into stemmed terms joined by AND
        # ('plant' & 'energi'). Swapping AND for OR lets a chunk match any term;
        # ts_rank still scores chunks that match more terms higher.
        sql = """
            WITH q AS (
                SELECT replace(plainto_tsquery('english', %(query)s)::text, ' & ', ' | ')::tsquery AS query
            )
            SELECT c.id, c.document_version_id, d.source_name, c.content, c.metadata,
                   ts_rank(c.search_vector, q.query) AS score
            FROM chunks c
            JOIN document_versions v ON v.id = c.document_version_id
            JOIN documents d ON d.id = v.document_id
            CROSS JOIN q
            WHERE v.status = 'READY'
              AND c.search_vector @@ q.query
        """
        if document_version_ids is not None:
            sql += " AND c.document_version_id = ANY(%(version_ids)s::uuid[])"
        sql += " ORDER BY score DESC, c.id LIMIT %(limit)s"

        params = {
            "query": query,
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
                keyword_score=row["score"],
            )
            for row in rows
        ]
