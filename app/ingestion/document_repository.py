from datetime import timedelta
from typing import Any
from uuid import UUID

import numpy as np
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.db.connection import get_connection
from app.ingestion.models import Chunk


class DocumentRepository:
    def __init__(self, processing_timeout: timedelta = timedelta(minutes=30)):
        # A version left in PROCESSING longer than this is assumed to belong to a crashed worker.
        self.processing_timeout = processing_timeout

    def register_document(self, source_name: str, content_hash: str) -> UUID:
        """Return the version id for this content, creating the document/version if needed.

        Re-registering identical content returns the existing version instead of a new one.
        """
        with get_connection() as conn:
            row = conn.execute(
                "SELECT id FROM documents WHERE source_name = %s", (source_name,)
            ).fetchone()
            if row:
                document_id = row[0]
            else:
                document_id = conn.execute(
                    "INSERT INTO documents (source_name) VALUES (%s) RETURNING id",
                    (source_name,),
                ).fetchone()[0]

            conn.execute(
                """
                INSERT INTO document_versions (document_id, content_hash)
                VALUES (%s, %s)
                ON CONFLICT (document_id, content_hash) DO NOTHING
                """,
                (document_id, content_hash),
            )
            return conn.execute(
                """
                SELECT id FROM document_versions
                WHERE document_id = %s AND content_hash = %s
                """,
                (document_id, content_hash),
            ).fetchone()[0]

    def get_version(self, version_id: UUID) -> dict[str, Any] | None:
        with get_connection() as conn:
            conn.row_factory = dict_row
            return conn.execute(
                "SELECT * FROM document_versions WHERE id = %s", (version_id,)
            ).fetchone()

    def mark_processing(self, version_id: UUID) -> bool:
        """Claim the version for this worker. Returns False if it is READY or already being processed.

        The claim is a single UPDATE, so when two workers race only one of them gets True.
        A PROCESSING version older than processing_timeout can be claimed again.
        """
        with get_connection() as conn:
            row = conn.execute(
                """
                UPDATE document_versions
                SET status = 'PROCESSING', error_message = NULL, updated_at = NOW()
                WHERE id = %s
                  AND (
                    status IN ('PENDING', 'FAILED')
                    OR (status = 'PROCESSING' AND updated_at < NOW() - %s)
                  )
                RETURNING id
                """,
                (version_id, self.processing_timeout),
            ).fetchone()
            return row is not None

    def mark_failed(self, version_id: UUID, error: str) -> None:
        with get_connection() as conn:
            conn.execute(
                """
                UPDATE document_versions
                SET status = 'FAILED', error_message = %s, updated_at = NOW()
                WHERE id = %s
                """,
                (error, version_id),
            )

    def save_chunks_and_mark_ready(
        self,
        version_id: UUID,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Replace the version's chunks and mark it READY in one transaction.

        embeddings[i] belongs to chunks[i]. If anything fails, no chunks are saved
        and the status is left unchanged.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk needs exactly one embedding")

        with get_connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_version_id = %s", (version_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks (document_version_id, chunk_index, content, embedding, metadata)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            version_id,
                            chunk.chunk_index,
                            chunk.content,
                            np.asarray(embedding, dtype=np.float32),
                            Jsonb(chunk.metadata),
                        )
                        for chunk, embedding in zip(chunks, embeddings)
                    ],
                )
            conn.execute(
                """
                UPDATE document_versions
                SET status = 'READY', error_message = NULL, updated_at = NOW()
                WHERE id = %s
                """,
                (version_id,),
            )
