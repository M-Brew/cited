-- Applied by scripts/init_db.py, which sets the embedding column's dimension from EMBEDDING_DIMENSION.
-- Every statement is idempotent, so the script can be run again safely.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_id UUID NOT NULL
        REFERENCES documents(id) ON DELETE CASCADE,

    content_hash TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (
            status IN (
                'PENDING',
                'PROCESSING',
                'READY',
                'FAILED'
            )
        ),

    storage_path TEXT,
    error_message TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(document_id, content_hash)
);

CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_version_id UUID NOT NULL
        REFERENCES document_versions(id) ON DELETE CASCADE,

    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,

    embedding VECTOR(384) NOT NULL,

    metadata JSONB NOT NULL DEFAULT '{}',

    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', content)
    ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(document_version_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
ON chunks USING HNSW (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_search_vector_idx
ON chunks USING GIN(search_vector);

CREATE INDEX IF NOT EXISTS chunks_version_idx
ON chunks(document_version_id);
