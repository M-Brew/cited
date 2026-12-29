import hashlib
from uuid import UUID


class IngestionPipeline:

    def __init__(
        self,
        parser,
        chunker,
        embedder,
        repository,
    ):
        self.parser = parser          # (content, filename) -> list[ParsedSection]
        self.chunker = chunker        # (sections) -> list[Chunk]
        self.embedder = embedder      # Embedder: .embed_documents(texts) -> one vector per text
        self.repository = repository  # DocumentRepository

    def ingest(self, filename: str, content: bytes) -> UUID:
        """Ingest a document and return its version id.

        Skips the work if the version is already READY or another worker is processing it.
        """
        content_hash = hashlib.sha256(content).hexdigest()
        version_id = self.repository.register_document(filename, content_hash)

        # The claim refuses READY versions and versions another worker holds,
        # so it also covers the "already READY" check.
        if not self.repository.mark_processing(version_id):
            return version_id

        try:
            sections = self.parser(content, filename)
            chunks = self.chunker(sections)
            embeddings = self.embedder.embed_documents([chunk.content for chunk in chunks])
            self.repository.save_chunks_and_mark_ready(version_id, chunks, embeddings)
        except Exception as exc:
            self.repository.mark_failed(version_id, str(exc))
            raise

        return version_id
