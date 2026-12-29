import pytest

from app.ingestion.models import Chunk, ParsedSection
from app.ingestion.pipeline import IngestionPipeline


class FakeRepository:
    def __init__(self, can_claim=True):
        self.can_claim = can_claim
        self.saved = None
        self.failed = None

    def register_document(self, source_name, content_hash):
        return "version-1"

    def mark_processing(self, version_id):
        return self.can_claim

    def mark_failed(self, version_id, error):
        self.failed = error

    def save_chunks_and_mark_ready(self, version_id, chunks, embeddings):
        self.saved = (chunks, embeddings)


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[float(len(t))] for t in texts]


def make_pipeline(repository, chunker=None):
    return IngestionPipeline(
        parser=lambda content, name: [ParsedSection(content=content.decode())],
        chunker=chunker or (lambda sections: [Chunk(s.content, i) for i, s in enumerate(sections)]),
        embedder=FakeEmbedder(),
        repository=repository,
    )


def test_saves_one_embedding_per_chunk():
    repo = FakeRepository()
    assert make_pipeline(repo).ingest("a.txt", b"hello") == "version-1"

    chunks, embeddings = repo.saved
    assert [c.content for c in chunks] == ["hello"] and embeddings == [[5.0]]


def test_skips_work_when_version_cannot_be_claimed():
    repo = FakeRepository(can_claim=False)
    make_pipeline(repo).ingest("a.txt", b"hello")
    assert repo.saved is None


def test_marks_failed_and_reraises():
    def broken_chunker(sections):
        raise RuntimeError("boom")

    repo = FakeRepository()
    with pytest.raises(RuntimeError):
        make_pipeline(repo, broken_chunker).ingest("a.txt", b"hello")
    assert repo.failed == "boom" and repo.saved is None
