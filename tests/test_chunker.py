import pytest

from app.ingestion.chunker import chunk_sections
from app.ingestion.models import ParsedSection


def words(n):
    return " ".join(f"word{i:03d}" for i in range(n))


def test_chunks_stay_within_size_and_overlap():
    chunks = chunk_sections([ParsedSection(content=words(200))], chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(c.content) <= 100 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        # Each chunk starts with the previous chunk's tail: as many words as fit in the overlap.
        current_words = current.content.split()
        tails = [" ".join(current_words[:n]) for n in range(1, len(current_words))]
        overlap = next(t for t in reversed(tails) if previous.content.endswith(t))
        assert 0 < len(overlap) <= 20


def test_chunks_never_span_sections_and_keep_metadata():
    sections = [
        ParsedSection(content=words(50), section="Intro"),
        ParsedSection(content="short page", page_number=3),
    ]
    chunks = chunk_sections(sections, chunk_size=100, overlap=10)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].content == "short page"
    assert chunks[-1].metadata == {"section": None, "page_number": 3}
    assert all(c.metadata["section"] == "Intro" for c in chunks[:-1])


@pytest.mark.parametrize("overlap", [-1, 100, 150])
def test_rejects_invalid_overlap(overlap):
    with pytest.raises(ValueError):
        chunk_sections([ParsedSection(content="x")], chunk_size=100, overlap=overlap)
