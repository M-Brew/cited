from pathlib import Path

import pytest

from app.evaluation.retrieval_dataset import EVALUATION_CASES
from app.ingestion.chunker import chunk_sections
from app.ingestion.parser import parse_document

DOCUMENTS = Path(__file__).resolve().parents[1] / "data" / "documents"

PASSAGES = [(case.question, p) for case in EVALUATION_CASES for p in case.relevant]


@pytest.mark.parametrize(("question", "passage"), PASSAGES, ids=[f"{p.source_name}: {p.text}" for _, p in PASSAGES])
def test_passage_sits_inside_one_chunk(question, passage):
    """The evaluation finds relevant chunks by phrase, so each phrase must survive chunking intact."""
    path = DOCUMENTS / passage.source_name
    assert path.exists(), f"{passage.source_name} is not in data/documents"

    chunks = chunk_sections(parse_document(path.read_bytes(), path.name))
    phrase = " ".join(passage.text.split())
    assert any(phrase in chunk.content for chunk in chunks), (
        f"{phrase!r} is split across chunks or missing from {passage.source_name}"
    )
