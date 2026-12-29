import pytest

from app.generation.pipeline import NO_RESULTS_ANSWER, RAGPipeline
from app.retrieval.models import SearchResult


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, document_version_ids=None):
        return self.chunks


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answer


CHUNKS = [
    SearchResult("c1", "v1", "Fee is 15%.", {"section": "Fees"}, source_name="policy.md"),
    SearchResult("c2", "v2", "Capped at 2,500 USD.", {"page_number": 4}, source_name="faq.pdf"),
]


def pipeline(answer, chunks=CHUNKS):
    return RAGPipeline(FakeRetriever(chunks), FakeLLM(answer), lambda q, c: f"prompt for {q}")


def test_drops_unknown_citations_and_returns_cited_sources():
    result = pipeline("The fee is 15% [S1, S9], capped [S2] [S7].").answer("fee?")

    assert result.answer == "The fee is 15% [S1], capped [S2]."
    assert [(c.source_id, c.chunk_id, c.section, c.page_number) for c in result.citations] == [
        ("S1", "c1", "Fees", None),
        ("S2", "c2", None, 4),
    ]


def test_no_chunks_skips_the_llm():
    p = pipeline("unused", chunks=[])
    assert p.answer("anything").answer == NO_RESULTS_ANSWER
    assert p.llm_client.prompts == []


def test_rejects_blank_question():
    with pytest.raises(ValueError):
        pipeline("unused").answer("   ")
