from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import SearchResult


def result(chunk_id, **scores):
    return SearchResult(chunk_id=chunk_id, document_version_id="v", content=chunk_id, metadata={}, **scores)


def test_chunk_found_by_both_searches_ranks_first_and_keeps_both_scores():
    vector = [result("a", vector_distance=0.1), result("b", vector_distance=0.2)]
    keyword = [result("c", keyword_score=0.9), result("b", keyword_score=0.5)]

    fused = reciprocal_rank_fusion([vector, keyword], k=60)

    assert [r.chunk_id for r in fused] == ["b", "a", "c"]
    assert fused[0].rrf_score == 1 / 62 + 1 / 62
    assert (fused[0].vector_distance, fused[0].keyword_score) == (0.2, 0.5)


def test_inputs_are_not_modified():
    vector = [result("a", vector_distance=0.1)]
    reciprocal_rank_fusion([vector, [result("a", keyword_score=1.0)]])
    assert vector[0].rrf_score is None and vector[0].keyword_score is None
