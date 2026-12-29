from dataclasses import replace

from app.retrieval.models import SearchResult


def reciprocal_rank_fusion(
    result_lists: list[list[SearchResult]],
    k: int = 60,
) -> list[SearchResult]:
    """Merge ranked result lists into one list ordered by RRF score, highest first.

    Each appearance of a chunk adds 1 / (k + rank) to its score, with rank
    starting at 1. Chunks are matched by chunk_id, and a chunk found by several
    searches keeps each search's own score (vector_distance, keyword_score).
    The input results are copied, not modified.
    """
    fused: dict[str, SearchResult] = {}

    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            if result.chunk_id not in fused:
                fused[result.chunk_id] = replace(result, rrf_score=0.0)

            merged = fused[result.chunk_id]
            merged.rrf_score += 1 / (k + rank)
            if merged.vector_distance is None:
                merged.vector_distance = result.vector_distance
            if merged.keyword_score is None:
                merged.keyword_score = result.keyword_score

    # sorted() is stable, so ties keep the order in which chunks were first seen.
    return sorted(fused.values(), key=lambda r: r.rrf_score, reverse=True)
