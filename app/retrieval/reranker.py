from dataclasses import replace

from sentence_transformers import CrossEncoder

from app.config.settings import settings
from app.retrieval.models import SearchResult


class Reranker:

    def __init__(self):
        self.model = CrossEncoder(
            settings.reranker_model
        )

    def rerank(
        self,
        question: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Score each (question, chunk) pair and return the top_k best, highest score first.

        Returns copies with rerank_score set; other scores are kept as they were.
        """
        if not candidates:
            return []

        scores = self.model.predict(
            [(question, candidate.content) for candidate in candidates],
            show_progress_bar=False,
        )

        reranked = [
            replace(candidate, rerank_score=float(score))
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return reranked[:top_k]
